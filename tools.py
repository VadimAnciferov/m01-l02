"""Tool calling: модель просит вызвать функцию, мы выполняем и возвращаем результат."""
import json
import math
import sys

import openai
from pydantic import BaseModel, Field, ValidationError

from llm import chat

# Учебные «данные» вместо настоящего API Qoima
SHIPMENTS = {
    "KZ-48213": {"status": "в пути", "location": "сортировочный центр, Астана", "eta": "2026-11-12"},
    "KZ-50077": {"status": "доставлен", "location": "склад Алматы", "eta": None},
}
# Сборный груз (B2B), прейскурант 2026: (₸/кг до 100 кг включительно, ₸/кг 101–1000 кг, срок в днях)
ROUTES = {frozenset({"Алматы", "Астана"}): (95, 70, "2–3"),
          frozenset({"Алматы", "Шымкент"}): (80, 60, "1–2"),
          frozenset({"Астана", "Шымкент"}): (110, 85, "3–4")}
# Домашнее задание, п. 2: склады (данные придуманы)
WAREHOUSES = {
    "Алматы": [
        {"name": "Склад Алматы-1", "address": "ул. Рыскулова, 103", "hours": "пн–сб 08:00–20:00"},
        {"name": "Пункт выдачи Алматы-Центр", "address": "пр. Абая, 52", "hours": "ежедневно 09:00–21:00"},
    ],
    "Астана": [
        {"name": "Склад Астана", "address": "шоссе Алаш, 24", "hours": "пн–пт 08:00–19:00, сб 09:00–15:00"},
    ],
    "Шымкент": [
        {"name": "Склад Шымкент", "address": "Тамерлановское шоссе, 17", "hours": "пн–сб 09:00–18:00"},
    ],
}


class GetShipmentStatus(BaseModel):
    tracking_number: str = Field(description="Номер отправления вида KZ-12345")


class CalcTariff(BaseModel):
    weight_kg: float = Field(gt=0, le=1000, description="Вес груза в килограммах")
    city_from: str = Field(description="Город отправления: Алматы, Астана или Шымкент")
    city_to: str = Field(description="Город назначения: Алматы, Астана или Шымкент")


class ListWarehouses(BaseModel):
    city: str = Field(description="Город на русском в именительном падеже: Алматы, Астана или Шымкент")


def get_shipment_status(args: GetShipmentStatus) -> dict:
    return SHIPMENTS.get(args.tracking_number, {"error": "отправление не найдено"})


def calc_tariff(args: CalcTariff) -> dict:
    route = ROUTES.get(frozenset({args.city_from, args.city_to}))
    if route is None:
        return {"error": "направление не обслуживается"}
    rate_small, rate_large, days = route
    kg = math.ceil(args.weight_kg)  # вес округляется вверх до целого кг
    price = kg * (rate_small if kg <= 100 else rate_large)  # ставка × вес, базового сбора нет
    return {"price_kzt": price, "days": days}


def list_warehouses(args: ListWarehouses) -> dict:
    warehouses = WAREHOUSES.get(args.city)
    if warehouses is None:
        return {"error": "в этом городе складов Qoima нет"}
    return {"city": args.city, "warehouses": warehouses}


REGISTRY = {
    "get_shipment_status": (GetShipmentStatus, get_shipment_status),
    "calc_tariff": (CalcTariff, calc_tariff),
    "list_warehouses": (ListWarehouses, list_warehouses),
}
TOOLS = [
    openai.pydantic_function_tool(GetShipmentStatus, name="get_shipment_status",
                                  description="Статус и местоположение отправления Qoima по номеру"),
    openai.pydantic_function_tool(CalcTariff, name="calc_tariff",
                                  description="Стоимость в тенге и срок доставки между городами Qoima"),
    openai.pydantic_function_tool(ListWarehouses, name="list_warehouses",
                                  description="Адреса и часы работы складов и пунктов выдачи Qoima в городе. "
                                              "Не для статуса груза и не для расчёта цены"),
]


def execute(call) -> dict:
    """Выполняем вызов только после проверки имени и аргументов."""
    entry = REGISTRY.get(call.function.name)
    if entry is None:
        return {"error": f"неизвестный инструмент {call.function.name}"}
    schema, func = entry
    try:
        args = schema.model_validate_json(call.function.arguments)
    except ValidationError as err:
        return {"error": f"некорректные аргументы: {err.errors()[0]['msg']}"}
    return func(args)


def run(question: str, max_steps: int = 5, trace: list[str] | None = None) -> str:
    """trace — необязательный список, куда складываются имена вызванных инструментов (для проверки выбора)."""
    messages = [
        {"role": "system", "content": "Ты помощник поддержки Qoima Logistics. Для фактов о грузах, тарифах и складах "
                                      "используй инструменты, не выдумывай. Отвечай на языке вопроса."},
        {"role": "user", "content": question},
    ]
    for _ in range(max_steps):
        resp = chat(messages, tools=TOOLS, temperature=0, max_tokens=500)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or ""
        # Ответ модели с tool_calls обязательно возвращаем в историю (вместе с reasoning, если есть)
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            result = execute(call)
            if trace is not None:
                trace.append(call.function.name)
            print(f"  -> {call.function.name}({call.function.arguments}) = {result}")
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False)})
    return "Не удалось ответить за отведённое число шагов."


QUESTIONS = [
    "Где сейчас груз KZ-48213?",
    "Сколько стоит отправить 12 кг из Алматы в Шымкент и сколько ехать?",
    "Сравни цену 5 кг Алматы–Астана и Алматы–Шымкент.",
    "Сколько стоит доставка 3 кг из Алматы в Караганду?",  # инструмент должен вернуть отказ
]

# Домашнее задание, п. 2: (вопрос, какой инструмент должна выбрать модель)
TOOL_CHOICE_CASES = [
    ("До скольки работает склад в Астане?", "list_warehouses"),
    ("Шымкенттегі қойманың мекенжайы қандай?", "list_warehouses"),
    ("Куда в Алматы можно привезти посылку в воскресенье?", "list_warehouses"),
    ("Мой груз KZ-50077 уже доставлен?", "get_shipment_status"),
    ("Сколько будет стоить 40 кг из Астаны в Шымкент?", "calc_tariff"),
]


def check_tool_choice() -> None:
    hits = 0
    for question, expected in TOOL_CHOICE_CASES:
        trace: list[str] = []
        print(question)
        answer = run(question, trace=trace)
        ok = trace == [expected]
        hits += ok
        print(f"  ожидали {expected}, вызвано {trace} -> {'OK' if ok else 'ОШИБКА'}")
        print(f"  {answer}\n")
    print(f"Правильный инструмент: {hits}/{len(TOOL_CHOICE_CASES)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check_tool_choice()
    else:
        for q in QUESTIONS:
            print(q)
            print(run(q), "\n")
