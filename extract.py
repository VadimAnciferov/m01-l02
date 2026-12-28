"""Извлечение заявки из письма клиента строго по схеме (JSON Schema + Pydantic)."""
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from llm import chat

TRACKING_RE = re.compile(r"^KZ-\d{5}$")


class SupportTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")  # даёт additionalProperties: false в схеме

    category: Literal["status", "tariff", "claim", "new_client", "other"] = Field(
        description="status — где груз; tariff — цена/сроки; claim — претензия; new_client — хочет договор")
    # Было (методичка): "high — повреждение, потеря, угроза срыва срока" — low и normal не описаны,
    # модель ставила normal справочным вопросам. Замер до/после — в README.
    priority: Literal["low", "normal", "high"] = Field(
        description="high — повреждение, потеря, недостача, груз опаздывает или срок под угрозой; "
                    "low — проблемы нет и срочности нет: благодарность, отзыв, справочный вопрос о правилах "
                    "и документах (даже если указан номер отправления); "
                    "normal — всё остальное: обычный вопрос о статусе, цене, сроках, договоре")
    language: Literal["ru", "kk", "en"]
    tracking_number: str | None = Field(description="Номер отправления вида KZ-12345, если он есть в тексте")
    city_from: str | None
    city_to: str | None
    summary: str = Field(description="Суть обращения одним предложением на русском")

    @field_validator("tracking_number")
    @classmethod
    def tracking_format(cls, v: str | None) -> str | None:
        # Бизнес-правило, которого нет в JSON Schema: проверяем сами
        if v is not None and not TRACKING_RE.match(v):
            raise ValueError("номер отправления должен иметь вид KZ-12345")
        return v


SYSTEM = (
    "Ты разбираешь входящие обращения клиентов Qoima Logistics. "
    "Заполни поля строго по схеме. Не выдумывай: если номера отправления или города нет в тексте — null."
)

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "SupportTicket", "strict": True, "schema": SupportTicket.model_json_schema()},
}


def extract(text: str, max_repairs: int = 1) -> SupportTicket | None:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    for _ in range(max_repairs + 1):
        resp = chat(
            messages,
            response_format=RESPONSE_FORMAT,
            # temperature=0 из методички убран: openai/gpt-6-luna этот параметр не принимает,
            # и вместе с require_parameters запрос падает с 404 «No endpoints found»
            max_tokens=400,
            # OpenRouter: только провайдеры, которые поддерживают все параметры запроса
            extra_body={"provider": {"require_parameters": True}},
        )
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            print("Ответ обрезан по max_tokens — JSON неполный")
            return None
        raw = choice.message.content or ""
        try:
            return SupportTicket.model_validate_json(raw)
        except ValidationError as err:
            # Показываем модели её ответ и ошибку валидации, просим исправить
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Ответ не прошёл проверку:\n{err}\nВерни исправленный JSON."},
            ]
    return None


LETTERS = [
    "Здравствуйте! Мой груз KZ-48213 должен был прийти в Астану ещё вчера, где он? Иван",
    "Сәлеметсіз бе! Алматыдан Шымкентке 12 кг жүк жіберу қанша тұрады?",
    "Hi, our pallet KZ-50077 arrived in Almaty with a broken corner, the goods are damaged. We want compensation.",
    "Где груз KZ48213? Не могу дождаться",  # шаг 3: «кривой» номер — должен пройти через repair
]

if __name__ == "__main__":
    for letter in LETTERS:
        ticket = extract(letter)
        print(json.dumps(ticket.model_dump() if ticket else None, ensure_ascii=False))
