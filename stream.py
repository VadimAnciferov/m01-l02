"""Streaming: печатаем ответ по мере генерации и меряем TTFT."""
import time

from llm import MODEL, client, log_call

t0 = time.perf_counter()
stream = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "Ты помощник поддержки Qoima Logistics."},
        {"role": "user", "content": "Объясни клиенту в 5 пунктах, как правильно упаковать хрупкий груз."},
    ],
    stream=True,
    max_tokens=500,
)

ttft = None
parts: list[str] = []
usage = None
finish = None
for chunk in stream:
    if chunk.usage:  # у OpenRouter usage приходит в последнем чанке
        usage = chunk.usage
    if not chunk.choices:
        continue
    choice = chunk.choices[0]
    finish = choice.finish_reason or finish
    if choice.delta.content:
        if ttft is None:
            ttft = time.perf_counter() - t0
        parts.append(choice.delta.content)
        print(choice.delta.content, end="", flush=True)

total = time.perf_counter() - t0
print(f"\n---\nTTFT {ttft or 0:.2f} с, всего {total:.2f} с, finish={finish}")
log_call({"model_requested": MODEL, "status": "ok", "stream": True, "ttft_ms": round((ttft or 0) * 1000),
          "latency_ms": round(total * 1000), "finish_reason": finish,
          "completion_tokens": usage.completion_tokens if usage else None,
          "cost_usd": getattr(usage, "cost", None) if usage else None})
