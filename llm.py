"""Общий клиент для практик: таймауты, ретраи с бэкоффом, журнал каждого вызова."""
import hashlib
import json
import os
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    api_key=os.environ["OPENROUTER_API_KEY"],
    timeout=float(os.getenv("LLM_TIMEOUT", "30")),  # секунд на запрос; по умолчанию у SDK 600 — слишком долго для чата
    max_retries=0,  # ретраи делаем сами, чтобы видеть и журналировать каждую попытку
)
MODEL = os.environ["MODEL"]
LOG_PATH = Path(os.getenv("LLM_LOG", "logs/llm_calls.jsonl"))
LOG_CONTENT = os.getenv("LOG_CONTENT") == "1"  # тексты пишем только в учебной среде

# Временные сбои: имеет смысл повторить. 400/401/402/404 повторять бесполезно.
RETRYABLE = (
    openai.RateLimitError,       # 429
    openai.APITimeoutError,      # таймаут
    openai.APIConnectionError,   # сеть
    openai.InternalServerError,  # 5xx
)


def log_call(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **record}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _usage_fields(resp) -> dict:
    u = resp.usage
    if u is None:
        return {}
    details = u.prompt_tokens_details
    reasoning = u.completion_tokens_details
    return {
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "cached_tokens": getattr(details, "cached_tokens", None) if details else None,
        "reasoning_tokens": getattr(reasoning, "reasoning_tokens", None) if reasoning else None,
        "cost_usd": getattr(u, "cost", None),
    }


def _backoff(attempt: int, err: Exception) -> float:
    """Экспоненциальная задержка с jitter; уважаем Retry-After, если сервер его прислал."""
    response = getattr(err, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    if retry_after and retry_after.replace(".", "", 1).isdigit():
        return min(float(retry_after), 30.0)
    return min(8.0, 0.5 * 2 ** (attempt - 1)) * random.uniform(0.5, 1.5)


def chat(messages: list[dict], *, model: str | None = None, max_attempts: int = 4, **kwargs):
    """Вызов Chat Completions с ретраями и журналом. kwargs уходят в API как есть."""
    model = model or MODEL
    call_id = uuid.uuid4().hex[:12]
    prompt_sha = hashlib.sha256(json.dumps(messages, ensure_ascii=False, default=str).encode()).hexdigest()[:16]
    base = {"call_id": call_id, "model_requested": model, "prompt_sha": prompt_sha}
    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
        except RETRYABLE as err:
            pause = _backoff(attempt, err) if attempt < max_attempts else 0.0
            log_call({**base, "attempt": attempt, "status": "retryable_error",
                      "error": type(err).__name__, "latency_ms": round((time.perf_counter() - t0) * 1000),
                      "sleep_s": round(pause, 2)})
            if attempt == max_attempts:
                raise
            time.sleep(pause)
            continue
        except openai.APIStatusError as err:  # 400, 401, 402, 404 ... — не повторяем
            log_call({**base, "attempt": attempt, "status": "error", "http_status": err.status_code,
                      "error": str(err)[:300]})
            raise
        choice = resp.choices[0]
        record = {**base, "attempt": attempt, "status": "ok", "model_used": resp.model,
                  "latency_ms": round((time.perf_counter() - t0) * 1000),
                  "finish_reason": choice.finish_reason, **_usage_fields(resp)}
        if LOG_CONTENT:
            record["messages"] = messages
            record["output"] = choice.message.content
        log_call(record)
        return resp
    raise RuntimeError("unreachable")
