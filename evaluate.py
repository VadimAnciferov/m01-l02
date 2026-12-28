"""Мини-оценка извлечения: прогоняем extract() по letters.jsonl и считаем точность по полям.

Запуск:  uv run evaluate.py [метка]      — метка попадает в имя файла eval_<метка>.json
"""
import json
import sys
from pathlib import Path

from extract import extract

FIELDS = ["category", "priority", "language", "tracking_number"]


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    letters = [json.loads(line) for line in Path("letters.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    hits = {f: 0 for f in FIELDS}
    rows = []
    for i, item in enumerate(letters, 1):
        ticket = extract(item["text"])
        got = ticket.model_dump() if ticket else {}
        row = {"n": i, "text": item["text"], "expected": item["expected"], "got": got, "errors": []}
        for f in FIELDS:
            if got.get(f, "<нет ответа>") == item["expected"][f]:
                hits[f] += 1
            else:
                row["errors"].append(f)
                print(f"письмо {i:>2}: {f}: ожидали {item['expected'][f]!r}, получили {got.get(f, '<нет ответа>')!r}")
        rows.append(row)

    total = len(letters)
    print("\nполе | верно | точность")
    for f in FIELDS:
        print(f"{f} | {hits[f]}/{total} | {hits[f] / total:.0%}")
    all_ok = sum(not r["errors"] for r in rows)
    print(f"письма без единой ошибки: {all_ok}/{total}")

    Path(f"eval_{label}.json").write_text(
        json.dumps({"accuracy": {f: hits[f] / total for f in FIELDS}, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
