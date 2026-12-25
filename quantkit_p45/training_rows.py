"""Read the JSON training-row representations used by both freeform workers."""

import json
from pathlib import Path


def read_training_rows(path: Path) -> list:
    path = Path(path)
    text = path.read_text(encoding='utf-8-sig')
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}: malformed training JSON on line {line_number}') from exc
    if isinstance(rows, dict):
        wrapped = [rows[key] for key in ('data', 'rows') if isinstance(rows.get(key), list)]
        rows = next((part for part in wrapped if part), []) if wrapped else [rows]
    if not isinstance(rows, list):
        raise ValueError(f'{path}: expected a training row, an array of rows, or JSONL')
    return rows
