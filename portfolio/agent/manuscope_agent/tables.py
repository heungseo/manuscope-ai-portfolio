"""입력 표의 정규 직렬화, hash, JSON 입출력. 원본 프레임은 바꾸지 않는다."""

from __future__ import annotations

import hashlib
import json
import numbers
from datetime import date, datetime
from pathlib import Path
from typing import Mapping

import pandas as pd

from manuscope.schema import (
    APPROVAL_COLUMNS,
    ITEM_COLUMNS,
    MOVEMENT_COLUMNS,
    REQUIRED_TABLES,
    SITE_COLUMNS,
    STOCK_COLUMNS,
)

HISTORY_TABLE = "history_movements"
HISTORY_COLUMNS = ["row_id", "day", "item_id", "movement_type", "unit", "quantity", "ea"]
DATE_COLUMNS = {"day", "valid_from", "valid_to", "snapshot_date", "timestamp"}
INTEGER_COLUMNS = {"quantity", "ea_per_box", "ea"}
COLUMNS = {
    "items": ITEM_COLUMNS,
    "site_machines": SITE_COLUMNS,
    "movements": MOVEMENT_COLUMNS,
    "stocks": STOCK_COLUMNS,
    "approvals": APPROVAL_COLUMNS,
    HISTORY_TABLE: HISTORY_COLUMNS,
}


def is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def plain(value):
    """JSON으로 같은 값을 다시 만들 수 있는 형태. 결측은 None이며 0으로 바꾸지 않는다."""
    if is_missing(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return str(value)


def records(frame: pd.DataFrame) -> list[dict]:
    return [{column: plain(value) for column, value in row.items()} for row in frame.to_dict(orient="records")]


def digest(payload) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def table_hash(frame: pd.DataFrame) -> str:
    return digest({"columns": [str(column) for column in frame.columns], "rows": records(frame)})


def input_hashes(tables: Mapping[str, pd.DataFrame]) -> dict[str, str]:
    return {name: table_hash(tables[name]) for name in sorted(tables)}


def copy_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {name: frame.copy(deep=True) for name, frame in tables.items()}


def frame_from_records(name: str, rows: list[dict], columns: list[str] | None = None) -> pd.DataFrame:
    """기록된 열만 만든다. 빠진 열을 빈 열로 채우면 구조 오류가 가려진다."""
    if columns is None:
        columns = COLUMNS.get(name) or (list(rows[0]) if rows else [])
    data = {}
    for column in columns:
        values = [row.get(column) for row in rows]
        if column in DATE_COLUMNS:
            values = [_date(value) for value in values]
            data[column] = pd.Series(values, dtype="object")
        elif column in INTEGER_COLUMNS and all(value is None or (isinstance(value, int) and not isinstance(value, bool)) for value in values):
            data[column] = pd.array(values, dtype="Int64")
        else:
            data[column] = pd.Series(values, dtype="object")
    return pd.DataFrame(data, columns=columns)


def save_tables(tables: Mapping[str, pd.DataFrame], folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        payload = {"table": name, "columns": [str(column) for column in frame.columns], "rows": records(frame)}
        (folder / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return input_hashes(tables)


def load_tables(folder: Path) -> dict[str, pd.DataFrame]:
    """폴더의 표를 읽는다. 없는 표는 만들지 않고 빠진 채로 둔다(검증 단계가 구조 오류로 막는다)."""
    tables = {}
    for name in (*REQUIRED_TABLES, HISTORY_TABLE):
        path = folder / f"{name}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        tables[name] = frame_from_records(name, payload["rows"], payload.get("columns"))
    return tables


def _date(value):
    if value is None or isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return value
