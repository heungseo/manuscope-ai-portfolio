"""합성 수불 자료 생성기. 실제 원장·품목코드·수치는 사용하지 않는다."""

from __future__ import annotations

import random
from datetime import date

import pandas as pd

from manuscope.schema import (
    APPROVAL_COLUMNS,
    ITEM_COLUMNS,
    MOVEMENT_COLUMNS,
    SITE_COLUMNS,
    STOCK_COLUMNS,
    TRUTH_COLUMNS,
)


def generate(seed: int = 42) -> dict[str, pd.DataFrame]:
    """정상 수불과 분리된 결함 시나리오·평가용 truth를 만든다. 파일은 쓰지 않는다."""
    rng = random.Random(seed)
    bump = rng.randrange(0, 10_000)
    items = _items()
    sites = _sites()
    approvals = _approvals()
    movements = _normal_movements(seed, bump)
    stocks = _balanced_stocks(movements, items, approvals, seed)
    scenarios = _scenario_movements(seed)
    truth = pd.DataFrame([{
        "scenario_id": "SYN-SCN-UNIT",
        "row_id": "SYN-SCN-1",
        "item_id": "SYN-CUP-01",
        "scope_id": "GROUP",
        "anomaly_type": "unit_typo",
        "expected_block": "unit_mismatch",
        "label": "defect",
    }], columns=TRUTH_COLUMNS)
    return {
        "items": items,
        "site_machines": sites,
        "movements": movements,
        "stocks": stocks,
        "approvals": approvals,
        "scenario_movements": scenarios,
        "truth": truth,
    }


def _items() -> pd.DataFrame:
    rows = [
        ["SYN-CUP-01", "합성컵 500", "사출", "투명", "500", "몸통", 100, "EA"],
        ["SYN-LID-01", "합성뚜껑 500", "사출", "투명", "500", "뚜껑", 200, "EA"],
        ["SYN-BOWL-01", "합성볼 750", "성형", "백색", "750", "몸통", None, "EA"],
    ]
    frame = pd.DataFrame(rows, columns=ITEM_COLUMNS)
    frame["ea_per_box"] = frame["ea_per_box"].astype("Int64")
    return frame


def _sites() -> pd.DataFrame:
    rows = [
        ["SYN-SITE-A", "사출", "SYN-M-A1", date(2026, 1, 1), date(2026, 12, 31)],
        ["SYN-SITE-B", "성형", "SYN-M-B1", date(2026, 1, 1), date(2026, 12, 31)],
    ]
    return pd.DataFrame(rows, columns=SITE_COLUMNS)


def _approvals() -> pd.DataFrame:
    rows = [[
        "SYN-APR-CUP", "SYN-REVIEWER", "approve", "합성 입수 100 EA/BOX",
        date(2026, 9, 2), "CONV-SYN-CUP-01-100",
    ]]
    return pd.DataFrame(rows, columns=APPROVAL_COLUMNS)


def _normal_movements(seed: int, bump: int) -> pd.DataFrame:
    tag = f"SYN-SRC-{seed}"
    rows = [
        ["SYN-M-CUP-P", date(2026, 9, 3), "SYN-SITE-A", "SYN-M-A1", "production",
         "합성컵", "SYN-CUP-01", "EA", 120 + bump, f"{tag}-P", "approved"],
        ["SYN-M-CUP-B", date(2026, 9, 4), "SYN-SITE-A", "SYN-M-A1", "production",
         "합성컵", "SYN-CUP-01", "BOX", 2, f"{tag}-B", "approved"],
        ["SYN-M-CUP-O", date(2026, 9, 8), "SYN-SITE-A", None, "outsourced",
         "합성컵", "SYN-CUP-01", "EA", 40, f"{tag}-O", "approved"],
        ["SYN-M-CUP-S", date(2026, 9, 12), "SYN-SITE-A", None, "sale",
         "합성컵", "SYN-CUP-01", "EA", 90, f"{tag}-S", "approved"],
        # ADR-004: 합성 반품은 양수 return이다. 음수 판매를 부호만 보고 바꾸지 않는다.
        ["SYN-M-CUP-R", date(2026, 9, 18), "SYN-SITE-A", None, "return",
         "합성컵", "SYN-CUP-01", "EA", 15, f"{tag}-R", "approved"],
        ["SYN-M-CUP-Z", date(2026, 9, 20), "SYN-SITE-A", None, "sale",
         "합성컵", "SYN-CUP-01", "EA", 0, f"{tag}-Z", "approved"],
        ["SYN-M-LID-P", date(2026, 9, 5), "SYN-SITE-A", "SYN-M-A1", "production",
         "합성뚜껑", "SYN-LID-01", "EA", 80, f"{tag}-LID", "approved"],
        ["SYN-M-LID-S", date(2026, 9, 15), "SYN-SITE-A", None, "sale",
         "합성뚜껑", "SYN-LID-01", "EA", 30, f"{tag}-LIDS", "approved"],
        ["SYN-M-BOWL-P", date(2026, 9, 6), "SYN-SITE-B", "SYN-M-B1", "production",
         "합성볼", "SYN-BOWL-01", "EA", 50, f"{tag}-BOWL", "approved"],
        ["SYN-M-BOWL-O", date(2026, 9, 9), "SYN-SITE-B", None, "outsourced",
         "합성볼", "SYN-BOWL-01", "EA", 10, f"{tag}-BOWLO", "approved"],
        ["SYN-M-BOWL-S", date(2026, 9, 16), "SYN-SITE-B", None, "sale",
         "합성볼", "SYN-BOWL-01", "EA", 20, f"{tag}-BOWLS", "approved"],
    ]
    return pd.DataFrame(rows, columns=MOVEMENT_COLUMNS)


def _balanced_stocks(movements: pd.DataFrame, items: pd.DataFrame, approvals: pd.DataFrame, seed: int) -> pd.DataFrame:
    """정상 거래의 고정 규칙으로 기대 잔고를 만든다. 검증 함수를 호출하지 않는다."""
    del movements, items, approvals
    rows = []
    for item_id, opening, closing in _expected_balances(seed):
        rows.append([date(2026, 8, 31), item_id, "GROUP", "EA", opening, f"SYN-OPEN-{seed}"])
        rows.append([date(2026, 9, 30), item_id, "GROUP", "EA", closing, f"SYN-CLOSE-{seed}"])
    frame = pd.DataFrame(rows, columns=STOCK_COLUMNS)
    frame["quantity"] = frame["quantity"].astype("Int64")
    return frame


def _expected_balances(seed: int) -> list[tuple[str, int, int]]:
    bump = random.Random(seed).randrange(0, 10_000)
    cup_production = (120 + bump) + 2 * 100
    cup_sales = 90 - 15 + 0
    cup_closing = 800 + cup_production + 40 - cup_sales
    lid_closing = 500 + 80 + 0 - 30
    bowl_closing = 200 + 50 + 10 - 20
    return [
        ("SYN-CUP-01", 800, cup_closing),
        ("SYN-LID-01", 500, lid_closing),
        ("SYN-BOWL-01", 200, bowl_closing),
    ]


def _scenario_movements(seed: int) -> pd.DataFrame:
    rows = [[
        "SYN-SCN-1", date(2026, 9, 7), "SYN-SITE-A", "SYN-M-A1", "production",
        "합성컵", "SYN-CUP-01", "KG", 3, f"SYN-SCN-{seed}", "approved",
    ]]
    return pd.DataFrame(rows, columns=MOVEMENT_COLUMNS)
