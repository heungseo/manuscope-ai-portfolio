"""12개월 원장을 달력월 입력으로 나눈 뒤 동결 엔진에 전달한다."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from manuscope.reconcile import reconcile
from manuscope.schema import Period, validate
from manuscope.synth.benchmark_config import STEP3_SHA
from manuscope.synth.book import movement_frame, stock_frame
from manuscope.synth.config import month_index

FORBIDDEN_FEATURE_COLUMNS = frozenset({
    "row_id",
    "source_ref",
    "observation_id",
    "anomaly_type",
    "subtype",
    "label",
    "evaluation_group",
    "deletion_key",
    "erp_delta",
    "delta_norm",
    "rule_flag",
    "ml_contribution",
    "intensity",
    "original_value",
    "new_value",
    "duplicate_group",
    "duplicate_role",
})
FEATURE_COLUMNS = (
    "day",
    "site_id",
    "machine_id",
    "movement_type",
    "item_id",
    "unit",
    "quantity",
)


def active_item_ids(profiles, period: Period) -> set[str]:
    limit = month_index(period)
    return {item_id for item_id, profile in profiles.items() if profile.start_index <= limit}


def slice_month(*, items, site_machines, approval_rows, movement_rows, stock_rows, profiles, period: Period):
    """선택 월의 이동·기초·기말만 남긴다. 아직 시작하지 않은 품목의 경계 스냅숏은 빼 둔다."""
    active = active_item_ids(profiles, period)
    movements = [
        row for row in movement_rows
        if row["item_id"] in active and period.start <= _as_day(row["day"]) <= period.end
    ]
    stocks = [
        row for row in stock_rows
        if row["item_id"] in active and _as_day(row["snapshot_date"]) in {period.opening, period.closing}
    ]
    approvals = [row for row in approval_rows if _as_day(row["timestamp"]) <= period.closing]
    return {
        "items": items,
        "site_machines": site_machines,
        "movements": movement_frame(movements) if movements else movement_frame([]),
        "stocks": stock_frame(stocks) if stocks else stock_frame([]),
        "approvals": _approval_frame(approvals),
    }


def run_month(*, items, site_machines, approval_rows, movement_rows, stock_rows, profiles, period: Period, repeat: bool = False):
    """동결된 월 검증을 그대로 호출한다. 엔진 코드는 바꾸지 않는다."""
    if not STEP3_SHA:
        raise RuntimeError("STEP3 SHA가 비어 있으면 월별 확인을 실행하지 않는다.")
    view = slice_month(
        items=items,
        site_machines=site_machines,
        approval_rows=approval_rows,
        movement_rows=movement_rows,
        stock_rows=stock_rows,
        profiles=profiles,
        period=period,
    )
    first = run_frozen(view, period)
    if repeat:
        second = run_frozen(view, period)
        if not first.equals(second):
            raise RuntimeError("같은 월 입력의 동결 엔진 결과가 서로 다르다.")
    return first


def run_frozen(view, period: Period):
    return reconcile(validate(view, period=period))


def feature_frame(movements: pd.DataFrame) -> pd.DataFrame:
    """식별자, 원천 참조, 정답, 규칙 표시, delta_norm은 특징에서 뺀다."""
    frame = movements.loc[:, list(FEATURE_COLUMNS)].copy()
    assert_feature_safe(frame)
    return frame


def assert_feature_safe(frame: pd.DataFrame) -> None:
    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(frame.columns)
    if leaked:
        raise ValueError("특징에 들어가면 안 되는 열: " + ",".join(sorted(leaked)))


def rows_on_or_before(movement_rows, period: Period) -> list[dict]:
    return [row for row in movement_rows if _as_day(row["day"]) <= period.end]


def _approval_frame(rows: list[dict]) -> pd.DataFrame:
    from manuscope.schema import APPROVAL_COLUMNS

    if not rows:
        return pd.DataFrame(columns=APPROVAL_COLUMNS)
    return pd.DataFrame([{column: row[column] for column in APPROVAL_COLUMNS} for row in rows], columns=APPROVAL_COLUMNS)


def _as_day(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return value
