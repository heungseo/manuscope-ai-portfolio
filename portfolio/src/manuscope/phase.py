"""학습·검증 단계가 읽는 범위. 시험 월의 원장, 재고, 승인, 정답은 이 뷰에 들어오지 않는다.

시나리오 전체 데이터 hash는 무결성 확인용으로만 옮긴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from manuscope.schema import Period
from manuscope.synth.config import calendar_months

PHASE_END = {
    "train": date(2026, 7, 31),
    "validation": date(2026, 9, 30),
}
TEST_PHASE_BLOCK = "시험 단계 뷰는 별도 지시 전까지 만들지 않는다."


@dataclass(frozen=True)
class PhaseView:
    phase: str
    end: date
    seed: int
    config_name: str
    data_hash: str
    rate: tuple[int, int]
    items: pd.DataFrame
    site_machines: pd.DataFrame
    approval_rows: list[dict]
    profiles: dict
    movement_rows: list[dict]
    observations: pd.DataFrame
    observation_truth: pd.DataFrame
    source_truth: pd.DataFrame
    item_month_truth: pd.DataFrame
    stock_rows_clean: list[dict]
    stock_rows_contaminated: list[dict]
    periods: tuple[Period, ...]


def phase_view(scenario, phase: str) -> PhaseView:
    """마지막 허용 월까지만 남긴다. 시험 단계는 거부한다."""
    if phase not in PHASE_END:
        raise RuntimeError(TEST_PHASE_BLOCK)
    end = PHASE_END[phase]
    last_month = f"{end.year}-{end.month:02d}"
    kept_positions = {}
    movement_rows = []
    for position, row in enumerate(scenario.movement_rows):
        if as_day(row["day"]) <= end:
            kept_positions[position] = len(movement_rows)
            movement_rows.append(row)
    observed = []
    for record in scenario.observations.to_dict(orient="records"):
        position = int(record["position"])
        if position in kept_positions:
            observed.append({**record, "position": kept_positions[position]})
    observations = pd.DataFrame(observed, columns=list(scenario.observations.columns))
    kept_ids = set(observations["observation_id"])
    truth = scenario.observation_truth
    observation_truth = truth[truth["observation_id"].isin(kept_ids)].reset_index(drop=True)
    sources = scenario.source_truth
    allowed_splits = {"train"} if phase == "train" else {"train", "validation"}
    source_truth = sources[sources["split"].isin(allowed_splits)].reset_index(drop=True)
    months = scenario.item_month_truth
    item_month_truth = months[months["month"] <= last_month].reset_index(drop=True)
    view = PhaseView(
        phase=phase,
        end=end,
        seed=int(scenario.book.seed),
        config_name=scenario.book.config.name,
        data_hash=scenario.manifest["data_hash"],
        rate=(int(scenario.manifest["rate_numerator"]), int(scenario.manifest["rate_denominator"])),
        items=scenario.book.items,
        site_machines=scenario.book.site_machines,
        approval_rows=[row for row in scenario.book.approval_rows if as_day(row["timestamp"]) <= end],
        profiles=scenario.book.profiles,
        movement_rows=movement_rows,
        observations=observations,
        observation_truth=observation_truth,
        source_truth=source_truth,
        item_month_truth=item_month_truth,
        stock_rows_clean=[row for row in scenario.stock_rows_clean if as_day(row["snapshot_date"]) <= end],
        stock_rows_contaminated=[
            row for row in scenario.stock_rows_contaminated if as_day(row["snapshot_date"]) <= end
        ],
        periods=tuple(period for period in calendar_months() if period.closing <= end),
    )
    assert_within(view)
    return view


def assert_within(view: PhaseView) -> None:
    """뷰 안에 마지막 허용일 이후 자료가 있으면 멈춘다."""
    if not isinstance(view, PhaseView):
        raise RuntimeError("학습·검증은 단계 뷰만 받는다.")
    if view.phase not in PHASE_END or view.end != PHASE_END[view.phase]:
        raise RuntimeError(TEST_PHASE_BLOCK)
    last_month = f"{view.end.year}-{view.end.month:02d}"
    if any(as_day(row["day"]) > view.end for row in view.movement_rows):
        raise RuntimeError("단계 뷰에 시험 월 이동이 있다.")
    if any(as_day(row["snapshot_date"]) > view.end for row in view.stock_rows_clean + view.stock_rows_contaminated):
        raise RuntimeError("단계 뷰에 시험 월 재고가 있다.")
    if any(as_day(row["timestamp"]) > view.end for row in view.approval_rows):
        raise RuntimeError("단계 뷰에 시험 월 승인이 있다.")
    if len(view.item_month_truth) and (view.item_month_truth["month"] > last_month).any():
        raise RuntimeError("단계 뷰에 시험 월 품목월 정답이 있다.")
    if len(view.observation_truth) and (view.observation_truth["month"] > last_month).any():
        raise RuntimeError("단계 뷰에 시험 월 관측 정답이 있다.")
    if len(view.source_truth) and view.source_truth["split"].eq("test").any():
        raise RuntimeError("단계 뷰에 시험 원천 정답이 있다.")
    if any(period.closing > view.end for period in view.periods):
        raise RuntimeError("단계 뷰에 시험 월 기간이 있다.")


def as_day(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, pd.Timestamp):
        return value.date()
    return value
