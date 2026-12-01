"""STEP 4 합성 실험의 규모와 기간. 검증 엔진을 호출하지 않는다."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from manuscope.schema import Period

STEP3_SHA = "8ebccefb5b0728599abd6ecf9529b4ebde1569ef"
CARRY_POLICY = "stop_before_next_split_opening"
ROW_RATE_FORMULA = "injected_rows = eligible_rows * numerator // denominator"
ITEM_MONTH_FORMULA = "positive_item_months / eligible_item_months"
RATE_MEANING = "design_rate_not_operational_error_rate"
PREFIX = "SYN-"
MOVEMENT_DAYS = (4, 8, 11, 16, 21, 25)
DESIGN_RATES = ((1, 100), (4, 100))

# 다음 구간의 기초가 되는 기말에는 결함을 넣지 않는다.
SPLIT_BOUNDARY = {
    "train": date(2026, 7, 31),
    "validation": date(2026, 9, 30),
    "test": date(2026, 11, 30),
}
SPLIT_BOUNDS = {
    "train": (date(2025, 12, 1), date(2026, 7, 31)),
    "validation": (date(2026, 8, 1), date(2026, 9, 30)),
    "test": (date(2026, 10, 1), date(2026, 11, 30)),
}


def calendar_months() -> tuple[Period, ...]:
    """2025-12부터 2026-11까지 열두 달력월."""
    return (Period(2025, 12),) + tuple(Period(2026, month) for month in range(1, 12))


def month_index(period: Period) -> int:
    if period.year == 2025 and period.month == 12:
        return 0
    return period.month


def split_of(day: date) -> str | None:
    for name, (start, end) in SPLIT_BOUNDS.items():
        if start <= day <= end:
            return name
    return None


def eligible_periods(split: str) -> tuple[Period, ...]:
    """구간 안이면서 다음 구간 기초일 이전의 달만 주입 대상이다."""
    boundary = SPLIT_BOUNDARY[split]
    chosen = []
    for period in calendar_months():
        if split_of(period.start) != split:
            continue
        if period.closing < boundary:
            chosen.append(period)
    return tuple(chosen)


@dataclass(frozen=True)
class SynthConfig:
    name: str
    n_items: int
    n_sites: int
    machines_per_site: int
    n_seeds: int

    @property
    def planned_movements(self) -> int:
        return self.n_items * len(MOVEMENT_DAYS) * len(calendar_months())


# 스모크는 1%와 4%가 학습·검증에서 0이 아니게 두는 작은 규모다.
SMOKE = SynthConfig("smoke", n_items=24, n_sites=2, machines_per_site=2, n_seeds=1)
# 본 실험 설정. 이 단계의 자동 시험은 이 규모를 생성하지 않는다.
FULL = SynthConfig("full", n_items=300, n_sites=4, machines_per_site=2, n_seeds=10)
