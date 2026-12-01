"""공정별 로그정규 규모의 정상 원장. 수불은 정수 산술만 쓰고 엔진을 호출하지 않는다."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from manuscope.schema import APPROVAL_COLUMNS, GROUP_SCOPE, ITEM_COLUMNS, SITE_COLUMNS
from manuscope.synth.benchmark_config import (
    ASSUMPTIONS,
    PACK_SIZES,
    PROCESS_LOGNORMAL,
    SURGE_BAND,
    BenchmarkConfig,
)
from manuscope.synth.book import movement_frame, signed_effect, stock_frame
from manuscope.synth.config import PREFIX, calendar_months, month_index

STREAM_NAMES = ("item", "calendar", "movement", "machine", "sale", "inject", "intensity")


@dataclass(frozen=True)
class BenchProfile:
    item_id: str
    index: int
    process: str
    site_id: str
    machine_a: str
    machine_b: str
    foreign_site_id: str
    foreign_machine_id: str
    per_box: int | None
    base_qty: int
    start_index: int
    surge_index: int
    surge_factor: float
    raw_item: str


@dataclass
class BenchmarkBook:
    config: BenchmarkConfig
    seed: int
    items: pd.DataFrame
    site_machines: pd.DataFrame
    movements: pd.DataFrame
    stocks: pd.DataFrame
    approvals: pd.DataFrame
    profiles: dict[str, BenchProfile]
    movement_rows: list[dict]
    stock_rows: list[dict]
    approval_rows: list[dict]
    effects: dict[str, int]
    fingerprint: int
    assumptions: tuple[str, ...]


def streams(seed: int) -> tuple[dict[str, np.random.Generator], int]:
    """시드에서 독립 하위 스트림을 만든다. 지문 스트림은 행 선택에 쓰지 않는다."""
    children = np.random.SeedSequence(seed).spawn(len(STREAM_NAMES) + 1)
    generated = {
        name: np.random.default_rng(children[index])
        for index, name in enumerate(STREAM_NAMES)
    }
    fingerprint = int(np.random.default_rng(children[-1]).integers(0, 2**31 - 1))
    return generated, fingerprint


def build_benchmark(config: BenchmarkConfig, seed: int) -> BenchmarkBook:
    """한 seed의 정상 12개월 원장을 메모리에만 만든다."""
    if config.n_sites < 2 or config.n_sites % 2 != 0:
        raise ValueError("사업장 수는 사출과 성형을 나눌 수 있는 짝수여야 한다.")
    generated, fingerprint = streams(seed)
    profiles = _profiles(config, generated["item"], generated["calendar"])
    items = _items(profiles)
    sites = _sites(config)
    movement_rows, effects = _movements(profiles, seed, generated)
    _ensure_both_machines(movement_rows, profiles, effects)
    stock_rows = _stocks(profiles, movement_rows, effects, seed)
    approval_rows = _approvals(profiles)
    _require_unique(movement_rows)
    return BenchmarkBook(
        config=config,
        seed=seed,
        items=items,
        site_machines=sites,
        movements=movement_frame(movement_rows),
        stocks=stock_frame(stock_rows),
        approvals=_approval_frame(approval_rows),
        profiles=profiles,
        movement_rows=movement_rows,
        stock_rows=stock_rows,
        approval_rows=approval_rows,
        effects=effects,
        fingerprint=fingerprint,
        assumptions=ASSUMPTIONS,
    )


def profile_metadata(book: BenchmarkBook) -> list[dict]:
    rows = []
    for profile in book.profiles.values():
        rows.append({
            "item_id": profile.item_id,
            "base_qty": profile.base_qty,
            "start_index": profile.start_index,
            "surge_index": profile.surge_index,
            "surge_factor": f"{profile.surge_factor:.8f}",
            "per_box": "" if profile.per_box is None else str(profile.per_box),
            "process": profile.process,
            "site_id": profile.site_id,
        })
    return rows


def _profiles(config, item_rng, calendar_rng) -> dict[str, BenchProfile]:
    injection_sites = [f"{PREFIX}SITE-{index:02d}" for index in range(1, config.n_sites // 2 + 1)]
    molding_sites = [f"{PREFIX}SITE-{index:02d}" for index in range(config.n_sites // 2 + 1, config.n_sites + 1)]
    profiles = {}
    for index in range(config.n_items):
        process = "사출" if index % 2 == 0 else "성형"
        home_sites = injection_sites if process == "사출" else molding_sites
        foreign_sites = molding_sites if process == "사출" else injection_sites
        site_id = home_sites[(index // 2) % len(home_sites)]
        foreign_site_id = foreign_sites[(index // 2) % len(foreign_sites)]
        number = int(site_id.rsplit("-", 1)[1])
        foreign_number = int(foreign_site_id.rsplit("-", 1)[1])
        per_box = PACK_SIZES[(index // 2) % len(PACK_SIZES)] if index % 2 == 0 else None
        drawn_start = int(item_rng.integers(1, 6))
        if index % 11 == 10:
            start_index = 4
        elif float(item_rng.random()) < 0.12:
            start_index = drawn_start
        else:
            start_index = 0
        mu, sigma = PROCESS_LOGNORMAL[process]
        base_qty = min(400, max(8, _round_positive(float(item_rng.lognormal(mu, sigma)))))
        active = list(range(start_index, 12))
        surge_index = active[int(calendar_rng.integers(0, len(active)))]
        low, high = SURGE_BAND
        surge_factor = float(calendar_rng.uniform(low, high))
        item_id = f"{PREFIX}I-{index:04d}"
        profiles[item_id] = BenchProfile(
            item_id=item_id,
            index=index,
            process=process,
            site_id=site_id,
            machine_a=f"{PREFIX}M-{number:02d}-A",
            machine_b=f"{PREFIX}M-{number:02d}-B",
            foreign_site_id=foreign_site_id,
            foreign_machine_id=f"{PREFIX}M-{foreign_number:02d}-A",
            per_box=per_box,
            base_qty=base_qty,
            start_index=start_index,
            surge_index=surge_index,
            surge_factor=surge_factor,
            raw_item=f"합성품목 {index:04d}",
        )
    return profiles


def _movements(profiles, seed: int, generated) -> tuple[list[dict], dict[str, int]]:
    rows = []
    effects = {}
    sequences: dict[tuple[int, str], int] = {}
    months = calendar_months()
    for profile in profiles.values():
        balance = 0 if profile.start_index else _round_positive(profile.base_qty * 12)
        for period in months[profile.start_index:]:
            slot = month_index(period)
            month_factor = float(generated["calendar"].uniform(0.85, 1.15))
            surge = profile.surge_factor if slot == profile.surge_index else 1.0
            inflows = []
            last_day = period.end.day
            production_count = int(generated["movement"].integers(2, 7))
            production_days = [
                int(generated["movement"].integers(1, last_day + 1))
                for _ in range(production_count)
            ]
            production_days.append(int(generated["movement"].integers(26, 29)))
            for day_number in production_days:
                inflows.append(_production(profile, period, day_number, month_factor, surge, generated, seed, sequences))
            if profile.per_box is not None:
                boxes = int(generated["movement"].integers(1, 3))
                box_day = int(generated["movement"].integers(1, last_day + 1))
                inflows.append(_row(
                    profile, period, box_day, "production", "BOX", boxes, _machine(profile, generated["machine"]),
                    seed, sequences,
                ))
            if float(generated["movement"].random()) < 0.55:
                shock = float(generated["movement"].lognormal(0.0, 0.10))
                qty = _round_positive(profile.base_qty * 0.15 * shock)
                outsourced_day = int(generated["movement"].integers(1, last_day + 1))
                inflows.append(_row(profile, period, outsourced_day, "outsourced", "EA", qty, None, seed, sequences))
            return_qty = int(generated["sale"].integers(1, 4))
            return_day = int(generated["sale"].integers(1, last_day + 1))
            inflows.append(_row(profile, period, return_day, "return", "EA", return_qty, None, seed, sequences))
            inflow = sum(_effect(row, profile) for row in inflows)
            fraction = float(generated["sale"].uniform(0.20, 0.55))
            available = balance + inflow
            positive_sale = min(available, int(math.floor(available * fraction)))
            sale_day = int(generated["sale"].integers(1, last_day + 1))
            zero_day = int(generated["sale"].integers(1, last_day + 1))
            sales = [
                _row(profile, period, sale_day, "sale", "EA", positive_sale, None, seed, sequences),
                _row(profile, period, zero_day, "sale", "EA", 0, None, seed, sequences),
            ]
            balance = available - positive_sale
            if balance < 0:
                raise RuntimeError("정상 재고가 음수가 되었다.")
            for row in inflows + sales:
                effects[row["row_id"]] = _effect(row, profile)
                rows.append(row)
    return rows, effects


def _production(profile, period, day_number, month_factor, surge, generated, seed, sequences):
    shock = float(generated["movement"].lognormal(0.0, 0.10))
    quantity = _round_positive(profile.base_qty * shock * month_factor * surge)
    return _row(
        profile, period, day_number, "production", "EA", quantity,
        _machine(profile, generated["machine"]), seed, sequences,
    )


def _machine(profile: BenchProfile, machine_rng) -> str:
    if float(machine_rng.random()) < 0.5:
        return profile.machine_a
    return profile.machine_b


def _ensure_both_machines(rows, profiles, effects) -> None:
    used = {row["machine_id"] for row in rows if row["movement_type"] == "production"}
    for profile in profiles.values():
        for machine_id in (profile.machine_a, profile.machine_b):
            if machine_id in used:
                continue
            for row in rows:
                if row["item_id"] == profile.item_id and row["movement_type"] == "production" and row["unit"] == "EA":
                    row["machine_id"] = machine_id
                    effects[row["row_id"]] = _effect(row, profile)
                    used.add(machine_id)
                    break


def _stocks(profiles, movement_rows, effects, seed: int) -> list[dict]:
    by_item_month: dict[tuple[str, tuple[int, int]], int] = {}
    for row in movement_rows:
        key = (row["item_id"], (row["day"].year, row["day"].month))
        by_item_month[key] = by_item_month.get(key, 0) + effects[row["row_id"]]
    months = calendar_months()
    rows = []
    for profile in profiles.values():
        balance = 0 if profile.start_index else _round_positive(profile.base_qty * 12)
        opening = months[profile.start_index].opening
        rows.append(_stock(opening, profile.item_id, balance, seed))
        for period in months[profile.start_index:]:
            balance += by_item_month.get((profile.item_id, (period.year, period.month)), 0)
            if balance < 0:
                raise RuntimeError("정상 재고가 음수가 되었다.")
            rows.append(_stock(period.closing, profile.item_id, balance, seed))
    return rows


def _approvals(profiles) -> list[dict]:
    rows = []
    months = calendar_months()
    for profile in profiles.values():
        if profile.per_box is None:
            continue
        for period in months[profile.start_index:]:
            stamp = f"{period.year}{period.month:02d}"
            rows.append({
                "proposal_id": f"{PREFIX}APR-{profile.item_id}-{stamp}",
                "reviewer": f"{PREFIX}REVIEWER",
                "decision": "approve",
                "reason": "합성 월말 승인",
                "timestamp": period.closing,
                "candidate_id": f"CONV-{profile.item_id}-{profile.per_box}",
            })
    return rows


def _row(profile, period, day_number, movement_type, unit, quantity, machine_id, seed, sequences):
    day = date(period.year, period.month, day_number)
    key = (profile.index, day.strftime("%Y%m%d"))
    seq = sequences.get(key, 0)
    sequences[key] = seq + 1
    row_id = f"{PREFIX}R-{profile.index:04d}-{key[1]}-{seq:02d}"
    return {
        "row_id": row_id,
        "day": day,
        "site_id": profile.site_id,
        "machine_id": machine_id,
        "movement_type": movement_type,
        "raw_item": profile.raw_item,
        "item_id": profile.item_id,
        "unit": unit,
        "quantity": int(quantity),
        "source_ref": f"{PREFIX}SRC-{seed}-{row_id}",
        "approval_state": "approved",
    }


def _effect(row: dict, profile: BenchProfile) -> int:
    return signed_effect(row["movement_type"], row["unit"], int(row["quantity"]), profile.per_box)


def _stock(snapshot_date, item_id: str, quantity: int, seed: int) -> dict:
    return {
        "snapshot_date": snapshot_date,
        "item_id": item_id,
        "scope_id": GROUP_SCOPE,
        "unit": "EA",
        "quantity": int(quantity),
        "source_ref": f"{PREFIX}STK-{seed}-{snapshot_date.isoformat()}",
    }


def _items(profiles) -> pd.DataFrame:
    rows = []
    for profile in profiles.values():
        rows.append([
            profile.item_id,
            profile.raw_item,
            profile.process,
            "투명" if profile.process == "사출" else "백색",
            "500",
            "몸통",
            profile.per_box,
            "EA",
        ])
    frame = pd.DataFrame(rows, columns=ITEM_COLUMNS)
    frame["ea_per_box"] = pd.array([row[6] for row in rows], dtype="Int64")
    return frame


def _sites(config: BenchmarkConfig) -> pd.DataFrame:
    rows = []
    for index in range(1, config.n_sites + 1):
        process = "사출" if index <= config.n_sites // 2 else "성형"
        for letter in ("A", "B"):
            rows.append([
                f"{PREFIX}SITE-{index:02d}",
                process,
                f"{PREFIX}M-{index:02d}-{letter}",
                date(2025, 1, 1),
                date(2026, 12, 31),
            ])
    return pd.DataFrame(rows, columns=SITE_COLUMNS)


def _approval_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{column: row[column] for column in APPROVAL_COLUMNS} for row in rows], columns=APPROVAL_COLUMNS)


def _require_unique(rows: list[dict]) -> None:
    found = [row["row_id"] for row in rows]
    if len(found) != len(set(found)):
        raise RuntimeError("정상 원장의 row_id가 겹친다.")


def _round_positive(value: float) -> int:
    return max(1, int(math.floor(value + 0.5)))
