"""정상 합성 원장. 수불은 정수 산술로만 만들고 검증 엔진을 호출하지 않는다."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from manuscope.schema import (
    APPROVAL_COLUMNS,
    GROUP_SCOPE,
    ITEM_COLUMNS,
    MOVEMENT_COLUMNS,
    SITE_COLUMNS,
    STOCK_COLUMNS,
)
from manuscope.synth.config import MOVEMENT_DAYS, PREFIX, SynthConfig, calendar_months, month_index


@dataclass(frozen=True)
class ItemProfile:
    item_id: str
    index: int
    process: str
    site_id: str
    machine_id: str
    sibling_id: str
    foreign_site_id: str
    foreign_machine_id: str
    per_box: int | None
    raw_item: str


@dataclass
class SynthBook:
    config: SynthConfig
    seed: int
    items: pd.DataFrame
    site_machines: pd.DataFrame
    movements: pd.DataFrame
    stocks: pd.DataFrame
    approvals: pd.DataFrame
    profiles: dict[str, ItemProfile]
    movement_rows: list[dict]
    stock_rows: list[dict]
    effects: dict[str, int]

    def detection_view(self) -> dict[str, pd.DataFrame]:
        return {
            "items": self.items,
            "site_machines": self.site_machines,
            "movements": self.movements,
            "stocks": self.stocks,
            "approvals": self.approvals,
        }


def build_book(config: SynthConfig, seed: int) -> SynthBook:
    """한 seed의 정상 원장을 메모리에만 만든다. 파일로 쓰지 않는다."""
    if config.n_sites < 2 or config.n_sites % 2 != 0:
        raise ValueError("사업장 수는 사출과 성형을 나눌 수 있는 짝수여야 한다.")
    if config.machines_per_site != 2:
        raise ValueError("사업장마다 같은 공정의 호기 둘을 둔다.")
    profiles = _profiles(config)
    items = _items(profiles)
    sites = _sites(config)
    approvals = _approvals(profiles, seed)
    movement_rows, effects = _movements(profiles, seed)
    stock_rows = _stocks(profiles, movement_rows, effects, seed)
    return SynthBook(
        config=config,
        seed=seed,
        items=items,
        site_machines=sites,
        movements=movement_frame(movement_rows),
        stocks=stock_frame(stock_rows),
        approvals=approvals,
        profiles=profiles,
        movement_rows=movement_rows,
        stock_rows=stock_rows,
        effects=effects,
    )


def movement_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame([{column: row[column] for column in MOVEMENT_COLUMNS} for row in rows], columns=MOVEMENT_COLUMNS)
    frame["quantity"] = pd.array([int(row["quantity"]) for row in rows], dtype="Int64")
    return frame


def stock_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame([{column: row[column] for column in STOCK_COLUMNS} for row in rows], columns=STOCK_COLUMNS)
    frame["quantity"] = pd.array([int(row["quantity"]) for row in rows], dtype="Int64")
    return frame


def signed_effect(movement_type: str, unit: str, quantity: int, per_box: int | None) -> int:
    """기말에 더해지는 EA. 판매만 빼고, 반품은 더한다. BOX는 승인 입수로 바꾼다."""
    if unit == "BOX":
        if per_box is None:
            raise ValueError("입수 없는 BOX의 EA는 추정하지 않는다.")
        ea = quantity * per_box
    elif unit == "EA":
        ea = quantity
    else:
        raise ValueError("정상 원장의 단위는 EA 또는 승인된 BOX만 쓴다.")
    if movement_type == "sale":
        return -ea
    if movement_type in {"production", "outsourced", "return"}:
        return ea
    raise ValueError("허용되지 않은 이동 유형이다.")


def _profiles(config: SynthConfig) -> dict[str, ItemProfile]:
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
        per_box = 24 if index % 2 == 0 else None
        item_id = f"{PREFIX}I-{index:03d}"
        profiles[item_id] = ItemProfile(
            item_id=item_id,
            index=index,
            process=process,
            site_id=site_id,
            machine_id=f"{PREFIX}M-{number:02d}-A",
            sibling_id=f"{PREFIX}M-{number:02d}-B",
            foreign_site_id=foreign_site_id,
            foreign_machine_id=f"{PREFIX}M-{foreign_number:02d}-A",
            per_box=per_box,
            raw_item=f"합성품목 {index:03d}",
        )
    return profiles


def _items(profiles: dict[str, ItemProfile]) -> pd.DataFrame:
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


def _sites(config: SynthConfig) -> pd.DataFrame:
    rows = []
    for index in range(1, config.n_sites + 1):
        process = "사출" if index <= config.n_sites // 2 else "성형"
        for letter in ("A", "B")[: config.machines_per_site]:
            rows.append([
                f"{PREFIX}SITE-{index:02d}",
                process,
                f"{PREFIX}M-{index:02d}-{letter}",
                date(2025, 1, 1),
                date(2026, 12, 31),
            ])
    return pd.DataFrame(rows, columns=SITE_COLUMNS)


def _approvals(profiles: dict[str, ItemProfile], seed: int) -> pd.DataFrame:
    rows = []
    for profile in profiles.values():
        if profile.per_box is None:
            continue
        for period in calendar_months():
            stamp = f"{period.year}{period.month:02d}"
            rows.append([
                f"{PREFIX}APR-{profile.item_id}-{stamp}",
                f"{PREFIX}REVIEWER",
                "approve",
                "합성 월말 승인",
                period.closing,
                f"CONV-{profile.item_id}-{profile.per_box}",
            ])
    del seed
    return pd.DataFrame(rows, columns=APPROVAL_COLUMNS)


def _movements(profiles: dict[str, ItemProfile], seed: int) -> tuple[list[dict], dict[str, int]]:
    rows = []
    effects = {}
    for profile in profiles.values():
        for period in calendar_months():
            slot_rows = _month_rows(profile, period, seed)
            for row in slot_rows:
                effect = signed_effect(row["movement_type"], row["unit"], int(row["quantity"]), profile.per_box)
                effects[row["row_id"]] = effect
                rows.append(row)
    return rows, effects


def _month_rows(profile: ItemProfile, period, seed: int) -> list[dict]:
    index = profile.index
    slot = month_index(period)
    production = 15 + (seed + index * 2 + slot) % 8
    sale = 0 if (seed + index + slot) % 6 == 0 else 4 + (seed + index + slot) % 5
    if profile.per_box is None:
        second = ("production", "EA", 6, profile.machine_id)
    else:
        second = ("production", "BOX", 1, profile.machine_id)
    specs = [
        ("production", "EA", production, profile.machine_id),
        second,
        ("outsourced", "EA", 3, None),
        ("sale", "EA", sale, None),
        ("return", "EA", 1, None),
        ("sale", "EA", 0, None),
    ]
    rows = []
    for slot_index, (movement_type, unit, quantity, machine_id) in enumerate(specs):
        row_id = f"{PREFIX}R-{index:03d}-{period.year}{period.month:02d}-{slot_index}"
        rows.append({
            "row_id": row_id,
            "day": date(period.year, period.month, MOVEMENT_DAYS[slot_index]),
            "site_id": profile.site_id,
            "machine_id": machine_id,
            "movement_type": movement_type,
            "raw_item": profile.raw_item,
            "item_id": profile.item_id,
            "unit": unit,
            "quantity": quantity,
            "source_ref": f"{PREFIX}SRC-{seed}-{row_id}",
            "approval_state": "approved",
        })
    return rows


def _stocks(profiles: dict[str, ItemProfile], movement_rows: list[dict], effects: dict[str, int], seed: int) -> list[dict]:
    by_item_month: dict[tuple[str, tuple[int, int]], int] = {}
    for row in movement_rows:
        key = (row["item_id"], (row["day"].year, row["day"].month))
        by_item_month[key] = by_item_month.get(key, 0) + effects[row["row_id"]]
    rows = []
    for profile in profiles.values():
        balance = 200 + profile.index * 5 + (seed % 20)
        opening_date = calendar_months()[0].opening
        rows.append(_stock(opening_date, profile.item_id, balance, seed))
        for period in calendar_months():
            balance += by_item_month.get((profile.item_id, (period.year, period.month)), 0)
            if balance < 0:
                raise ValueError("정상 재고가 음수가 되었다.")
            rows.append(_stock(period.closing, profile.item_id, balance, seed))
    return rows


def _stock(snapshot_date: date, item_id: str, quantity: int, seed: int) -> dict:
    return {
        "snapshot_date": snapshot_date,
        "item_id": item_id,
        "scope_id": GROUP_SCOPE,
        "unit": "EA",
        "quantity": quantity,
        "source_ref": f"{PREFIX}STK-{seed}-{snapshot_date.isoformat()}",
    }
