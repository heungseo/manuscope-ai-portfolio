"""결함 주입. 구조적으로 거부되는 행의 EA는 추정하지 않는다."""

from __future__ import annotations

import random
from dataclasses import dataclass

from manuscope.schema import Period
from manuscope.synth.book import ItemProfile, SynthBook
from manuscope.synth.config import PREFIX, SPLIT_BOUNDARY, eligible_periods

# 유형, 하위유형, 라벨, ML 기여 여부.
SUBTYPES = (
    ("unit_typo", "illegal_unit", "defect", True),
    ("unit_typo", "legal_unit", "defect", True),
    ("machine_conflict", "site", "defect", True),
    ("machine_conflict", "process", "defect", True),
    ("machine_conflict", "control_swap", "control", False),
    ("duplicate", "same_row_id", "defect", True),
    ("duplicate", "other_row_id", "defect", True),
    ("missing", "movement", "defect", True),
    ("digit_sign", "digit", "defect", True),
    ("digit_sign", "negative_sale", "rule_only", False),
    ("range_flow", "high_production", "defect", True),
)
PROPAGATES = {
    "illegal_unit": False,
    "legal_unit": True,
    "site": False,
    "process": False,
    "control_swap": False,
    "same_row_id": False,
    "other_row_id": True,
    "movement": True,
    "digit": True,
    "negative_sale": False,
    "high_production": True,
}


@dataclass(frozen=True)
class Mutation:
    rows: list[dict]
    erp_delta: int
    original_value: str
    new_value: str
    deletion_key: str


def subtype_spec(name: str) -> tuple[str, str, str, bool]:
    for spec in SUBTYPES:
        if spec[1] == name:
            return spec
    raise KeyError(name)


def compatible(row: dict, profile: ItemProfile, subtype: str) -> bool:
    kind = row["movement_type"]
    unit = row["unit"]
    quantity = int(row["quantity"])
    if subtype == "legal_unit":
        return kind == "production" and unit == "EA" and profile.per_box is not None
    if subtype == "negative_sale":
        return kind == "sale" and quantity > 0
    if subtype in {"illegal_unit", "digit", "high_production", "site", "process", "control_swap"}:
        return kind == "production" and unit == "EA" and row["machine_id"] is not None
    if subtype in {"same_row_id", "other_row_id", "movement"}:
        return True
    return False


def mutate(row: dict, profile: ItemProfile, effect: int, subtype: str) -> Mutation:
    """한 행의 변경과, 합법 수량이 ERP에 남기는 차이만 돌려준다."""
    updated = dict(row)
    quantity = int(row["quantity"])
    if subtype == "illegal_unit":
        updated["unit"] = "KG"
        return Mutation([updated], 0, f"EA:{quantity}", f"KG:{quantity}", "")
    if subtype == "legal_unit":
        updated["unit"] = "BOX"
        updated["quantity"] = 1
        return Mutation([updated], profile.per_box - quantity, f"EA:{quantity}", "BOX:1", "")
    if subtype == "site":
        updated["machine_id"] = profile.foreign_machine_id
        return Mutation(
            [updated], 0,
            f"machine:{row['machine_id']}",
            f"machine:{profile.foreign_machine_id}",
            "",
        )
    if subtype == "process":
        updated["site_id"] = profile.foreign_site_id
        updated["machine_id"] = profile.foreign_machine_id
        return Mutation(
            [updated], 0,
            f"site:{row['site_id']}|machine:{row['machine_id']}",
            f"site:{profile.foreign_site_id}|machine:{profile.foreign_machine_id}",
            "",
        )
    if subtype == "control_swap":
        updated["machine_id"] = profile.sibling_id
        return Mutation([updated], 0, f"machine:{row['machine_id']}", f"machine:{profile.sibling_id}", "")
    if subtype == "same_row_id":
        return Mutation([dict(row), dict(row)], 0, "row_id:1", "row_id:2", "")
    if subtype == "other_row_id":
        extra = dict(row)
        extra["row_id"] = f"{PREFIX}X-{row['row_id']}"
        return Mutation([dict(row), extra], effect, "rows:1", f"rows:2:{extra['row_id']}", "")
    if subtype == "movement":
        return Mutation([], -effect, f"present:{row['row_id']}", "deleted", row["row_id"])
    if subtype == "digit":
        updated["quantity"] = quantity * 10
        return Mutation([updated], quantity * 9, f"EA:{quantity}", f"EA:{quantity * 10}", "")
    if subtype == "negative_sale":
        updated["quantity"] = -quantity
        return Mutation([updated], 0, f"sale:{quantity}", f"sale:{-quantity}", "")
    if subtype == "high_production":
        updated["quantity"] = quantity + 3000
        return Mutation([updated], 3000, f"EA:{quantity}", f"EA:{quantity + 3000}", "")
    raise KeyError(subtype)


def eligible_rows(book: SynthBook, split: str) -> list[dict]:
    allowed = {(period.year, period.month) for period in eligible_periods(split)}
    return [
        dict(row)
        for row in book.movement_rows
        if (row["day"].year, row["day"].month) in allowed
    ]


def select_rate_targets(book: SynthBook, split: str, numerator: int, denominator: int, seed: int) -> list[tuple[dict, str]]:
    """주입 행 수 = 대상 행 수 * 분자 // 분모. 행 선택은 random.Random(seed)만 쓴다."""
    rows = eligible_rows(book, split)
    count = len(rows) * numerator // denominator
    rng = random.Random(seed)
    pools = {}
    for _anomaly, subtype, _label, _ml in SUBTYPES:
        pool = [row for row in rows if compatible(row, book.profiles[row["item_id"]], subtype)]
        rng.shuffle(pool)
        pools[subtype] = pool
    chosen = []
    used = set()
    cursor = {spec[1]: 0 for spec in SUBTYPES}
    cycle = 0
    while len(chosen) < count and cycle < count * len(SUBTYPES) + len(rows):
        subtype = SUBTYPES[cycle % len(SUBTYPES)][1]
        cycle += 1
        pool = pools[subtype]
        while cursor[subtype] < len(pool) and pool[cursor[subtype]]["row_id"] in used:
            cursor[subtype] += 1
        if cursor[subtype] >= len(pool):
            continue
        row = pool[cursor[subtype]]
        cursor[subtype] += 1
        used.add(row["row_id"])
        chosen.append((row, subtype))
    if len(chosen) != count:
        raise RuntimeError("주입 가능한 행이 설계 주입 수보다 적다.")
    return chosen


def first_target(book: SynthBook, subtype: str, split: str) -> dict:
    rows = sorted(eligible_rows(book, split), key=lambda row: row["row_id"])
    for row in rows:
        if compatible(row, book.profiles[row["item_id"]], subtype):
            return row
    raise RuntimeError(f"{subtype}에 맞는 주입 행이 없다.")


def apply_targets(
    book: SynthBook,
    targets: list[tuple[dict, str]],
    *,
    split: str,
    numerator: int,
    denominator: int,
    stress: bool,
) -> tuple[list[dict], list[dict], list[dict]]:
    """이동 사본과 ERP 사본에만 반영한다. 같은 스냅숏 날짜는 한 번만 더한다."""
    replacements = {row["row_id"]: [dict(row)] for row in book.movement_rows}
    stocks = [dict(row) for row in book.stock_rows]
    truth_rows = []
    boundary = SPLIT_BOUNDARY[split]
    experiment_id = f"{PREFIX}EXP-{book.config.name}-{book.seed}-{split}-{numerator}-{denominator}"
    for row, subtype in targets:
        profile = book.profiles[row["item_id"]]
        mutation = mutate(row, profile, book.effects[row["row_id"]], subtype)
        replacements[row["row_id"]] = mutation.rows
        if mutation.erp_delta != 0:
            _carry(stocks, row["item_id"], Period(row["day"].year, row["day"].month), mutation.erp_delta, boundary)
        anomaly, subtype_name, label, ml_contribution = subtype_spec(subtype)
        truth_rows.append({
            "experiment_id": experiment_id,
            "seed": book.seed,
            "split": split,
            "rate_numerator": numerator,
            "rate_denominator": denominator,
            "anomaly_type": anomaly,
            "subtype": subtype_name,
            "label": label,
            "ml_contribution": ml_contribution,
            "propagates_to_erp": PROPAGATES[subtype_name],
            "stress": stress,
            "row_id": row["row_id"],
            "item_id": row["item_id"],
            "month": f"{row['day'].year}-{row['day'].month:02d}",
            "original_value": mutation.original_value,
            "new_value": mutation.new_value,
            "deletion_key": mutation.deletion_key,
            "erp_delta": mutation.erp_delta,
        })
    movements = []
    for row in book.movement_rows:
        movements.extend(replacements[row["row_id"]])
    return movements, stocks, truth_rows


def stress_targets(book: SynthBook, split: str) -> list[tuple[dict, str]]:
    """한 품목-월의 생산 두 행에 자릿수와 단위 오기를 같이 넣는다. 설계 주입률 밖이다."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in eligible_rows(book, split):
        profile = book.profiles[row["item_id"]]
        if not compatible(row, profile, "digit"):
            continue
        key = (row["item_id"], f"{row['day'].year}-{row['day'].month:02d}")
        grouped.setdefault(key, []).append(row)
    for key in sorted(grouped):
        rows = sorted(grouped[key], key=lambda row: row["row_id"])
        if len(rows) >= 2:
            return [(rows[0], "digit"), (rows[1], "illegal_unit")]
    raise RuntimeError("복합 스트레스에 쓸 생산 행이 없다.")


def _carry(stocks: list[dict], item_id: str, month: Period, delta: int, boundary) -> None:
    for row in stocks:
        if row["item_id"] != item_id:
            continue
        day = row["snapshot_date"]
        if day < month.closing or day >= boundary:
            continue
        row["quantity"] = int(row["quantity"]) + delta
