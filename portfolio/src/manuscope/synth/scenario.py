"""한 seed·주입률의 12개월 시나리오. 정답은 탐지 입력에 넣지 않는다."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

import pandas as pd

from manuscope.schema import GROUP_SCOPE, Period
from manuscope.synth.benchmark_config import (
    ASSUMPTIONS,
    CARRY_POLICY,
    CONTROL_ASSUMPTION,
    INTENSITY_BANDS,
    RATE_MEANING,
    ROW_RATE_FORMULA,
    STEP3_SHA,
    BenchmarkConfig,
)
from manuscope.synth.book import movement_frame, signed_effect, stock_frame
from manuscope.synth.config import calendar_months, split_of
from manuscope.synth.stochastic import BenchmarkBook, build_benchmark, profile_metadata, streams

SOURCE_COLUMNS = [
    "source_id", "seed", "split", "anomaly_type", "subtype", "evaluation_group",
    "intensity", "intensity_factor", "original_value", "new_value", "deletion_key",
    "item_id", "source_month", "row_id", "erp_delta", "propagates_to_erp",
    "counts_as_error", "observation_ids", "duplicate_group",
]
OBSERVATION_COLUMNS = [
    "observation_id", "row_id", "item_id", "month", "evaluation_group", "label",
    "judgment_target", "counts_as_row_positive", "duplicate_group", "duplicate_role",
    "subtype", "source_month",
]
ITEM_MONTH_COLUMNS = [
    "item_id", "month", "scope_id", "split", "source_error_count", "control_count",
    "injection_count", "new_source", "carry_only", "balance_delta", "state",
]
# 다섯째 값은 약·중·강 연속 배율이다. 자릿수 ×10/÷10은 그 배율과 섞지 않는다.
SPECS = (
    ("unit_typo", "illegal_unit", "rule_only", False, False),
    ("unit_typo", "legal_unit", "ml_candidate", True, False),
    ("machine_conflict", "site", "rule_only", False, False),
    ("machine_conflict", "process", "rule_only", False, False),
    ("machine_conflict", "control_swap", "control", False, False),
    ("duplicate", "same_row_id", "rule_only", False, False),
    ("duplicate", "other_row_id", "ml_candidate", True, False),
    ("missing", "movement", "month_only", True, False),
    ("digit_sign", "digit", "ml_candidate", True, False),
    ("digit_sign", "digit_div_10", "ml_candidate", True, False),
    ("digit_sign", "negative_sale", "rule_only", False, False),
    ("range_flow", "range_shift", "ml_candidate", True, True),
    ("range_flow", "range_decrease", "ml_candidate", True, True),
)
QUANTITY_SUBTYPES = frozenset({
    "legal_unit", "other_row_id", "movement", "digit", "digit_div_10", "range_shift", "range_decrease",
})
ROW_POSITIVE_GROUPS = frozenset({"rule_only", "ml_candidate"})


@dataclass
class Mutation:
    rows: list[tuple[dict, str]]
    erp_delta: int
    original_value: str
    new_value: str
    deletion_key: str
    duplicate_group: str


@dataclass
class Scenario:
    book: BenchmarkBook
    movements: pd.DataFrame
    movement_rows: list[dict]
    stocks_clean: pd.DataFrame
    stocks_contaminated: pd.DataFrame
    stock_rows_clean: list[dict]
    stock_rows_contaminated: list[dict]
    observations: pd.DataFrame
    source_truth: pd.DataFrame
    observation_truth: pd.DataFrame
    item_month_truth: pd.DataFrame
    manifest: dict

    def engine_view(self, erp: str) -> dict[str, pd.DataFrame]:
        stocks = self.stocks_clean if erp == "clean" else self.stocks_contaminated
        if erp not in {"clean", "contaminated"}:
            raise KeyError(erp)
        return {
            "items": self.book.items,
            "site_machines": self.book.site_machines,
            "movements": self.movements,
            "stocks": stocks,
            "approvals": self.book.approvals,
        }


def require_identity(code_sha: str) -> str:
    if not str(STEP3_SHA).strip():
        raise RuntimeError("STEP3 SHA가 비어 있으면 본 실험을 실행하지 않는다.")
    cleaned = "" if code_sha is None else str(code_sha).strip()
    if not cleaned:
        raise RuntimeError("code_sha가 비어 있으면 본 실험을 실행하지 않는다.")
    return cleaned


def build_scenario(config: BenchmarkConfig, seed: int, numerator: int, denominator: int, code_sha: str) -> Scenario:
    identity = require_identity(code_sha)
    started = time.perf_counter()
    book = build_benchmark(config, seed)
    scenario = inject_stratified(book, numerator, denominator, identity)
    scenario.manifest["elapsed_seconds"] = time.perf_counter() - started
    return scenario


def inject_stratified(book: BenchmarkBook, numerator: int, denominator: int, code_sha: str) -> Scenario:
    identity = require_identity(code_sha)
    generated, _fingerprint = streams(book.seed)
    targets = _select_targets(book, numerator, denominator, generated["inject"])
    factors = _factors_for(targets, generated["intensity"])
    paired = [((row, subtype), factor, band) for (row, subtype), (factor, band) in zip(targets, factors)]
    return _assemble(book, paired, numerator, denominator, identity, stress=False)


def inject_case(
    book: BenchmarkBook,
    subtype: str,
    *,
    code_sha: str,
    year: int,
    month: int,
    factor: float = 1.5,
) -> Scenario:
    """한 건만 넣는 확인용 시나리오다. 설계 주입률 집계에는 넣지 않는다."""
    identity = require_identity(code_sha)
    row = _first_row(book, subtype, year, month)
    band = "none"
    for name, (low, high) in INTENSITY_BANDS.items():
        if low <= factor < high:
            band = name
            break
    return _assemble(book, [((row, subtype), factor, band)], 0, 1, identity, stress=False)


def population_summary(scenario: Scenario) -> dict:
    source = scenario.source_truth
    observed = scenario.observation_truth
    groups = {name: int((source["evaluation_group"] == name).sum()) for name in ("rule_only", "ml_candidate", "month_only", "control")}
    return {
        "source_events": int(len(source)),
        "error_events": int(source["counts_as_error"].sum()),
        "control_events": groups["control"],
        "by_group": groups,
        "row_positives": int(observed["counts_as_row_positive"].sum()) if len(observed) else 0,
        "month_only_events": groups["month_only"],
        "observed_rows": int(len(scenario.movements)),
        "control_rows": int((observed["evaluation_group"] == "control").sum()) if len(observed) else 0,
    }


def _select_targets(book: BenchmarkBook, numerator: int, denominator: int, rng) -> list[tuple[dict, str]]:
    chosen = []
    for split in ("train", "validation", "test"):
        rows = [row for row in book.movement_rows if split_of(row["day"]) == split]
        count = len(rows) * numerator // denominator
        chosen.extend(_take(book, rows, count, rng))
    return chosen


def _take(book, rows, count, rng) -> list[tuple[dict, str]]:
    if count == 0:
        return []
    pools = {}
    for _anomaly, subtype, _group, _propagates, _banded in SPECS:
        pool = [row for row in rows if _compatible(book, row, subtype)]
        order = [int(index) for index in rng.permutation(len(pool))] if pool else []
        pools[subtype] = [pool[index] for index in order]
    cursor = {spec[1]: 0 for spec in SPECS}
    used = set()
    picked = []
    cycle = 0
    limit = count * len(SPECS) + len(rows) + 1
    while len(picked) < count and cycle < limit:
        subtype = SPECS[cycle % len(SPECS)][1]
        cycle += 1
        pool = pools[subtype]
        while cursor[subtype] < len(pool) and pool[cursor[subtype]]["row_id"] in used:
            cursor[subtype] += 1
        if cursor[subtype] >= len(pool):
            continue
        row = pool[cursor[subtype]]
        cursor[subtype] += 1
        used.add(row["row_id"])
        picked.append((row, subtype))
    if len(picked) != count:
        raise RuntimeError("설계 주입 수만큼 실제 변동이 있는 행을 고르지 못했다.")
    return picked


def _factors_for(targets, rng) -> list[tuple[float, str]]:
    bands = ("weak", "medium", "strong")
    factors = []
    banded = 0
    for _row, subtype in targets:
        _anomaly, _name, _group, _propagates, uses_band = _spec(subtype)
        if not uses_band:
            factors.append((1.0, "none"))
            continue
        band = bands[banded % 3]
        low, high = INTENSITY_BANDS[band]
        factors.append((float(rng.uniform(low, high)), band))
        banded += 1
    return factors


def _assemble(book, paired, numerator, denominator, code_sha, stress: bool) -> Scenario:
    replacements = {row["row_id"]: [(dict(row), "unchanged")] for row in book.movement_rows}
    stocks = [dict(row) for row in book.stock_rows]
    pending = []
    for (row, subtype), factor, band in paired:
        profile = book.profiles[row["item_id"]]
        mutation = _mutate(book, row, profile, book.effects[row["row_id"]], subtype, factor)
        if mutation.original_value == mutation.new_value:
            raise RuntimeError("변동이 없는 주입은 남기지 않는다.")
        if subtype in QUANTITY_SUBTYPES and mutation.erp_delta == 0:
            raise RuntimeError("수량형 결함의 부호 있는 EA 차이가 0이다.")
        replacements[row["row_id"]] = mutation.rows
        if mutation.erp_delta != 0:
            _carry(stocks, row["item_id"], Period(row["day"].year, row["day"].month), mutation.erp_delta)
        pending.append((row, subtype, factor, band, mutation))
    movement_rows = []
    observations = []
    roles = []
    for original in book.movement_rows:
        for new_row, role in replacements[original["row_id"]]:
            observation_id = f"{PREFIX_OBS}{len(movement_rows):07d}"
            movement_rows.append(new_row)
            observations.append({
                "observation_id": observation_id,
                "row_id": new_row["row_id"],
                "position": len(movement_rows) - 1,
                "item_id": new_row["item_id"],
            })
            roles.append((original["row_id"], role, observation_id))
    role_ids = {}
    for original_id, role, observation_id in roles:
        role_ids.setdefault(original_id, {}).setdefault(role, []).append(observation_id)
    source_rows = []
    observation_rows = []
    for index, (row, subtype, factor, band, mutation) in enumerate(pending):
        anomaly, name, group, allowed, uses_band = _spec(subtype)
        observed = role_ids.get(row["row_id"], {})
        observation_ids = _ids_for(observed, subtype)
        if subtype == "digit":
            intensity, intensity_factor = "x10", "10"
        elif subtype == "digit_div_10":
            intensity, intensity_factor = "div10", "0.1"
        elif uses_band:
            intensity, intensity_factor = band, f"{factor:.8f}"
        else:
            intensity, intensity_factor = "none", ""
        source_rows.append({
            "source_id": f"SYN-S-{index:05d}",
            "seed": book.seed,
            "split": split_of(row["day"]),
            "anomaly_type": anomaly,
            "subtype": name,
            "evaluation_group": group,
            "intensity": intensity,
            "intensity_factor": intensity_factor,
            "original_value": mutation.original_value,
            "new_value": mutation.new_value,
            "deletion_key": mutation.deletion_key,
            "item_id": row["item_id"],
            "source_month": f"{row['day'].year}-{row['day'].month:02d}",
            "row_id": row["row_id"],
            "erp_delta": mutation.erp_delta,
            "propagates_to_erp": bool(allowed and mutation.erp_delta != 0),
            "counts_as_error": group != "control",
            "observation_ids": ",".join(observation_ids),
            "duplicate_group": mutation.duplicate_group,
        })
        observation_rows.extend(_observation_records(row, subtype, group, mutation, observed))
    labeled = {record["observation_id"] for record in observation_rows}
    for observed_row, movement in zip(observations, movement_rows):
        if observed_row["observation_id"] in labeled:
            continue
        month_text = f"{movement['day'].year}-{movement['day'].month:02d}"
        observation_rows.append(_observation(
            observed_row["observation_id"], movement, month_text, "", "", "", "", False,
        ))
    clean_map = _quantity_map(book.stock_rows)
    dirty_map = _quantity_map(stocks)
    item_month_rows = _item_months(book, source_rows, clean_map, dirty_map)
    source = pd.DataFrame(source_rows, columns=SOURCE_COLUMNS)
    observed_frame = pd.DataFrame(observation_rows, columns=OBSERVATION_COLUMNS)
    item_months = pd.DataFrame(item_month_rows, columns=ITEM_MONTH_COLUMNS)
    movements = movement_frame(movement_rows)
    clean_stocks = stock_frame(book.stock_rows)
    contaminated = stock_frame(stocks)
    manifest = _manifest(
        book, source, observed_frame, item_months, movements, clean_stocks, contaminated,
        numerator, denominator, code_sha, stress,
    )
    return Scenario(
        book, movements, movement_rows, clean_stocks, contaminated, book.stock_rows, stocks,
        pd.DataFrame(observations), source, observed_frame, item_months, manifest,
    )


def _observation_records(row, subtype, group, mutation, observed) -> list[dict]:
    month = f"{row['day'].year}-{row['day'].month:02d}"
    records = []
    if subtype == "movement":
        return records
    if subtype == "same_row_id":
        for observation_id in observed.get("duplicate_member", []):
            records.append(_observation(observation_id, row, month, group, subtype, mutation.duplicate_group, "member", True))
        return records
    if subtype == "other_row_id":
        for observation_id in observed.get("original", []):
            records.append(_observation(observation_id, row, month, "", subtype, mutation.duplicate_group, "original", False))
        extra_row_id = mutation.rows[1][0]["row_id"]
        for observation_id in observed.get("extra", []):
            records.append(_observation(
                observation_id, row, month, group, subtype, mutation.duplicate_group, "extra", True, row_id=extra_row_id,
            ))
        return records
    role = "control" if group == "control" else "mutated"
    for observation_id in observed.get(role, []):
        records.append(_observation(
            observation_id, row, month, group, subtype, "", "",
            group in ROW_POSITIVE_GROUPS,
        ))
    return records


def _observation(observation_id, row, month, group, subtype, duplicate_group, role, positive, row_id=None) -> dict:
    return {
        "observation_id": observation_id,
        "row_id": row["row_id"] if row_id is None else row_id,
        "item_id": row["item_id"],
        "month": month,
        "evaluation_group": group,
        "label": "normal" if group == "" else group,
        "judgment_target": group in ROW_POSITIVE_GROUPS,
        "counts_as_row_positive": bool(positive and group in ROW_POSITIVE_GROUPS),
        "duplicate_group": duplicate_group,
        "duplicate_role": role,
        "subtype": subtype,
        "source_month": month if subtype else "",
    }


def _ids_for(observed, subtype) -> list[str]:
    if subtype == "movement":
        return []
    if subtype == "same_row_id":
        return observed.get("duplicate_member", [])
    if subtype == "other_row_id":
        return observed.get("extra", [])
    role = "control" if subtype == "control_swap" else "mutated"
    return observed.get(role, [])


def _item_months(book, source_rows, clean_map, dirty_map) -> list[dict]:
    """활동 품목-월을 모두 남긴다. 주입이 없는 달은 명시적 정상이다."""
    records = {}
    for profile in book.profiles.values():
        for period in calendar_months()[profile.start_index:]:
            month_text = f"{period.year}-{period.month:02d}"
            records[(profile.item_id, month_text)] = _blank_month(profile.item_id, month_text)
    for source in source_rows:
        slot = records[(source["item_id"], source["source_month"])]
        slot["injection_count"] += 1
        if source["evaluation_group"] == "control":
            slot["control_count"] += 1
        else:
            slot["source_error_count"] += 1
    for (item_id, month_text), slot in records.items():
        year, month = (int(part) for part in month_text.split("-"))
        closing = Period(year, month).closing
        delta = dirty_map.get((closing, item_id), 0) - clean_map.get((closing, item_id), 0)
        slot["balance_delta"] = delta
        slot["new_source"] = slot["source_error_count"] > 0
        slot["carry_only"] = delta != 0 and slot["injection_count"] == 0
        if slot["source_error_count"] > 0:
            slot["state"] = "error"
        elif slot["control_count"] > 0:
            slot["state"] = "control"
        elif slot["carry_only"]:
            slot["state"] = "carry"
        else:
            slot["state"] = "normal"
    return list(records.values())


def _blank_month(item_id: str, month_text: str) -> dict:
    year, month = (int(part) for part in month_text.split("-"))
    return {
        "item_id": item_id,
        "month": month_text,
        "scope_id": GROUP_SCOPE,
        "split": split_of(date_of(year, month)),
        "source_error_count": 0,
        "control_count": 0,
        "injection_count": 0,
        "new_source": False,
        "carry_only": False,
        "balance_delta": 0,
        "state": "normal",
    }


def _mutate(book, row, profile, effect, subtype, factor) -> Mutation:
    updated = dict(row)
    quantity = int(row["quantity"])
    if subtype == "illegal_unit":
        updated["unit"] = "KG"
        return Mutation([(updated, "mutated")], 0, f"EA:{quantity}", f"KG:{quantity}", "", "")
    if subtype == "legal_unit":
        updated["unit"] = "BOX"
        updated["quantity"] = 1
        delta = int(profile.per_box) - quantity
        return Mutation([(updated, "mutated")], delta, f"EA:{quantity}", "BOX:1", "", "")
    if subtype == "site":
        updated["machine_id"] = profile.foreign_machine_id
        return Mutation([(updated, "mutated")], 0, f"machine:{row['machine_id']}", f"machine:{profile.foreign_machine_id}", "", "")
    if subtype == "process":
        updated["site_id"] = profile.foreign_site_id
        updated["machine_id"] = profile.foreign_machine_id
        return Mutation([(updated, "mutated")], 0, f"site:{row['site_id']}|machine:{row['machine_id']}", f"site:{profile.foreign_site_id}|machine:{profile.foreign_machine_id}", "", "")
    if subtype == "control_swap":
        swapped = profile.machine_b if row["machine_id"] == profile.machine_a else profile.machine_a
        updated["machine_id"] = swapped
        return Mutation([(updated, "control")], 0, f"machine:{row['machine_id']}", f"machine:{swapped}", "", "")
    if subtype == "same_row_id":
        group = f"DUP-{row['row_id']}"
        return Mutation([(dict(row), "duplicate_member"), (dict(row), "duplicate_member")], 0, "row_id:1", "row_id:2", "", group)
    if subtype == "other_row_id":
        extra = dict(row)
        extra["row_id"] = _next_row_id(book.movement_rows, profile.index, row["day"])
        extra["source_ref"] = f"SYN-SRC-{book.seed}-{extra['row_id']}"
        group = f"DUP-{row['row_id']}"
        return Mutation([(dict(row), "original"), (extra, "extra")], effect, "rows:1", f"rows:2:{extra['row_id']}", "", group)
    if subtype == "movement":
        return Mutation([], -effect, f"present:{row['row_id']}", "deleted", row["row_id"], "")
    if subtype == "digit":
        new_qty = quantity * 10
        updated["quantity"] = new_qty
        return Mutation([(updated, "mutated")], new_qty - quantity, f"EA:{quantity}", f"EA:{new_qty}", "", "")
    if subtype == "digit_div_10":
        new_qty = quantity // 10
        if new_qty < 1 or new_qty == quantity:
            raise RuntimeError("10으로 나눈 수량이 양의 새 관측이 아니다.")
        updated["quantity"] = new_qty
        return Mutation([(updated, "mutated")], new_qty - quantity, f"EA:{quantity}", f"EA:{new_qty}", "", "")
    if subtype == "negative_sale":
        updated["quantity"] = -quantity
        return Mutation([(updated, "mutated")], 0, f"sale:{quantity}", f"sale:{-quantity}", "", "")
    if subtype == "range_shift":
        shift = max(1, int(math.floor(profile.base_qty * (factor - 1.0) + 0.5)))
        new_qty = quantity + shift
        updated["quantity"] = new_qty
        return Mutation([(updated, "mutated")], shift, f"EA:{quantity}", f"EA:{new_qty}", "", "")
    if subtype == "range_decrease":
        shift = max(1, int(math.floor(profile.base_qty * (factor - 1.0) + 0.5)))
        if shift >= quantity:
            shift = quantity - 1
        if shift < 1:
            raise RuntimeError("감소 배율이 수량을 바꾸지 못한다.")
        new_qty = quantity - shift
        updated["quantity"] = new_qty
        return Mutation([(updated, "mutated")], -shift, f"EA:{quantity}", f"EA:{new_qty}", "", "")
    raise KeyError(subtype)


def _compatible(book, row, subtype) -> bool:
    profile = book.profiles[row["item_id"]]
    effect = book.effects[row["row_id"]]
    kind = row["movement_type"]
    unit = row["unit"]
    quantity = int(row["quantity"])
    if subtype == "legal_unit":
        return (
            kind == "production" and unit == "EA" and profile.per_box is not None
            and quantity != int(profile.per_box)
        )
    if subtype == "negative_sale":
        return kind == "sale" and quantity > 0
    if subtype in {"illegal_unit", "site", "process", "control_swap"}:
        return kind == "production" and unit == "EA" and row["machine_id"] is not None
    if subtype == "digit_div_10":
        return kind == "production" and unit == "EA" and effect != 0 and quantity >= 10
    if subtype == "range_decrease":
        return kind == "production" and unit == "EA" and effect != 0 and quantity >= 2
    if subtype in {"digit", "range_shift", "movement", "other_row_id"}:
        return kind == "production" and unit == "EA" and effect != 0
    if subtype == "same_row_id":
        return True
    return False


def _first_row(book, subtype, year, month) -> dict:
    rows = [
        row for row in book.movement_rows
        if row["day"].year == year and row["day"].month == month and _compatible(book, row, subtype)
    ]
    if not rows:
        raise RuntimeError(f"{subtype}에 맞는 {year}-{month:02d} 행이 없다.")
    return sorted(rows, key=lambda row: row["row_id"])[0]


def _carry(stocks, item_id: str, month: Period, delta: int) -> None:
    for row in stocks:
        if row["item_id"] != item_id:
            continue
        if row["snapshot_date"] < month.closing:
            continue
        row["quantity"] = int(row["quantity"]) + delta


def _next_row_id(rows, item_index: int, day) -> str:
    prefix = f"SYN-R-{item_index:04d}-{day.strftime('%Y%m%d')}-"
    seq = -1
    for row in rows:
        if str(row["row_id"]).startswith(prefix):
            seq = max(seq, int(str(row["row_id"]).rsplit("-", 1)[1]))
    return f"{prefix}{seq + 1:02d}"


def _spec(subtype: str):
    for spec in SPECS:
        if spec[1] == subtype:
            return spec
    raise KeyError(subtype)


def _manifest(book, source, observed, item_months, movements, clean_stocks, contaminated, numerator, denominator, code_sha, stress) -> dict:
    payload = {
        "assumptions": "\n".join(book.assumptions),
        "items": book.items,
        "site_machines": book.site_machines,
        "approvals": book.approvals,
        "movements": movements,
        "stocks_clean": clean_stocks,
        "stocks_contaminated": contaminated,
        "source_truth": source,
        "observation_truth": observed,
        "item_month_truth": item_months,
        "profiles": pd.DataFrame(profile_metadata(book)),
    }
    counts = {}
    for name in source["evaluation_group"].tolist():
        counts[name] = counts.get(name, 0) + 1
    by_split = {}
    for name in source["split"].tolist():
        by_split[name] = by_split.get(name, 0) + 1
    by_subtype = {}
    for name in source["subtype"].tolist():
        by_subtype[name] = by_subtype.get(name, 0) + 1
    by_intensity = {}
    for name in source["intensity"].tolist():
        by_intensity[name] = by_intensity.get(name, 0) + 1
    by_state = {}
    for name in item_months["state"].tolist():
        by_state[name] = by_state.get(name, 0) + 1
    return {
        "config_name": book.config.name,
        "seed": book.seed,
        "step3_sha": STEP3_SHA,
        "code_sha": code_sha,
        "data_hash": canonical_hash(payload),
        "carry_policy": CARRY_POLICY,
        "rate_meaning": RATE_MEANING,
        "row_rate_formula": ROW_RATE_FORMULA,
        "rate_numerator": numerator,
        "rate_denominator": denominator,
        "control_assumption": CONTROL_ASSUMPTION,
        "injected_rows": int(len(source)),
        "error_events": int(source["counts_as_error"].sum()) if len(source) else 0,
        "counts_by_group": counts,
        "counts_by_split": by_split,
        "counts_by_subtype": by_subtype,
        "counts_by_intensity": by_intensity,
        "item_month_states": by_state,
        "quantity_reselect": (
            "signed EA delta must be nonzero; unchanged pack conversions are removed from the subtype pool; "
            "the rate denominator remains every movement row in the split"
        ),
        "numpy_fingerprint": book.fingerprint,
        "stress": stress,
        "ml_candidate_meaning": "observable_candidate_not_detection_success",
    }


def canonical_hash(payload: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(payload):
        value = payload[name]
        _put(digest, name)
        if isinstance(value, str):
            _put(digest, value)
            continue
        frame = value
        _put(digest, str(len(frame.columns)))
        for column in frame.columns:
            _put(digest, str(column))
        _put(digest, str(len(frame)))
        for row in frame.itertuples(index=False, name=None):
            for cell in row:
                _put(digest, _cell(cell))
    return digest.hexdigest()


def _put(digest: hashlib.sha256, text: str) -> None:
    raw = text.encode("utf-8")
    digest.update(len(raw).to_bytes(4, "big"))
    digest.update(raw)


def _cell(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat) and not isinstance(value, str):
        return isoformat()
    if isinstance(value, int):
        return str(int(value))
    return str(value)


def _quantity_map(rows) -> dict[tuple, int]:
    return {(row["snapshot_date"], row["item_id"]): int(row["quantity"]) for row in rows}


def date_of(year: int, month: int):
    from datetime import date
    return date(year, month, 1)


PREFIX_OBS = "SYN-O-"
