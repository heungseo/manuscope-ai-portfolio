"""행과 품목월의 학습 특징. 키와 정답과 단위별 행 개수는 모델 입력이 아니다.

학습·검증 단계 뷰만 받는다. 구조 보류 행의 EA는 월 합계와 과거 생산 이력에 넣지 않는다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from manuscope.month_slice import assert_feature_safe, slice_month
from manuscope.phase import PhaseView, assert_within, phase_view
from manuscope.schema import validate
from manuscope.synth.config import calendar_months, split_of

GROUP_MIN = 15
ROW_FEATURES = (
    "log_ea",
    "quantity_relative",
    "machine_relative",
    "pack_ratio",
    "scale_relative",
    "duplicate_similarity",
)
MONTH_FEATURES = (
    "production_ea_log",
    "production_days",
    "outsourced_ea_log",
    "return_ea_log",
    "sale_ea_log",
    "sale_is_zero",
    "zero_inflow",
    "sales_to_inflow",
    "prior_production_relative",
)
# MAD는 연속형 상대편차와 연속 수량만 본다. 이산값(0/0.5/1, 이진, 생산일수, 반품 1~3 EA)은 IF에만 남긴다.
MAD_ROW_FEATURES = ("quantity_relative", "machine_relative", "scale_relative")
MAD_ROW_GROUP = "movement_type"
MAD_MONTH_FEATURES = ("production_ea_log", "sale_ea_log", "sales_to_inflow", "prior_production_relative")
MAD_EXCLUDED = {
    "row": ("log_ea", "pack_ratio", "duplicate_similarity"),
    "month": ("production_days", "outsourced_ea_log", "return_ea_log", "sale_is_zero", "zero_inflow"),
}
UNIT_COUNT_MARKERS = (
    "box_row",
    "ea_row",
    "box_count",
    "ea_count",
    "unit_count",
    "box_share",
    "row_count",
)


def build_frames(source):
    """관측 행과 활동 품목월을 맞춘다. 기준값은 학습 구간에서만 만든다."""
    view = source if isinstance(source, PhaseView) else phase_view(source, "validation")
    assert_within(view)
    held = held_row_keys(view)
    rows = _row_records(view, held)
    _fit_references(rows)
    months = _month_records(view, rows)
    row_frame = pd.DataFrame(rows)
    month_frame = pd.DataFrame(months)
    _reject_unit_counts(row_frame.columns)
    _reject_unit_counts(month_frame.columns)
    assert_feature_safe(row_frame.loc[:, list(ROW_FEATURES)])
    assert_feature_safe(month_frame.loc[:, list(MONTH_FEATURES)])
    return row_frame, month_frame


def model_matrix(frame: pd.DataFrame, columns: tuple[str, ...], group: str | None = None) -> pd.DataFrame:
    """조인 키와 표시 열을 빼고 수치 특징만 남긴다. group은 MAD 기준을 나누는 키로만 붙인다."""
    names = list(columns) + ([group] if group else [])
    matrix = frame.loc[:, names].copy()
    _reject_unit_counts(matrix.columns)
    assert_feature_safe(matrix)
    return matrix


def month_activity(records: list[dict], *, prior_production: list[float]) -> dict:
    """품목월의 생산 활동. BOX와 EA의 행 개수는 세지 않고, 보류 행의 EA는 더하지 않는다."""
    production = []
    production_days = set()
    outsourced = 0.0
    returns = 0.0
    sales = []
    for record in records:
        if not record.get("scored", True) or record["ea"] is None:
            continue
        kind = record["movement_type"]
        ea = float(record["ea"])
        if kind == "production":
            production.append(ea)
            production_days.add(record["day"])
        elif kind == "outsourced":
            outsourced += ea
        elif kind == "return":
            returns += ea
        elif kind == "sale":
            sales.append(ea)
    production_ea = float(sum(production))
    sale_ea = None if not sales else float(sum(sales))
    inflow = production_ea + outsourced
    prior = [float(value) for value in prior_production]
    prior_median = float(np.median(prior)) if prior else None
    return {
        "production_ea_log": _log1p(production_ea),
        "production_days": float(len(production_days)),
        "outsourced_ea_log": _log1p(outsourced),
        "return_ea_log": _log1p(returns),
        "sale_ea_log": None if sale_ea is None else _log1p(sale_ea),
        "sale_is_zero": None if sale_ea is None else float(sale_ea == 0.0),
        "zero_inflow": float(inflow == 0.0),
        "sales_to_inflow": None if sale_ea is None or inflow == 0.0 else sale_ea / inflow,
        "prior_production_relative": None if not prior or not prior_median else production_ea / prior_median - 1.0,
        "cold_start": len(prior) < 3,
        "production_ea": production_ea,
    }


def held_row_keys(view: PhaseView) -> set[tuple[str, str]]:
    """구조적으로 보류된 행만 모은다. ERP 잔고는 보지 않는다."""
    assert_within(view)
    held = set()
    for period in view.periods:
        sliced = slice_month(
            items=view.items,
            site_machines=view.site_machines,
            approval_rows=view.approval_rows,
            movement_rows=view.movement_rows,
            stock_rows=view.stock_rows_clean,
            profiles=view.profiles,
            period=period,
        )
        checked = validate(sliced, period=period)
        month = f"{period.year}-{period.month:02d}"
        if checked.held_movements.empty:
            continue
        for row_id in checked.held_movements["row_id"].tolist():
            held.add((month, row_id))
    return held


def _row_records(view: PhaseView, held: set[tuple[str, str]]) -> list[dict]:
    truth = view.observation_truth.set_index("observation_id", drop=False)
    if len(truth) != len(view.observations) or truth.index.has_duplicates:
        raise RuntimeError("관측 ID와 정답이 1:1이 아니다.")
    records = []
    for observed in view.observations.to_dict(orient="records"):
        observation_id = observed["observation_id"]
        if observation_id not in truth.index:
            raise RuntimeError("관측 ID에 정답이 없다.")
        label = truth.loc[observation_id]
        movement = view.movement_rows[int(observed["position"])]
        profile = view.profiles[movement["item_id"]]
        month = f"{movement['day'].year}-{movement['day'].month:02d}"
        if str(label["month"]) != month or str(label["row_id"]) != movement["row_id"]:
            raise RuntimeError("관측 정답이 다른 행을 가리킨다.")
        ea = _ea(movement, profile.per_box)
        key = (month, movement["row_id"])
        structural = ea is None or key in held
        records.append({
            "observation_id": observation_id,
            "row_id": movement["row_id"],
            "item_id": movement["item_id"],
            "month": month,
            "split": split_of(movement["day"]),
            "day": movement["day"],
            "movement_type": movement["movement_type"],
            "unit": movement["unit"],
            "quantity": int(movement["quantity"]) if movement["quantity"] is not None else None,
            "machine_id": movement["machine_id"],
            "process": profile.process,
            "per_box": profile.per_box,
            "ea": ea,
            "scored": not structural,
            "unscored_reason": "" if not structural else ("no_valid_ea" if ea is None else "structural_hold"),
            "cold_start": False,
            "reference_group": "",
            "evaluation_group": "" if label["evaluation_group"] is None else str(label["evaluation_group"]),
            "counts_as_row_positive": bool(label["counts_as_row_positive"]),
            "subtype": "" if label["subtype"] is None else str(label["subtype"]),
        })
    _duplicate_similarity(records)
    return records


def _fit_references(records: list[dict]) -> None:
    grouped = {}
    process_grouped = {}
    machine_grouped = {}
    production_scale = {}
    for record in records:
        if record["split"] != "train" or not record["scored"]:
            continue
        grouped.setdefault((record["item_id"], record["movement_type"]), []).append(record["ea"])
        process_grouped.setdefault((record["process"], record["movement_type"]), []).append(record["ea"])
        if record["machine_id"] is not None and record["movement_type"] == "production":
            machine_grouped.setdefault((record["machine_id"], record["movement_type"]), []).append(record["ea"])
        if record["movement_type"] == "production":
            production_scale.setdefault(record["item_id"], []).append(record["ea"])
    item_median = {key: float(np.median(values)) for key, values in grouped.items()}
    process_median = {key: float(np.median(values)) for key, values in process_grouped.items()}
    machine_median = {key: float(np.median(values)) for key, values in machine_grouped.items()}
    scale_median = {key: float(np.median(values)) for key, values in production_scale.items()}
    for record in records:
        item_key = (record["item_id"], record["movement_type"])
        process_key = (record["process"], record["movement_type"])
        item_n = len(grouped.get(item_key, []))
        process_n = len(process_grouped.get(process_key, []))
        if item_n >= GROUP_MIN:
            record["quantity_relative"] = _relative(record["ea"], item_median.get(item_key))
            record["reference_group"] = "item_type"
            record["cold_start"] = False
        elif process_n >= GROUP_MIN:
            record["quantity_relative"] = _relative(record["ea"], process_median.get(process_key))
            record["reference_group"] = "process_type"
            record["cold_start"] = False
        else:
            record["quantity_relative"] = None
            record["reference_group"] = "none"
            record["cold_start"] = True
        machine_key = (record["machine_id"], "production")
        machine_n = len(machine_grouped.get(machine_key, []))
        if record["movement_type"] == "production" and machine_n >= GROUP_MIN:
            record["machine_relative"] = _relative(record["ea"], machine_median.get(machine_key))
        else:
            record["machine_relative"] = None
        record["log_ea"] = None if record["ea"] is None else _log1p(record["ea"])
        record["pack_ratio"] = None if record["ea"] is None or not record["per_box"] else record["ea"] / float(record["per_box"])
        record["scale_relative"] = None
        if record["movement_type"] == "production":
            record["scale_relative"] = _relative(record["ea"], scale_median.get(record["item_id"]))


def _month_records(view: PhaseView, rows: list[dict]) -> list[dict]:
    by_month = {}
    for record in rows:
        by_month.setdefault((record["item_id"], record["month"]), []).append(record)
    truth = view.item_month_truth
    if len(truth) != len({(row.item_id, row.month) for row in truth.itertuples(index=False)}):
        raise RuntimeError("품목월 정답 키가 중복이다.")
    production_history = {}
    records = []
    ordered = truth.sort_values(["item_id", "month"])
    for label in ordered.to_dict(orient="records"):
        key = (label["item_id"], label["month"])
        members = by_month.get(key, [])
        held_rows = sum(1 for row in members if not row["scored"])
        activity = month_activity(
            [
                {
                    "movement_type": row["movement_type"],
                    "ea": row["ea"],
                    "day": row["day"],
                    "scored": row["scored"],
                }
                for row in members
            ],
            prior_production=production_history.get(label["item_id"], [])[-3:],
        )
        complete = held_rows == 0
        if complete:
            production_history.setdefault(label["item_id"], []).append(activity["production_ea"])
        records.append({
            "item_id": label["item_id"],
            "month": label["month"],
            "split": label["split"],
            "state": label["state"],
            "new_source": bool(label["new_source"]),
            "carry_only": bool(label["carry_only"]),
            "scored": complete,
            "unscored_reason": "" if complete else "held_rows",
            "cold_start": activity["cold_start"],
            **{name: activity[name] for name in MONTH_FEATURES},
        })
    expected = {
        (profile.item_id, f"{period.year}-{period.month:02d}")
        for profile in view.profiles.values()
        for period in calendar_months()[profile.start_index:]
        if period in view.periods
    }
    found = {(record["item_id"], record["month"]) for record in records}
    if found != expected:
        raise RuntimeError("활동 품목월 특징이 정답 모수와 다르다.")
    return records


def _duplicate_similarity(records: list[dict]) -> None:
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault((record["item_id"], record["month"]), []).append(index)
    for indexes in groups.values():
        for index in indexes:
            best = 0.0
            current = records[index]
            for other in indexes:
                if other == index:
                    continue
                best = max(best, _pair_similarity(current, records[other]))
            current["duplicate_similarity"] = best


def _pair_similarity(left: dict, right: dict) -> float:
    if left["movement_type"] != right["movement_type"] or left["unit"] != right["unit"]:
        return 0.0
    if left["quantity"] == right["quantity"]:
        return 1.0
    return 0.5


def _ea(row: dict, per_box):
    quantity = row["quantity"]
    if quantity is None:
        return None
    quantity = int(quantity)
    if quantity < 0:
        return None
    if row["unit"] == "EA":
        return quantity
    if row["unit"] == "BOX" and per_box is not None:
        return quantity * int(per_box)
    return None


def _relative(value, median):
    if value is None or median is None or median == 0:
        return None
    return float(value) / float(median) - 1.0


def _log1p(value: float) -> float:
    if value < 0:
        raise ValueError("log1p는 음수에 쓰지 않는다.")
    return float(np.log1p(value))


def _reject_unit_counts(columns) -> None:
    blocked = []
    for name in columns:
        lowered = str(name).lower()
        if any(marker in lowered for marker in UNIT_COUNT_MARKERS):
            blocked.append(str(name))
    if blocked:
        raise ValueError("단위별 행 개수 특징은 쓰지 않는다: " + ",".join(sorted(blocked)))
