"""데모 전용 ML 추가 검토 후보. 원장과 규칙 판정을 바꾸지 않는다.

동결된 MadDetector·IsolationForestDetector 클래스를 데모 이력에만 적합한다. 04D seed 잠금이나
봉인된 시험 결과의 모델·임계값을 읽거나 쓰지 않는다. 표시 임계값은 데모 화면용 고정값이며
연구에서 검증한 값도, 실제 공장 운영 임계값도 아니다.
"""

from __future__ import annotations

import statistics

import numpy as np
import pandas as pd

from manuscope_agent import tools
from manuscope_agent.tables import is_missing

DEMO_MAD_THRESHOLD = 3.5
DEMO_IF_SEED = 20261205
GROUP_MIN = 15
SCORED_TYPES = ("production", "outsourced", "sale")
POLICY = {
    "scope": "demo_only",
    "mad_feature": "log_ea",
    "mad_group": "item_id|movement_type",
    "mad_display_threshold": DEMO_MAD_THRESHOLD,
    "if_features": ["log_ea", "quantity_relative"],
    "if_role": "보조 순위 표시, 후보 결정에 쓰지 않음",
    "group_min": GROUP_MIN,
    "note": (
        "데모 이력으로만 적합한 표시용 기준이다. 04D 검증 잠금·봉인 시험 결과의 임계값이 아니며 "
        "실제 공장 운영 임계값이라고 주장하지 않는다."
    ),
}


def review(history: pd.DataFrame | None, accepted: pd.DataFrame, *, threshold: float = DEMO_MAD_THRESHOLD) -> dict:
    """검증을 통과한 행 중 데모 이력과 크게 다른 행을 검토 후보로만 표시한다."""
    result = {"policy": {**POLICY, "mad_display_threshold": threshold}, "enabled": False, "scored": 0,
              "unscored": [], "candidates": [], "ledger_changed": False}
    if history is None or history.empty:
        result["disabled_reason"] = "데모 이력이 없어 ML 검토를 하지 않았다."
        return result
    train = _history_frame(history)
    groups = {key: part for key, part in train.groupby("group", sort=True) if len(part) >= GROUP_MIN}
    if not groups:
        result["disabled_reason"] = f"표본 {GROUP_MIN}개 이상인 이력 그룹이 없다."
        return result
    train = train[train["group"].isin(groups)].reset_index(drop=True)
    medians = {key: float(np.median(part["ea"])) for key, part in groups.items()}
    expected = {key: int(statistics.median_low(part["ea"].astype(int).tolist())) for key, part in groups.items()}
    train["quantity_relative"] = [row.ea / medians[row.group] - 1.0 for row in train.itertuples()]
    mad = tools.mad_detector("group").fit(train.loc[:, ["log_ea", "group"]])
    forest = tools.isolation_forest(DEMO_IF_SEED).fit(train.loc[:, ["log_ea", "quantity_relative"]])

    target = _target_frame(accepted)
    keep = target["group"].isin(groups)
    for row in target[~keep].itertuples():
        result["unscored"].append({"row_id": row.row_id, "reason": "이력 그룹 표본 부족(cold start)"})
    target = target[keep].reset_index(drop=True)
    result["enabled"] = True
    result["history_rows"] = int(len(train))
    if target.empty:
        return result
    target["quantity_relative"] = [row.ea / medians[row.group] - 1.0 for row in target.itertuples()]
    mad_scores = mad.score(target.loc[:, ["log_ea", "group"]])
    drivers = list(getattr(mad, "last_drivers_", [""] * len(target)))
    if_scores = forest.score(target.loc[:, ["log_ea", "quantity_relative"]])
    result["scored"] = int(len(target))
    for index, row in enumerate(target.itertuples()):
        score = float(mad_scores[index])
        if not np.isfinite(score) or score < threshold:
            continue
        reference = expected[row.group]
        result["candidates"].append({
            "row_id": row.row_id,
            "item_id": row.item_id,
            "movement_type": row.movement_type,
            "quantity_ea": int(row.ea),
            "history_median_ea": reference,
            "difference_ea": int(row.ea) - reference,
            "history_n": int(len(groups[row.group])),
            "mad_score": round(score, 3),
            "mad_driver": drivers[index] if index < len(drivers) else "",
            "if_score": round(float(if_scores[index]), 4),
            "threshold": threshold,
            "status": "ML 추가 검토 후보 (규칙 판정·원장 변경 없음)",
        })
    result["candidates"].sort(key=lambda entry: (-entry["mad_score"], entry["row_id"]))
    return result


def _history_frame(history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for raw in history.to_dict(orient="records"):
        ea = raw.get("ea")
        kind = raw.get("movement_type")
        if is_missing(ea) or is_missing(raw.get("item_id")) or kind not in SCORED_TYPES or int(ea) <= 0:
            continue
        rows.append({"group": f"{raw['item_id']}|{kind}", "ea": float(int(ea)), "log_ea": float(np.log1p(int(ea)))})
    return pd.DataFrame(rows, columns=["group", "ea", "log_ea"])


def _target_frame(accepted: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not accepted.empty and "quantity_ea" in accepted.columns:
        for raw in accepted.to_dict(orient="records"):
            ea = raw.get("quantity_ea")
            kind = raw.get("movement_type")
            if is_missing(ea) or kind not in SCORED_TYPES or int(ea) <= 0:
                continue
            rows.append({
                "row_id": str(raw["row_id"]),
                "item_id": str(raw["item_id"]),
                "movement_type": kind,
                "group": f"{raw['item_id']}|{kind}",
                "ea": float(int(ea)),
                "log_ea": float(np.log1p(int(ea))),
            })
    return pd.DataFrame(rows, columns=["row_id", "item_id", "movement_type", "group", "ea", "log_ea"])
