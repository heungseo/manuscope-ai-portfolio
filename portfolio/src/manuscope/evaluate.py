"""학습 적합과 검증 임계값. 시험 구간은 적합·선정·점수를 거절한다.

검증 단계는 2026-09-30까지의 단계 뷰만 읽는다. 행 점수와 품목월 점수는 따로 센다.
행 경보를 월로 올린 결과는 월 모델 점수에 더하지 않는다. ML 점수는 ERP를 읽지 않고,
규칙의 월 판정만 두 ERP를 따로 계산한다.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from manuscope.detect import (
    IF_SAMPLE_CAP,
    IF_TREES,
    MAD_CONSTANT,
    MAD_FLOOR,
    MAD_MIN_N,
    MAD_Z,
    IsolationForestDetector,
    MadDetector,
)
from manuscope.features import (
    GROUP_MIN,
    MAD_EXCLUDED,
    MAD_MONTH_FEATURES,
    MAD_ROW_FEATURES,
    MAD_ROW_GROUP,
    MONTH_FEATURES,
    ROW_FEATURES,
    build_frames,
    held_row_keys,
    model_matrix,
)
from manuscope.lock import (
    assert_lock_matches,
    config_hash,
    environment,
    require_clean_source,
    write_lock,
)
from manuscope.metrics import confusion_matrix
from manuscope.month_slice import slice_month
from manuscope.phase import PhaseView, assert_within, phase_view
from manuscope.reconcile import reconcile
from manuscope.schema import validate
from manuscope.synth.benchmark_config import BENCH_SMALL, STEP3_SHA
from manuscope.synth.scenario import build_scenario

__all__ = ["assert_lock_matches", "write_lock"]

# 04C-2 선택값은 MAD 5(상한), IF 0.90(하한)이었다. 04C-3 재검증 전에 후보를 아래로 고정한다.
MAD_CANDIDATES = (2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0)
IF_QUANTILES = (0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99)
PREVIOUS_SELECTION = {
    "row": {"mad": 5.0, "if_quantile": 0.90},
    "month": {"mad": 5.0, "if_quantile": 0.90},
    "note": "04C-2에서 MAD는 후보 상한, IF는 후보 하한이 선택되었다. 04C-3에서 후보를 한 번 넓히고 다시 넓히지 않는다.",
}
MODEL_ORDER = ("M0", "M1", "M2", "M3", "M4", "M5")
SELECTION_RULE = (
    "모델별 임계값은 검증 전체 모수 F1 최대, 같으면 높은 임계값. "
    "최종 모델은 평가 단위와 ERP 조건별로 검증 전체 모수 F1 최대, 같으면 1000건당 경보가 낮은 쪽, "
    "그래도 같으면 M0, M1, M2, M3, M4, M5 순의 단순한 쪽. B0는 비교용이며 고르지 않는다. 시험 점수는 쓰지 않는다."
)
MONTH_POPULATION_RULE = (
    "기본 품목월 모수는 검증 구간 전체 활동 품목월에서 control 전용 달만 뺀 것이다. "
    "new_source(error) 달이 양성이고 carry 달과 normal 달은 음성이다. 상태가 겹치면 error가 우선한다. "
    "보조로 carry·control을 모두 뺀 04C-2 제한 모수와, control까지 넣은 전체 활동월 경보 부담을 따로 낸다."
)
RATIO_SUBTYPES = frozenset({"legal_unit", "digit", "digit_div_10", "range_shift", "range_decrease"})
TEST_BLOCK = "시험 구간은 적합, 임계값 선정, 점수 계산을 하지 않는다."
LOCK_PATH = Path(__file__).resolve().parents[2] / "experiments" / "validation_lock.json"


def run_small_validation(code_sha: str | None = None) -> dict:
    """소규모 4% 한 seed의 학습·검증. 추적 파일이 커밋과 같을 때만 실행한다."""
    identity = require_clean_source()
    if code_sha is not None and str(code_sha).strip() != identity["source_commit"]:
        raise RuntimeError("code_sha가 현재 커밋과 다르다.")
    started = time.perf_counter()
    scenario = build_scenario(BENCH_SMALL, 101, 4, 100, identity["source_commit"])
    report = run_validation(scenario, seed=101)
    report.update(identity)
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    return report


def run_validation(scenario, *, seed: int) -> dict:
    """검증 지표를 고른 임계값에서 계산한다. 시험 점수는 만들지 않는다."""
    started = time.perf_counter()
    view = scenario if isinstance(scenario, PhaseView) else phase_view(scenario, "validation")
    assert_within(view)
    rows, months = build_frames(view)
    for frame in (rows, months):
        if frame["split"].eq("test").any():
            raise RuntimeError(TEST_BLOCK)
    detectors = {
        "row": _fit_pair(rows, "row", seed),
        "month": _fit_pair(months, "month", seed),
    }
    row_primary = _slice(rows, "validation", month=False)
    month_frames = month_populations(months)
    month_primary = month_frames["primary"]
    row_scores = _score_pair(row_primary, detectors["row"], "row")
    month_scores = _score_pair(month_primary, detectors["month"], "month")
    rules = _rules(view)
    row_choice = {
        "mad": _choose(row_primary, row_scores["mad"], MAD_CANDIDATES, month=False, quantile=False),
        "if": _choose(row_primary, row_scores["if"], IF_QUANTILES, month=False, quantile=True),
    }
    month_choice = {
        "mad": _choose(month_primary, month_scores["mad"], MAD_CANDIDATES, month=True, quantile=False),
        "if": _choose(month_primary, month_scores["if"], IF_QUANTILES, month=True, quantile=True),
    }
    report = _report(
        view, rows, months, row_primary, month_frames, detectors,
        row_scores, month_scores, rules, row_choice, month_choice, seed,
    )
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report["test_scores"] = 0
    return _plain(report)


def score_split(frame, detector, columns, split: str) -> np.ndarray:
    """공개 진입점. 시험 구간이면 점수를 만들지 않는다."""
    guard_split(split)
    return _score_frame(frame[frame["split"] == split], detector, columns)


def guard_split(split: str) -> None:
    if split == "test":
        raise RuntimeError(TEST_BLOCK)


def combine(rule, mad, forest, mode: str) -> list[int]:
    """M0~M5. 미채점 ML 입력은 0으로 들어와 경보가 아니다."""
    if mode == "M0":
        return [int(value) for value in rule]
    if mode == "M1":
        return [int(value) for value in mad]
    if mode == "M2":
        return [int(value) for value in forest]
    if mode == "M3":
        return [max(int(left), int(right)) for left, right in zip(rule, mad)]
    if mode == "M4":
        return [max(int(left), int(right)) for left, right in zip(rule, forest)]
    if mode == "M5":
        return [max(int(left), min(int(middle), int(right))) for left, middle, right in zip(rule, mad, forest)]
    raise KeyError(mode)


def average_precision(y, scores, scored) -> dict:
    """채점된 유한 점수만의 조건부 AP. 동점은 sklearn처럼 한 묶음으로 센다."""
    pairs = [
        (int(label), float(score))
        for label, score, keep in zip(y, scores, scored)
        if keep and score is not None and np.isfinite(float(score))
    ]
    coverage = None if len(y) == 0 else len(pairs) / len(y)
    positives = sum(label for label, _ in pairs)
    if not pairs or positives == 0:
        return {"conditional_ap": None, "ap_coverage": coverage, "ap_rows": len(pairs)}
    labels = [label for label, _ in pairs]
    values = [score for _, score in pairs]
    return {
        "conditional_ap": float(average_precision_score(labels, values)),
        "ap_coverage": coverage,
        "ap_rows": len(pairs),
    }


def month_populations(months: pd.DataFrame) -> dict[str, pd.DataFrame]:
    validation = months[months["split"] == "validation"].reset_index(drop=True)
    return {
        "primary": validation[validation["state"] != "control"].reset_index(drop=True),
        "restricted": validation[~validation["state"].isin(["control", "carry"])].reset_index(drop=True),
        "all_active": validation,
    }


def select_model(block: dict, erp: str) -> dict:
    """사전 등록한 기준으로 한 ERP 조건의 모델을 고른다."""
    candidates = []
    for order, base in enumerate(MODEL_ORDER):
        name = base if base in ("M1", "M2") else f"{base}_{erp}"
        metrics = block[name]
        f1 = -1.0 if metrics["full_f1"] is None else float(metrics["full_f1"])
        burden = float(metrics["alerts_per_1000"] or 0.0)
        candidates.append((-f1, burden, order, name))
    candidates.sort()
    best = candidates[0]
    return {"model": best[3], "full_f1": -best[0], "alerts_per_1000": best[1]}


def quantity_change(original_value: str, new_value: str, subtype: str, erp_delta=None) -> dict:
    """평가 전용 실제 수량 비율. 명목 강도와 학습 특징에 넣지 않는다."""
    empty = {
        "category": "not_applicable",
        "ratio": None,
        "direction": None,
        "abs_relative": None,
        "clipped": False,
    }
    if subtype not in RATIO_SUBTYPES:
        return empty
    old = _parse_ea(original_value)
    if old is None or old == 0:
        return empty
    if subtype == "legal_unit":
        if erp_delta is None:
            return empty
        new = old + int(erp_delta)
    else:
        new = _parse_ea(new_value)
        if new is None:
            return empty
    direction = "increase" if new > old else "decrease" if new < old else "flat"
    return {
        "category": direction,
        "ratio": new / old,
        "direction": direction,
        "abs_relative": abs(new - old) / abs(old),
        "clipped": bool(subtype == "range_decrease" and new == 1 and old > 1),
    }


def current_commit_sha() -> str:
    root = Path(__file__).resolve().parents[3]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _require_current_commit(code_sha: str) -> str:
    cleaned = "" if code_sha is None else str(code_sha).strip()
    if not cleaned:
        raise RuntimeError("code_sha가 비어 있으면 검증 학습을 실행하지 않는다.")
    current = current_commit_sha()
    if cleaned != current:
        raise RuntimeError("code_sha가 현재 커밋과 다르다.")
    if not str(STEP3_SHA).strip():
        raise RuntimeError("STEP3 SHA가 비어 있으면 검증 학습을 실행하지 않는다.")
    return cleaned


def _fit_pair(frame: pd.DataFrame, unit: str, seed: int):
    if (frame["split"] == "test").any():
        raise RuntimeError(TEST_BLOCK)
    train = frame[frame["split"] == "train"]
    usable = train[train["scored"]].reset_index(drop=True)
    if unit == "row":
        mad = MadDetector(group_column=MAD_ROW_GROUP).fit(model_matrix(usable, MAD_ROW_FEATURES, MAD_ROW_GROUP))
        forest = IsolationForestDetector(seed).fit(model_matrix(usable, ROW_FEATURES))
    else:
        mad = MadDetector().fit(model_matrix(usable, MAD_MONTH_FEATURES))
        forest = IsolationForestDetector(seed).fit(model_matrix(usable, MONTH_FEATURES))
    return {"mad": mad, "if": forest, "train_rows": int(len(usable))}


def _score_pair(frame: pd.DataFrame, detectors: dict, unit: str) -> dict:
    if unit == "row":
        mad_columns, if_columns, group = MAD_ROW_FEATURES, ROW_FEATURES, MAD_ROW_GROUP
    else:
        mad_columns, if_columns, group = MAD_MONTH_FEATURES, MONTH_FEATURES, None
    mad_scores, drivers = _score_frame(frame, detectors["mad"], mad_columns, group=group, keep_drivers=True)
    return {
        "mad": mad_scores,
        "mad_drivers": drivers,
        "if": _score_frame(frame, detectors["if"], if_columns),
    }


def _score_frame(frame, detector, columns, group=None, keep_drivers=False):
    if len(frame) and (frame["split"] == "test").any():
        raise RuntimeError(TEST_BLOCK)
    scores = np.full(len(frame), np.nan)
    drivers = [""] * len(frame)
    mask = frame["scored"].to_numpy(dtype=bool)
    if mask.any():
        positions = np.flatnonzero(mask)
        matrix = model_matrix(frame.iloc[positions], columns, group)
        scores[positions] = np.asarray(detector.score(matrix), dtype=float)
        if keep_drivers:
            for position, driver in zip(positions, detector.last_drivers_):
                drivers[int(position)] = driver
    if keep_drivers:
        return scores, drivers
    return scores


def _choose(frame, scores: np.ndarray, candidates, month: bool, quantile: bool) -> dict:
    y = _labels(frame, month)
    scored = _model_mask(frame, scores)
    pool = scores[np.asarray(scored, dtype=bool)]
    if quantile and len(pool) == 0:
        raise RuntimeError("검증 점수가 없어 분위수를 고르지 못한다.")
    trials = []
    best = None
    for candidate in candidates:
        threshold = float(np.quantile(pool, candidate)) if quantile else float(candidate)
        pred = _threshold_pred(scores, scored, threshold)
        matrix = confusion_matrix(y, pred, scored)
        value = -1.0 if matrix["full_f1"] is None else float(matrix["full_f1"])
        trials.append({
            "candidate": float(candidate),
            "threshold": threshold,
            "full_f1": matrix["full_f1"],
            "full_tp": matrix["full_tp"],
            "full_fp": matrix["full_fp"],
            "full_fn": matrix["full_fn"],
            "alerts": int(sum(pred)),
        })
        if best is None or value > best[0] + 1e-12 or (abs(value - best[0]) <= 1e-12 and candidate > best[1]):
            best = (value, float(candidate), threshold, matrix["full_f1"])
    chosen = {"threshold": best[2], "full_f1": best[3], "trials": trials}
    if quantile:
        chosen["quantile"] = best[1]
    chosen["boundary"] = best[1] in (min(candidates), max(candidates))
    return chosen


def _report(
    view, rows, months, row_primary, month_frames, detectors,
    row_scores, month_scores, rules, row_choice, month_choice, seed: int,
) -> dict:
    month_primary = month_frames["primary"]
    row_pred = _prediction_map(row_primary, row_scores, rules, row_choice, seed, month=False)
    month_pred = _prediction_map(month_primary, month_scores, rules, month_choice, seed, month=True)
    models = {
        "row": {
            name: _metrics(row_primary, pred, month=False, ranking=_ranking(name, row_scores))
            for name, pred in row_pred.items()
        },
        "month": {
            name: _metrics(month_primary, pred, month=True, ranking=_ranking(name, month_scores))
            for name, pred in month_pred.items()
        },
        "month_from_rows": _lifted_month_metrics(row_primary, month_primary, row_pred),
    }
    secondary = _secondary_months(month_frames, month_scores, rules, month_choice, detectors, seed)
    settings = _settings(row_choice, month_choice, detectors)
    return {
        "lock_version": 2,
        "phase": view.phase,
        "phase_end": view.end.isoformat(),
        "config": view.config_name,
        "seed": int(view.seed),
        "rate": list(view.rate),
        "data_hash": view.data_hash,
        "step3_sha": STEP3_SHA,
        "environment": environment(),
        "row_features": list(ROW_FEATURES),
        "month_features": list(MONTH_FEATURES),
        "mad_row_features": list(MAD_ROW_FEATURES),
        "mad_month_features": list(MAD_MONTH_FEATURES),
        "mad_excluded": {key: list(value) for key, value in MAD_EXCLUDED.items()},
        "settings": settings,
        "config_hash": config_hash(settings),
        "previous_selection": PREVIOUS_SELECTION,
        "selection_rule": SELECTION_RULE,
        "month_population_rule": MONTH_POPULATION_RULE,
        "thresholds": {
            "row": _strip_trials(row_choice),
            "month": _strip_trials(month_choice),
        },
        "candidate_results": {
            "row": {"mad": row_choice["mad"]["trials"], "if": row_choice["if"]["trials"]},
            "month": {"mad": month_choice["mad"]["trials"], "if": month_choice["if"]["trials"]},
        },
        "models": models,
        "month_secondary": secondary,
        "validation_selected": {
            "row": select_model(models["row"], "clean"),
            "month_clean": select_model(models["month"], "clean"),
            "month_contaminated": select_model(models["month"], "contaminated"),
        },
        "mad_diagnostics": {
            "row": _mad_diagnostics(row_primary, row_scores, row_choice, detectors["row"]["mad"]),
            "month": _mad_diagnostics(month_primary, month_scores, month_choice, detectors["month"]["mad"]),
        },
        "subtype_recall": {
            "row": _subtype_recall(view, row_primary, row_pred, month=False),
            "month": _subtype_recall(view, month_primary, month_pred, month=True),
        },
        "intensity_recall": _intensity_recall(view, row_primary, row_pred["M1"]),
        "population": _population(rows, months, month_frames),
        "cold_start": {
            "validation_rows": int(((rows["split"] == "validation") & rows["cold_start"]).sum()),
            "validation_months": int(((months["split"] == "validation") & months["cold_start"]).sum()),
        },
        "ml_score_note": "ML 점수는 ERP를 읽지 않는다. 행 규칙은 보류이고, 월 규칙만 ERP별로 달라진다.",
        "test_scores": 0,
    }


def _secondary_months(month_frames, month_scores_primary, rules, month_choice, detectors, seed: int) -> dict:
    """04C-2 제한 모수와 control 포함 전체 활동월. 임계값은 기본 모수에서 고른 값을 그대로 쓴다."""
    out = {}
    for name in ("restricted", "all_active"):
        frame = month_frames[name]
        scores = _score_pair(frame, detectors["month"], "month")
        pred = _prediction_map(frame, scores, rules, month_choice, seed, month=True)
        out[name] = {
            "denominator": int(len(frame)),
            "positives": int(sum(_labels(frame, True))),
            "models": {
                model: _metrics(frame, values, month=True, ranking=_ranking(model, scores))
                for model, values in pred.items()
            },
        }
        if name == "all_active":
            states = frame["state"].tolist()
            out[name]["alerts_by_state"] = {
                model: {
                    state: int(sum(flag for flag, current in zip(values, states) if current == state))
                    for state in ("normal", "error", "carry", "control")
                }
                for model, values in pred.items()
            }
            out[name]["state_counts"] = {
                state: int(sum(1 for current in states if current == state))
                for state in ("normal", "error", "carry", "control")
            }
    return out


def _mad_diagnostics(frame, scores, choice, detector) -> dict:
    threshold = choice["mad"]["threshold"]
    mask = _model_mask(frame, scores["mad"])
    alerts = _threshold_pred(scores["mad"], mask, threshold)
    by_driver = {}
    for flag, driver in zip(alerts, scores["mad_drivers"]):
        if flag:
            by_driver[driver] = by_driver.get(driver, 0) + 1
    by_type = {}
    if "movement_type" in frame.columns:
        for flag, kind, label in zip(alerts, frame["movement_type"], _labels(frame, False)):
            if flag and label == 0:
                by_type[kind] = by_type.get(kind, 0) + 1
    return {
        "coverage": None if len(frame) == 0 else float(sum(mask)) / len(frame),
        "scored": int(sum(mask)),
        "population": int(len(frame)),
        "alerts_by_driver": by_driver,
        "normal_alerts_by_movement_type": by_type,
        "constant_features": list(detector.constant_),
        "fallback_groups": list(detector.fallback_groups_),
    }


def _prediction_map(frame, scores, rules, choice, seed: int, month: bool) -> dict[str, list[int]]:
    mad_mask = _model_mask(frame, scores["mad"])
    if_mask = _model_mask(frame, scores["if"])
    mad = _threshold_pred(scores["mad"], mad_mask, choice["mad"]["threshold"])
    forest = _threshold_pred(scores["if"], if_mask, choice["if"]["threshold"])
    clean = _rule_alerts(frame, rules, "clean", month)
    dirty = _rule_alerts(frame, rules, "contaminated", month)
    mapping = {
        "M0_clean": combine(clean, mad, forest, "M0"),
        "M0_contaminated": combine(dirty, mad, forest, "M0"),
        "M1": combine(clean, mad, forest, "M1"),
        "M2": combine(clean, mad, forest, "M2"),
        "M3_clean": combine(clean, mad, forest, "M3"),
        "M3_contaminated": combine(dirty, mad, forest, "M3"),
        "M4_clean": combine(clean, mad, forest, "M4"),
        "M4_contaminated": combine(dirty, mad, forest, "M4"),
        "M5_clean": combine(clean, mad, forest, "M5"),
        "M5_contaminated": combine(dirty, mad, forest, "M5"),
    }
    mapping["B0"] = _random_like(mapping["M1"], seed + (1 if month else 0))
    return mapping


def _metrics(frame, pred: list[int], month: bool, ranking=None) -> dict:
    y = _labels(frame, month)
    # 규칙과 결합 모델은 모든 대상을 채점한다. MAD·IF만 구조 보류와 점수 없음을 미채점으로 둔다.
    scored = _model_mask(frame, ranking) if ranking is not None else [True] * len(frame)
    matrix = confusion_matrix(y, pred, scored)
    population = len(y)
    alerts = sum(pred)
    normals = [index for index, label in enumerate(y) if label == 0]
    normal_fp = sum(pred[index] for index in normals)
    conditional_normals = [index for index in normals if scored[index]]
    conditional_fp = sum(pred[index] for index in conditional_normals)
    matrix.update({
        "alerts_per_1000": None if population == 0 else 1000.0 * alerts / population,
        "full_normal_fpr": None if not normals else normal_fp / len(normals),
        "conditional_normal_fpr": None if not conditional_normals else conditional_fp / len(conditional_normals),
    })
    if ranking is None:
        matrix.update({"conditional_ap": None, "ap_coverage": None, "ap_rows": 0})
    else:
        matrix.update(average_precision(y, ranking, scored))
    return matrix


def _lifted_month_metrics(row_primary, month_primary, row_pred: dict[str, list[int]]) -> dict:
    """행 경보를 품목월로 올린다. 월 모델의 혼동행렬에는 넣지 않는다."""
    lifted = {}
    month_primary = month_primary.reset_index(drop=True)
    for name in ("M1", "M2"):
        flagged = set()
        for record, flag in zip(row_primary.to_dict(orient="records"), row_pred[name]):
            if flag:
                flagged.add((record["item_id"], record["month"]))
        pred = [
            1 if (record["item_id"], record["month"]) in flagged else 0
            for record in month_primary.to_dict(orient="records")
        ]
        lifted[name] = _metrics(month_primary, pred, month=True)
    return lifted


def _subtype_recall(view, frame, pred_map: dict[str, list[int]], month: bool) -> dict:
    keys = _keys(frame, month)
    out = {}
    sources = view.source_truth[view.source_truth["split"] == "validation"]
    for name in ("M0_clean", "M0_contaminated", "M1", "M2"):
        alerts = dict(zip(keys, pred_map[name]))
        by_type = {}
        for source in sources.to_dict(orient="records"):
            if not source["counts_as_error"]:
                continue
            if not month and source["evaluation_group"] == "month_only":
                continue
            bucket = by_type.setdefault(source["subtype"], {"hits": 0, "total": 0})
            bucket["total"] += 1
            if month:
                hit = alerts.get((source["item_id"], source["source_month"]), 0) == 1
            else:
                ids = [value for value in str(source["observation_ids"]).split(",") if value]
                hit = any(alerts.get(value, 0) == 1 for value in ids)
            bucket["hits"] += int(hit)
        for bucket in by_type.values():
            bucket["recall"] = None if bucket["total"] == 0 else bucket["hits"] / bucket["total"]
        out[name] = by_type
    return out


def _intensity_recall(view, row_primary, pred: list[int]) -> dict:
    alerts = {record["observation_id"]: flag for record, flag in zip(row_primary.to_dict(orient="records"), pred)}
    buckets = {
        name: {"hits": 0, "total": 0}
        for name in ("below_0.25", "below_1", "at_least_1", "not_applicable")
    }
    clipped = 0
    sources = view.source_truth[view.source_truth["split"] == "validation"]
    for source in sources.to_dict(orient="records"):
        if source["evaluation_group"] != "ml_candidate":
            continue
        change = quantity_change(
            source["original_value"], source["new_value"], source["subtype"], source["erp_delta"],
        )
        if change["clipped"]:
            clipped += 1
        name = _bucket(change["abs_relative"]) if change["category"] != "not_applicable" else "not_applicable"
        bucket = buckets[name]
        bucket["total"] += 1
        ids = [value for value in str(source["observation_ids"]).split(",") if value]
        bucket["hits"] += int(any(alerts.get(value, 0) == 1 for value in ids))
    for bucket in buckets.values():
        bucket["recall"] = None if bucket["total"] == 0 else bucket["hits"] / bucket["total"]
    buckets["clipped_decreases"] = clipped
    return {"M1": buckets}


def _population(rows, months, month_frames) -> dict:
    validation_rows = rows[rows["split"] == "validation"]
    validation_months = month_frames["all_active"]
    return {
        "validation_rows": int(len(validation_rows)),
        "row_primary": int((validation_rows["evaluation_group"] != "control").sum()),
        "row_positives": int(validation_rows["counts_as_row_positive"].sum()),
        "row_structural_unscored": int((~validation_rows["scored"]).sum()),
        "control_rows": int((validation_rows["evaluation_group"] == "control").sum()),
        "validation_months": int(len(validation_months)),
        "month_primary": int(len(month_frames["primary"])),
        "month_primary_positives": int((month_frames["primary"]["state"] == "error").sum()),
        "month_restricted": int(len(month_frames["restricted"])),
        "carry_months": int((validation_months["state"] == "carry").sum()),
        "control_months": int((validation_months["state"] == "control").sum()),
        "month_held_unscored": int((~month_frames["primary"]["scored"]).sum()),
        "train_rows_total": int((rows["split"] == "train").sum()),
        "train_months_total": int((months["split"] == "train").sum()),
    }


def _rules(view: PhaseView) -> dict:
    assert_within(view)
    clean_month = {}
    dirty_month = {}
    for period in view.periods:
        month = f"{period.year}-{period.month:02d}"
        for erp, store in (("clean", clean_month), ("contaminated", dirty_month)):
            result = _engine(view, period, erp)
            for record in result.to_dict(orient="records"):
                store[(record["item_id"], month)] = not bool(record["final_normal"])
    held = held_row_keys(view)
    return {
        "clean_month": clean_month,
        "contaminated_month": dirty_month,
        "clean_rows": held,
        "contaminated_rows": held,
    }


def _engine(view: PhaseView, period, erp: str):
    stocks = view.stock_rows_clean if erp == "clean" else view.stock_rows_contaminated
    sliced = slice_month(
        items=view.items,
        site_machines=view.site_machines,
        approval_rows=view.approval_rows,
        movement_rows=view.movement_rows,
        stock_rows=stocks,
        profiles=view.profiles,
        period=period,
    )
    return reconcile(validate(sliced, period=period))


def _rule_alerts(frame, rules, erp: str, month: bool) -> list[int]:
    alerts = []
    for record in frame.to_dict(orient="records"):
        if month:
            store = rules["clean_month" if erp == "clean" else "contaminated_month"]
            alerts.append(int(bool(store.get((record["item_id"], record["month"]), True))))
        else:
            store = rules["clean_rows" if erp == "clean" else "contaminated_rows"]
            alerts.append(int((record["month"], record["row_id"]) in store))
    return alerts


def _slice(frame, split: str, month: bool) -> pd.DataFrame:
    guard_split(split)
    chosen = frame[frame["split"] == split]
    if month:
        return month_populations(frame)["primary"]
    return chosen[chosen["evaluation_group"] != "control"].reset_index(drop=True)


def _labels(frame, month: bool) -> list[int]:
    if month:
        return [int(state == "error") for state in frame["state"].tolist()]
    return [int(bool(value)) for value in frame["counts_as_row_positive"].tolist()]


def _model_mask(frame, scores) -> list[bool]:
    structural = [bool(value) for value in frame["scored"].tolist()]
    return [keep and np.isfinite(float(score)) for keep, score in zip(structural, scores)]


def _threshold_pred(scores, scored, threshold: float) -> list[int]:
    return [
        int(keep and np.isfinite(score) and score >= threshold)
        for score, keep in zip(scores, scored)
    ]


def _ranking(name: str, scores: dict):
    if name == "M1":
        return scores["mad"]
    if name == "M2":
        return scores["if"]
    return None


def _strip_trials(choice: dict) -> dict:
    return {
        unit: {key: value for key, value in entry.items() if key != "trials"}
        for unit, entry in choice.items()
    }


def _random_like(pred: list[int], seed: int) -> list[int]:
    count = sum(pred)
    chosen = [0] * len(pred)
    if count == 0 or len(pred) == 0:
        return chosen
    rng = np.random.default_rng(seed)
    for index in rng.choice(len(pred), size=min(count, len(pred)), replace=False):
        chosen[int(index)] = 1
    return chosen


def _keys(frame, month: bool):
    if month:
        return [(record["item_id"], record["month"]) for record in frame.to_dict(orient="records")]
    return [record["observation_id"] for record in frame.to_dict(orient="records")]


def _bucket(abs_relative) -> str:
    if abs_relative < 0.25:
        return "below_0.25"
    if abs_relative < 1:
        return "below_1"
    return "at_least_1"


def _parse_ea(value: str):
    text = "" if value is None else str(value)
    if not text.startswith("EA:"):
        return None
    try:
        return int(text.split(":", 1)[1])
    except ValueError:
        return None


def _settings(row_choice, month_choice, detectors) -> dict:
    return {
        "mad_z": MAD_Z,
        "mad_floor": MAD_FLOOR,
        "mad_constant": MAD_CONSTANT,
        "mad_group_min": MAD_MIN_N,
        "mad_row_group": MAD_ROW_GROUP,
        "mad_candidates": list(MAD_CANDIDATES),
        "mad_tie": "higher_threshold",
        "if_trees": IF_TREES,
        "if_max_samples": f"min({IF_SAMPLE_CAP}, n_train)",
        "if_contamination": "auto",
        "if_quantiles": list(IF_QUANTILES),
        "if_tie": "higher_quantile",
        "if_score": "negative_decision_function",
        "row_train_scored": detectors["row"]["train_rows"],
        "month_train_scored": detectors["month"]["train_rows"],
        "group_min": GROUP_MIN,
        "history_months": 3,
        "row_mad_threshold": row_choice["mad"]["threshold"],
        "month_mad_threshold": month_choice["mad"]["threshold"],
        "row_if_quantile": row_choice["if"]["quantile"],
        "month_if_quantile": month_choice["if"]["quantile"],
    }


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def main(argv=None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="소규모 학습·검증. 시험 구간은 실행하지 않는다.")
    parser.add_argument("--write-lock", action="store_true")
    args = parser.parse_args(argv)
    report = run_small_validation()
    if args.write_lock:
        write_lock(report, LOCK_PATH)
    print(json.dumps({
        "source_commit": report["source_commit"],
        "data_hash": report["data_hash"],
        "elapsed_seconds": report["elapsed_seconds"],
        "thresholds": report["thresholds"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
