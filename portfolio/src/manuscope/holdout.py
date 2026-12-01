"""최종 시험 실행기. 승인 표식과 검증 잠금 20개·종합 잠금이 모두 맞을 때만 시험 월을 1회 채점한다.

모델은 학습 구간에만 다시 적합하고, 임계값과 대표 모델은 검증 잠금의 값을 그대로 쓴다.
시험 월의 정답은 가린 채 특징과 예측을 만들고, 예측 hash를 고정한 뒤에만 평가용으로 붙인다.
기존 검증 모듈과 잠금 파일은 바꾸지 않는다. 같은 경로를 검증 월에 돌리면(모의 단계)
04D 검증 지표가 그대로 나와야 한다.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from manuscope import aggregate as agg
from manuscope import evaluate as ev
from manuscope import features as ft
from manuscope.evaluate import MODEL_ORDER, quantity_change
from manuscope.features import MAD_MONTH_FEATURES, MAD_ROW_FEATURES, MAD_ROW_GROUP, MONTH_FEATURES, ROW_FEATURES
from manuscope.full_validation import (
    FULL_PLAN,
    IDENTITY_KEYS,
    OUTPUT_DIR as VALIDATION_DIR,
    RUNNER_SOURCES,
    Plan,
    run_key,
)
from manuscope.lock import (
    ALLOWED_UNTRACKED,
    LOCKED_SOURCES,
    ROOT,
    SOURCE_TREE,
    config_hash,
    content_hash,
    environment,
    git,
    head_commit,
    read_lock,
    seal,
    working_status,
)
from manuscope.month_slice import assert_feature_safe, slice_month
from manuscope.phase import PhaseView, as_day
from manuscope.schema import validate
from manuscope.synth.config import calendar_months
from manuscope.synth.scenario import build_scenario

HOLDOUT_SOURCES = ("portfolio/src/manuscope/holdout.py",)
HOLDOUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "holdout"
APPROVAL_PATH = HOLDOUT_DIR / "APPROVAL.json"
PROTOCOL_VERSION = 1
TARGETS = {
    "validation": {"end": date(2026, 9, 30), "months": ("2026-08", "2026-09"), "earlier": ("train",)},
    "test": {"end": date(2026, 11, 30), "months": ("2026-10", "2026-11"), "earlier": ("train", "validation")},
}
ROW_MASK = {
    "evaluation_group": None,
    "label": None,
    "judgment_target": None,
    "counts_as_row_positive": False,
    "duplicate_group": None,
    "duplicate_role": None,
    "subtype": None,
    "source_month": None,
}
MONTH_MASK = {
    "source_error_count": 0,
    "control_count": 0,
    "injection_count": 0,
    "new_source": False,
    "carry_only": False,
    "balance_delta": 0,
    "state": "blind",
}
CONDITION_KEYS = {"row": "row", "month_clean": "month_clean", "month_contaminated": "month_contaminated"}
SELECTED_KEYS = {"row": "row", "month_clean": "month_clean", "month_contaminated": "month_contaminated"}
STATES = ("normal", "error", "carry", "control")
PROTOCOL = {
    "target_months": list(TARGETS["test"]["months"]),
    "data_end": TARGETS["test"]["end"].isoformat(),
    "fit": "train split only, 04C-3 detectors and features unchanged, same seed",
    "thresholds": "numeric thresholds of each seed-rate validation lock; no reselection, no averaging",
    "models": list(MODEL_ORDER) + ["B0"],
    "representative": "fixed per rate x unit x ERP from the sealed 04D validation manifest",
    "seed_policy": "each seed-rate validation_selected model, reported separately",
    "labels": "test-month labels are masked while features and predictions are built; joined after the prediction hash is fixed",
    "row_population": "test rows except control rows; structural holds stay in the denominator as unscored",
    "month_population": "test active item-months except control-only months; error positive, normal and carry negative",
    "secondary": "restricted (no carry, no control) and all_active (control included) burden tables",
    "metrics": list(agg.METRICS),
    "comparisons": [list(pair) for pair in agg.COMPARISONS] + [["representative", "M0"], ["seed_policy", "representative"]],
    "bootstrap_resamples": agg.BOOTSTRAP_RESAMPLES,
    "bootstrap_seed": agg.BOOTSTRAP_SEED,
    "ci_level": agg.CI_LEVEL,
    "no_retuning": "test results are reported as is; no model, threshold or feature is changed after scoring",
}
ONE_SHOT_DONE = "시험은 이미 1회 실행되어 봉인되었다. 다시 실행하지 않는다."


# ---------------------------------------------------------------- 검증 잠금 확인

def verify_validation(plan: Plan = FULL_PLAN, validation_dir: Path = VALIDATION_DIR, *,
                      check_source: bool = True, expected_environment: dict | None = None) -> dict:
    """04D 종합 잠금과 seed 잠금 20개의 봉인·정체성·임계값·대표 모델을 확인한다."""
    validation_dir = Path(validation_dir)
    manifest = read_lock(validation_dir / "manifest.json")
    if manifest.get("content_hash") != content_hash(manifest):
        raise RuntimeError("검증 종합 잠금의 봉인이 맞지 않는다.")
    if manifest.get("test_scores") != 0 or manifest.get("phase") != "validation":
        raise RuntimeError("검증 종합 잠금에 시험 점수가 있거나 검증 단계가 아니다.")
    if manifest.get("plan_hash") != plan.plan_hash():
        raise RuntimeError("검증 종합 잠금의 계획 hash가 시험 계획과 다르다.")
    expected_runs = [run_key(seed, rate) for seed, rate in plan.runs()]
    if [run["run_key"] for run in manifest["runs"]] != expected_runs:
        raise RuntimeError("검증 종합 잠금의 실행 목록이 계획과 다르다.")
    if manifest.get("completed") != len(expected_runs) or manifest.get("total") != len(expected_runs):
        raise RuntimeError("검증 종합 잠금이 완료 상태가 아니다.")
    env = environment() if expected_environment is None else expected_environment
    if manifest.get("environment") != env:
        raise RuntimeError("실행 환경이 검증 잠금과 다르다.")
    locks = {}
    for (seed, rate), entry in zip(plan.runs(), manifest["runs"]):
        stored = read_lock(validation_dir / "runs" / f"{entry['run_key']}.json")
        if stored.get("content_hash") != entry["content_hash"]:
            raise RuntimeError(f"seed 잠금이 종합 잠금에 기록된 봉인과 다르다: {entry['run_key']}")
        for key in IDENTITY_KEYS:
            if stored.get(key) != manifest.get(key):
                raise RuntimeError(f"seed 잠금의 {key}가 종합 잠금과 다르다: {entry['run_key']}")
        if stored.get("seed") != int(seed) or stored.get("rate") != [int(rate[0]), int(rate[1])]:
            raise RuntimeError(f"seed 잠금의 seed 또는 주입률이 다르다: {entry['run_key']}")
        if stored.get("test_scores") != 0 or stored.get("phase") != "validation":
            raise RuntimeError(f"seed 잠금에 시험 점수가 있다: {entry['run_key']}")
        if stored.get("data_hash") != entry["data_hash"]:
            raise RuntimeError(f"seed 잠금의 data_hash가 종합 잠금과 다르다: {entry['run_key']}")
        if stored.get("config_hash") != config_hash(stored["settings"]) or stored["config_hash"] != entry["config_hash"]:
            raise RuntimeError(f"seed 잠금의 설정 hash가 맞지 않는다: {entry['run_key']}")
        thresholds = {
            unit: {kind: stored["thresholds"][unit][kind]["threshold"] for kind in ("mad", "if")}
            for unit in ("row", "month")
        }
        if thresholds != entry["thresholds"]:
            raise RuntimeError(f"seed 잠금의 임계값이 종합 잠금과 다르다: {entry['run_key']}")
        selected = {key: value["model"] for key, value in stored["validation_selected"].items()}
        if selected != entry["validation_selected"]:
            raise RuntimeError(f"seed 잠금의 선택 모델이 종합 잠금과 다르다: {entry['run_key']}")
        locks[entry["run_key"]] = stored
    recomputed = agg.aggregate(list(locks.values()))
    representative = {label: block["representative"] for label, block in recomputed["by_rate"].items()}
    if representative != manifest["representative"]:
        raise RuntimeError("seed 잠금으로 다시 계산한 대표 모델이 종합 잠금과 다르다.")
    added = verify_validation_source(manifest) if check_source else []
    return {
        "manifest": manifest,
        "locks": locks,
        "representative": {
            label: {condition: entry["model"] for condition, entry in block.items()}
            for label, block in manifest["representative"].items()
        },
        "added_sources": added,
    }


def verify_validation_source(manifest: dict) -> list[str]:
    """04D 소스 커밋의 portfolio/src 파일이 그대로이고 잠금에 적힌 23개 파일 hash가 지금과 같은지 본다."""
    commit = manifest.get("source_commit", "")
    try:
        git("merge-base", "--is-ancestor", commit, "HEAD")
    except Exception as error:
        raise RuntimeError("검증 소스 커밋이 현재 이력에 없다.") from error
    if git("rev-parse", f"{commit}:{SOURCE_TREE}") != manifest.get("source_tree"):
        raise RuntimeError("검증 잠금의 소스 트리가 그 커밋과 다르다.")
    old = _tree(commit)
    new = _tree("HEAD")
    changed = sorted(path for path, blob in old.items() if new.get(path) != blob)
    if changed:
        raise RuntimeError("검증 이후 기존 소스 파일이 바뀌었다: " + ", ".join(changed))
    stored = manifest.get("source_files", {})
    if set(stored) != set(LOCKED_SOURCES) | set(RUNNER_SOURCES):
        raise RuntimeError("검증 잠금의 파일 목록이 예상과 다르다.")
    for path, blob in stored.items():
        if git("hash-object", str(ROOT / path)) != blob:
            raise RuntimeError(f"검증 잠금 파일이 바뀌었다: {path}")
    return sorted(path for path in new if path not in old)


def _tree(revision: str) -> dict[str, str]:
    out = {}
    for line in git("ls-tree", "-r", f"{revision}:{SOURCE_TREE}").splitlines():
        meta, path = line.split("\t", 1)
        out[path] = meta.split()[2]
    return out


# ---------------------------------------------------------------- 시험 월 뷰와 특징

def target_view(scenario, target: str, *, end: date | None = None):
    """target 월의 정답을 가린 뷰와 따로 보관한 정답을 돌려준다. end 이후 자료는 넣지 않는다."""
    spec = TARGETS[target]
    end = spec["end"] if end is None else end
    last_month = f"{end.year}-{end.month:02d}"
    masked = set(spec["months"])
    kept_positions = {}
    movement_rows = []
    for position, row in enumerate(scenario.movement_rows):
        if as_day(row["day"]) <= end:
            kept_positions[position] = len(movement_rows)
            movement_rows.append(row)
    observed = [
        {**record, "position": kept_positions[int(record["position"])]}
        for record in scenario.observations.to_dict(orient="records")
        if int(record["position"]) in kept_positions
    ]
    observations = pd.DataFrame(observed, columns=list(scenario.observations.columns))
    kept_ids = set(observations["observation_id"])
    truth = scenario.observation_truth[scenario.observation_truth["observation_id"].isin(kept_ids)]
    row_labels = truth[truth["month"].isin(masked)].reset_index(drop=True)
    blind_truth = truth.copy()
    target_rows = blind_truth["month"].isin(masked)
    for column, value in ROW_MASK.items():
        blind_truth[column] = blind_truth[column].astype(object)
        blind_truth.loc[target_rows, column] = value
    months = scenario.item_month_truth[scenario.item_month_truth["month"] <= last_month]
    month_labels = months[months["month"].isin(masked)].reset_index(drop=True)
    blind_months = months.copy()
    target_months = blind_months["month"].isin(masked)
    for column, value in MONTH_MASK.items():
        blind_months[column] = blind_months[column].astype(object)
        blind_months.loc[target_months, column] = value
    sources = scenario.source_truth
    view = PhaseView(
        phase=f"blind_{target}",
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
        observation_truth=blind_truth.reset_index(drop=True),
        source_truth=sources[sources["split"].isin(spec["earlier"])].reset_index(drop=True),
        item_month_truth=blind_months.reset_index(drop=True),
        stock_rows_clean=[row for row in scenario.stock_rows_clean if as_day(row["snapshot_date"]) <= end],
        stock_rows_contaminated=[row for row in scenario.stock_rows_contaminated if as_day(row["snapshot_date"]) <= end],
        periods=tuple(period for period in calendar_months() if period.closing <= end),
    )
    labels = {
        "rows": row_labels,
        "months": month_labels,
        "sources": sources[sources["split"] == target].reset_index(drop=True),
    }
    assert_blind(view, target)
    return view, labels


def assert_blind(view: PhaseView, target: str) -> None:
    """뷰에 end 이후 자료나 target 월 정답이 있으면 멈춘다."""
    if not isinstance(view, PhaseView) or view.phase != f"blind_{target}":
        raise RuntimeError("시험 실행기는 가린 뷰만 받는다.")
    end = view.end
    if end > TARGETS[target]["end"]:
        raise RuntimeError("가린 뷰가 시험 마지막 날 이후를 담았다.")
    last_month = f"{end.year}-{end.month:02d}"
    masked = set(TARGETS[target]["months"])
    if any(as_day(row["day"]) > end for row in view.movement_rows):
        raise RuntimeError("가린 뷰에 마지막 날 이후 이동이 있다.")
    if any(as_day(row["snapshot_date"]) > end for row in view.stock_rows_clean + view.stock_rows_contaminated):
        raise RuntimeError("가린 뷰에 마지막 날 이후 재고가 있다.")
    if any(as_day(row["timestamp"]) > end for row in view.approval_rows):
        raise RuntimeError("가린 뷰에 마지막 날 이후 승인이 있다.")
    if any(period.closing > end for period in view.periods):
        raise RuntimeError("가린 뷰에 마지막 날 이후 기간이 있다.")
    if len(view.item_month_truth) and (view.item_month_truth["month"] > last_month).any():
        raise RuntimeError("가린 뷰에 마지막 달 이후 품목월이 있다.")
    if len(view.source_truth) and not view.source_truth["split"].isin(TARGETS[target]["earlier"]).all():
        raise RuntimeError("가린 뷰에 대상 구간 이후 원천 정답이 있다.")
    rows = view.observation_truth[view.observation_truth["month"].isin(masked)]
    if len(rows) and (rows["counts_as_row_positive"].astype(bool).any() or rows["evaluation_group"].notna().any()
                      or rows["subtype"].notna().any()):
        raise RuntimeError("가린 뷰에 대상 월 행 정답이 남아 있다.")
    months = view.item_month_truth[view.item_month_truth["month"].isin(masked)]
    if len(months) and (months["state"] != "blind").any():
        raise RuntimeError("가린 뷰에 대상 월 품목월 정답이 남아 있다.")


def held_keys(view: PhaseView) -> set[tuple[str, str]]:
    """features.held_row_keys와 같은 구조 보류. 단계 확인 대신 가린 뷰 확인을 거친다."""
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


def build_target_frames(view: PhaseView):
    """features.build_frames와 같은 계산. 기준값은 학습 구간에서만 만든다."""
    held = held_keys(view)
    rows = ft._row_records(view, held)
    ft._fit_references(rows)
    months = ft._month_records(view, rows)
    row_frame = pd.DataFrame(rows)
    month_frame = pd.DataFrame(months)
    ft._reject_unit_counts(row_frame.columns)
    ft._reject_unit_counts(month_frame.columns)
    assert_feature_safe(row_frame.loc[:, list(ROW_FEATURES)])
    assert_feature_safe(month_frame.loc[:, list(MONTH_FEATURES)])
    return row_frame, month_frame, held


# ---------------------------------------------------------------- 적합, 점수, 예측 고정

def fit_train_only(rows: pd.DataFrame, months: pd.DataFrame, seed: int) -> dict:
    return {
        "row": ev._fit_pair(rows[rows["split"] == "train"], "row", seed),
        "month": ev._fit_pair(months[months["split"] == "train"], "month", seed),
    }


def score(frame: pd.DataFrame, detector, columns, group=None) -> np.ndarray:
    scores = np.full(len(frame), np.nan)
    mask = frame["scored"].to_numpy(dtype=bool)
    if mask.any():
        positions = np.flatnonzero(mask)
        matrix = ft.model_matrix(frame.iloc[positions], columns, group)
        scores[positions] = np.asarray(detector.score(matrix), dtype=float)
    return scores


def score_pair(frame: pd.DataFrame, detectors: dict, unit: str) -> dict:
    if unit == "row":
        return {
            "mad": score(frame, detectors["mad"], MAD_ROW_FEATURES, MAD_ROW_GROUP),
            "if": score(frame, detectors["if"], ROW_FEATURES),
        }
    return {
        "mad": score(frame, detectors["mad"], MAD_MONTH_FEATURES),
        "if": score(frame, detectors["if"], MONTH_FEATURES),
    }


def rules_for(view: PhaseView, months: tuple[str, ...], held: set) -> dict:
    """대상 월만 두 ERP로 STEP 3 엔진을 돌린다. 행 규칙은 구조 보류다."""
    clean_month = {}
    dirty_month = {}
    for period in view.periods:
        month = f"{period.year}-{period.month:02d}"
        if month not in months:
            continue
        for erp, store in (("clean", clean_month), ("contaminated", dirty_month)):
            result = ev._engine(view, period, erp)
            for record in result.to_dict(orient="records"):
                store[(record["item_id"], month)] = not bool(record["final_normal"])
    return {"clean_month": clean_month, "contaminated_month": dirty_month, "clean_rows": held, "contaminated_rows": held}


def predict(frame: pd.DataFrame, scores: dict, rules: dict, thresholds: dict, month: bool) -> dict[str, list[int]]:
    """M0~M5. B0는 평가 모수가 정해진 뒤 같은 규칙으로 뽑는다."""
    mad_mask = ev._model_mask(frame, scores["mad"])
    if_mask = ev._model_mask(frame, scores["if"])
    mad = ev._threshold_pred(scores["mad"], mad_mask, thresholds["mad"])
    forest = ev._threshold_pred(scores["if"], if_mask, thresholds["if"])
    clean = ev._rule_alerts(frame, rules, "clean", month)
    dirty = ev._rule_alerts(frame, rules, "contaminated", month)
    out = {}
    for base in MODEL_ORDER:
        if base in ("M1", "M2"):
            out[base] = ev.combine(clean, mad, forest, base)
        else:
            out[f"{base}_clean"] = ev.combine(clean, mad, forest, base)
            out[f"{base}_contaminated"] = ev.combine(dirty, mad, forest, base)
    return out


def prediction_hash(frame: pd.DataFrame, keys: list[str], predictions: dict, scores: dict) -> str:
    digest = hashlib.sha256()
    for record in frame.loc[:, keys].astype(str).itertuples(index=False):
        digest.update(("|".join(record) + "\n").encode("utf-8"))
    for name in sorted(predictions):
        digest.update((name + ":" + "".join(str(int(value)) for value in predictions[name]) + "\n").encode("utf-8"))
    for name in sorted(scores):
        values = ["nan" if not np.isfinite(value) else repr(float(value)) for value in scores[name]]
        digest.update((name + ":" + ",".join(values) + "\n").encode("utf-8"))
    return digest.hexdigest()


def join_row_labels(frame: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    table = labels.set_index("observation_id")
    if table.index.has_duplicates or set(table.index) != set(frame["observation_id"]):
        raise RuntimeError("대상 월 행 정답과 예측 행이 1:1이 아니다.")
    joined = frame.copy()
    picked = table.loc[joined["observation_id"]]
    if (picked["row_id"].to_numpy() != joined["row_id"].to_numpy()).any():
        raise RuntimeError("대상 월 행 정답이 다른 행을 가리킨다.")
    joined["evaluation_group"] = ["" if value is None or value != value else str(value) for value in picked["evaluation_group"]]
    joined["counts_as_row_positive"] = picked["counts_as_row_positive"].astype(bool).to_numpy()
    joined["subtype"] = ["" if value is None or value != value else str(value) for value in picked["subtype"]]
    return joined


def join_month_labels(frame: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    table = labels.set_index(["item_id", "month"])
    keys = list(zip(frame["item_id"], frame["month"]))
    if table.index.has_duplicates or set(table.index) != set(keys):
        raise RuntimeError("대상 월 품목월 정답과 예측 품목월이 1:1이 아니다.")
    joined = frame.copy()
    picked = table.loc[keys]
    joined["state"] = picked["state"].to_numpy()
    joined["new_source"] = picked["new_source"].astype(bool).to_numpy()
    joined["carry_only"] = picked["carry_only"].astype(bool).to_numpy()
    return joined


# ---------------------------------------------------------------- 한 seed 평가

def thresholds_of(lock: dict) -> dict:
    return {unit: {kind: float(lock["thresholds"][unit][kind]["threshold"]) for kind in ("mad", "if")} for unit in ("row", "month")}


def check_settings(lock: dict, detectors: dict) -> dict:
    """학습 구간 재적합이 검증 때와 같은 설정·학습 표본 수인지 본다."""
    choice = {
        unit: {
            "mad": {"threshold": lock["thresholds"][unit]["mad"]["threshold"]},
            "if": {"threshold": lock["thresholds"][unit]["if"]["threshold"], "quantile": lock["thresholds"][unit]["if"]["quantile"]},
        }
        for unit in ("row", "month")
    }
    settings = ev._settings(choice["row"], choice["month"], detectors)
    if settings != lock["settings"] or config_hash(settings) != lock["config_hash"]:
        raise RuntimeError("학습 재적합 설정이 검증 잠금과 다르다.")
    return settings


def check_reproduction(rows, months, detectors, lock: dict) -> dict:
    """재적합 모델로 검증 월을 다시 채점해 잠금의 M1·M2 혼동 수와 맞춘다. 시험 월은 보지 않는다."""
    thresholds = thresholds_of(lock)
    row_frame = rows[(rows["split"] == "validation") & (rows["evaluation_group"] != "control")].reset_index(drop=True)
    month_frame = ev.month_populations(months)["primary"]
    out = {}
    for unit, frame, month in (("row", row_frame, False), ("month", month_frame, True)):
        scores = score_pair(frame, detectors[unit], unit)
        for name, kind in (("M1", "mad"), ("M2", "if")):
            mask = ev._model_mask(frame, scores[kind])
            pred = ev._threshold_pred(scores[kind], mask, thresholds[unit][kind])
            metrics = ev._metrics(frame, pred, month=month, ranking=scores[kind])
            stored = lock["models"][unit][name]
            for key in ("full_tp", "full_fp", "full_fn", "unscored_rows", "full_denominator"):
                if metrics[key] != stored[key]:
                    raise RuntimeError(f"재적합 모델의 검증 {unit} {name} {key}가 잠금과 다르다.")
            out[f"{unit}_{name}"] = {key: metrics[key] for key in ("full_tp", "full_fp", "full_fn")}
    return out


def evaluate_seed(scenario, lock: dict, representative: dict, *, target: str = "test") -> dict:
    """한 seed·주입률의 대상 월 평가. target='validation'은 같은 경로로 검증 지표를 재현하는 모의 단계다."""
    started = time.perf_counter()
    seed = int(lock["seed"])
    if scenario.manifest["data_hash"] != lock["data_hash"]:
        raise RuntimeError("다시 만든 시나리오의 data_hash가 검증 잠금과 다르다.")
    if int(scenario.book.seed) != seed or [int(scenario.manifest["rate_numerator"]), int(scenario.manifest["rate_denominator"])] != lock["rate"]:
        raise RuntimeError("시나리오의 seed 또는 주입률이 잠금과 다르다.")
    view, labels = target_view(scenario, target)
    rows, months, held = build_target_frames(view)
    detectors = fit_train_only(rows, months, seed)
    settings = check_settings(lock, detectors)
    reproduction = check_reproduction(rows, months, detectors, lock) if target == "test" else None
    thresholds = thresholds_of(lock)
    target_months = TARGETS[target]["months"]
    row_target = rows[rows["split"] == target].reset_index(drop=True)
    month_target = months[months["split"] == target].reset_index(drop=True)
    rules = rules_for(view, target_months, held)
    row_scores = score_pair(row_target, detectors["row"], "row")
    month_scores = score_pair(month_target, detectors["month"], "month")
    row_pred = predict(row_target, row_scores, rules, thresholds["row"], month=False)
    month_pred = predict(month_target, month_scores, rules, thresholds["month"], month=True)
    frozen = {
        "row": prediction_hash(row_target, ["observation_id", "month", "row_id"], row_pred, row_scores),
        "month": prediction_hash(month_target, ["item_id", "month"], month_pred, month_scores),
    }
    rows_joined = join_row_labels(row_target, labels["rows"])
    months_joined = join_month_labels(month_target, labels["months"])
    report = _evaluate(
        seed, rows_joined, months_joined, row_pred, month_pred, row_scores, month_scores, labels["sources"], target,
    )
    rate = rate_label(lock["rate"])
    report.update({
        "target": target,
        "target_months": list(target_months),
        "seed": seed,
        "rate": list(lock["rate"]),
        "data_hash": lock["data_hash"],
        "validation_content_hash": lock["content_hash"],
        "thresholds": thresholds,
        "settings_config_hash": config_hash(settings),
        "reproduction": reproduction,
        "prediction_hash": frozen,
        "representative_models": representative[rate],
        "seed_policy": {key: lock["validation_selected"][key]["model"] for key in SELECTED_KEYS},
        "train_rows": {"row": detectors["row"]["train_rows"], "month": detectors["month"]["train_rows"]},
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    })
    return ev._plain(report)


def rate_label(rate) -> str:
    return agg.rate_label(rate)


def _evaluate(seed, rows, months, row_pred, month_pred, row_scores, month_scores, sources, target) -> dict:
    row_keep = (rows["evaluation_group"] != "control").to_numpy()
    month_keep = {
        "primary": (months["state"] != "control").to_numpy(),
        "restricted": (~months["state"].isin(["control", "carry"])).to_numpy(),
        "all_active": np.ones(len(months), dtype=bool),
    }
    row_frame = rows[row_keep].reset_index(drop=True)
    row_models = _subset(row_pred, row_scores, row_keep)
    row_models["pred"]["B0"] = ev._random_like(row_models["pred"]["M1"], seed)
    populations = {}
    for name, keep in month_keep.items():
        frame = months[keep].reset_index(drop=True)
        subset = _subset(month_pred, month_scores, keep)
        subset["pred"]["B0"] = ev._random_like(subset["pred"]["M1"], seed + 1)
        populations[name] = (frame, subset)
    month_frame, month_models = populations["primary"]
    models = {
        "row": _metric_block(row_frame, row_models, month=False),
        "month": _metric_block(month_frame, month_models, month=True),
        "month_from_rows": ev._lifted_month_metrics(row_frame, month_frame, row_models["pred"]),
    }
    secondary = {}
    for name in ("restricted", "all_active"):
        frame, subset = populations[name]
        secondary[name] = {
            "denominator": int(len(frame)),
            "positives": int(sum(ev._labels(frame, True))),
            "models": _metric_block(frame, subset, month=True),
        }
        if name == "all_active":
            states = frame["state"].tolist()
            secondary[name]["alerts_by_state"] = {
                model: {state: int(sum(flag for flag, current in zip(values, states) if current == state)) for state in STATES}
                for model, values in subset["pred"].items()
            }
            secondary[name]["state_counts"] = {state: int(sum(1 for current in states if current == state)) for state in STATES}
    return {
        "models": models,
        "month_secondary": secondary,
        "incremental": {
            "row": incremental(ev._labels(row_frame, False), row_models["pred"]),
            "month": incremental(ev._labels(month_frame, True), month_models["pred"]),
        },
        "subtype_recall": {
            "row": subtype_recall(sources, row_frame, row_models["pred"], month=False),
            "month": subtype_recall(sources, month_frame, month_models["pred"], month=True),
        },
        "intensity_recall": intensity_recall(sources, row_frame, row_models["pred"]),
        "population": {
            "target_rows": int(len(rows)),
            "row_primary": int(len(row_frame)),
            "row_positives": int(sum(ev._labels(row_frame, False))),
            "row_structural_unscored": int((~row_frame["scored"]).sum()),
            "control_rows": int((~row_keep).sum()),
            "target_months": int(len(months)),
            "month_primary": int(len(month_frame)),
            "month_primary_positives": int(sum(ev._labels(month_frame, True))),
            "month_restricted": int(month_keep["restricted"].sum()),
            "carry_months": int((months["state"] == "carry").sum()),
            "control_months": int((months["state"] == "control").sum()),
            "month_held_unscored": int((~month_frame["scored"]).sum()),
            "source_events": int(len(sources)),
        },
    }


def _subset(pred: dict, scores: dict, keep: np.ndarray) -> dict:
    return {
        "pred": {name: [value for value, flag in zip(values, keep) if flag] for name, values in pred.items()},
        "scores": {name: np.asarray(values)[keep] for name, values in scores.items()},
    }


def _metric_block(frame, subset: dict, month: bool) -> dict:
    ranking = {"M1": subset["scores"]["mad"], "M2": subset["scores"]["if"]}
    return {
        name: ev._metrics(frame, values, month=month, ranking=ranking.get(name))
        for name, values in subset["pred"].items()
    }


def incremental(y: list[int], pred: dict) -> dict:
    """같은 ERP의 M0 대비 더 잡은 양성, 더 낸 오경보, 놓친 M0 양성."""
    out = {}
    for name, values in pred.items():
        erp = "contaminated" if name.endswith("_contaminated") else "clean"
        base = pred[f"M0_{erp}"]
        out[name] = {
            "vs": f"M0_{erp}",
            "added_tp": int(sum(1 for label, new, old in zip(y, values, base) if label == 1 and new == 1 and old == 0)),
            "added_fp": int(sum(1 for label, new, old in zip(y, values, base) if label == 0 and new == 1 and old == 0)),
            "lost_tp": int(sum(1 for label, new, old in zip(y, values, base) if label == 1 and new == 0 and old == 1)),
        }
    return out


def subtype_recall(sources: pd.DataFrame, frame, pred: dict, month: bool) -> dict:
    keys = ev._keys(frame, month)
    out = {}
    for name, values in pred.items():
        alerts = dict(zip(keys, values))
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


def intensity_recall(sources: pd.DataFrame, row_frame, pred: dict) -> dict:
    out = {}
    for name, values in pred.items():
        alerts = dict(zip(row_frame["observation_id"].tolist(), values))
        buckets = {key: {"hits": 0, "total": 0} for key in ("below_0.25", "below_1", "at_least_1", "not_applicable")}
        clipped = 0
        for source in sources.to_dict(orient="records"):
            if source["evaluation_group"] != "ml_candidate":
                continue
            change = quantity_change(source["original_value"], source["new_value"], source["subtype"], source["erp_delta"])
            clipped += int(change["clipped"])
            key = ev._bucket(change["abs_relative"]) if change["category"] != "not_applicable" else "not_applicable"
            ids = [value for value in str(source["observation_ids"]).split(",") if value]
            buckets[key]["total"] += 1
            buckets[key]["hits"] += int(any(alerts.get(value, 0) == 1 for value in ids))
        for bucket in buckets.values():
            bucket["recall"] = None if bucket["total"] == 0 else bucket["hits"] / bucket["total"]
        buckets["clipped_decreases"] = clipped
        out[name] = buckets
    return out


# ---------------------------------------------------------------- 시험 집계 (선택하지 않는다)

def aggregate_holdout(runs: list[dict]) -> dict:
    rates = sorted({tuple(run["rate"]) for run in runs})
    out = {"statistics": {
        "unit": "independent_seed",
        "std": "sample_ddof_1",
        "ci": f"{int(agg.CI_LEVEL * 100)}% percentile bootstrap of the seed mean",
        "bootstrap_resamples": agg.BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": agg.BOOTSTRAP_SEED,
        "selection": "none; representative and seed-policy models come from validation locks",
    }, "by_rate": {}}
    for rate in rates:
        chosen = sorted((run for run in runs if tuple(run["rate"]) == rate), key=lambda run: run["seed"])
        out["by_rate"][rate_label(rate)] = _aggregate_rate(chosen)
    return out


def _aggregate_rate(runs: list[dict]) -> dict:
    conditions = {}
    for unit, erp in agg.CONDITIONS:
        label = agg.condition_label(unit, erp)
        names = [agg.model_name(base, erp) for base in (*MODEL_ORDER, "B0")]
        column = lambda name, metric: [run["models"][unit][name].get(metric) for run in runs]  # noqa: E731
        summary = {name: {metric: agg.summarize(column(name, metric)) for metric in agg.METRICS} for name in names}
        representative = runs[0]["representative_models"][label]
        if any(run["representative_models"][label] != representative for run in runs):
            raise RuntimeError("seed마다 대표 모델이 다르다.")
        policy = [run["seed_policy"][label] for run in runs]
        policy_values = {metric: [run["models"][unit][name].get(metric) for run, name in zip(runs, policy)] for metric in agg.METRICS}
        comparisons = {}
        pairs = [(agg.model_name(left, erp), agg.model_name(right, erp), f"{left}_vs_{right}") for left, right in agg.COMPARISONS]
        for left, right, key in pairs:
            comparisons[key] = {metric: agg.paired(column(left, metric), column(right, metric)) for metric in agg.COMPARISON_METRICS}
        base = agg.model_name("M0", erp)
        comparisons["representative_vs_M0"] = {
            metric: agg.paired(column(representative, metric), column(base, metric)) for metric in agg.COMPARISON_METRICS
        }
        comparisons["seed_policy_vs_representative"] = {
            metric: agg.paired(policy_values[metric], column(representative, metric)) for metric in agg.COMPARISON_METRICS
        }
        increments = {
            name: {
                key: agg.summarize([run["incremental"][unit][name][key] for run in runs])
                for key in ("added_tp", "added_fp", "lost_tp")
            }
            for name in names
        }
        conditions[label] = {
            "representative": representative,
            "representative_summary": summary[representative],
            "seed_policy_models": dict(sorted({name: policy.count(name) for name in set(policy)}.items())),
            "seed_policy_summary": {metric: agg.summarize(values) for metric, values in policy_values.items()},
            "summary": summary,
            "comparisons": comparisons,
            "incremental_vs_M0": increments,
        }
    return {
        "seeds": [int(run["seed"]) for run in runs],
        "n_seeds": len(runs),
        "conditions": conditions,
        "per_seed": _per_seed(runs),
        "subtype_recall": _pooled(runs, "subtype_recall"),
        "intensity_recall": _pooled_intensity(runs),
        "all_active_alerts_by_state": {
            name: {state: agg.summarize([run["month_secondary"]["all_active"]["alerts_by_state"][name][state] for run in runs]) for state in STATES}
            for name in runs[0]["month_secondary"]["all_active"]["alerts_by_state"]
        },
        "all_active_state_counts": {
            state: agg.summarize([run["month_secondary"]["all_active"]["state_counts"][state] for run in runs]) for state in STATES
        },
        "restricted": {
            name: {metric: agg.summarize([run["month_secondary"]["restricted"]["models"][name].get(metric) for run in runs])
                   for metric in ("full_f1", "alerts_per_1000")}
            for name in runs[0]["month_secondary"]["restricted"]["models"]
        },
        "month_from_rows": {
            name: {metric: agg.summarize([run["models"]["month_from_rows"][name].get(metric) for run in runs])
                   for metric in ("full_f1", "full_precision", "full_recall", "alerts_per_1000")}
            for name in ("M1", "M2")
        },
        "population": {key: agg.summarize([run["population"][key] for run in runs]) for key in sorted(runs[0]["population"])},
    }


def _per_seed(runs: list[dict]) -> list[dict]:
    out = []
    for run in runs:
        for unit, erp in agg.CONDITIONS:
            for base in (*MODEL_ORDER, "B0"):
                name = agg.model_name(base, erp)
                metrics = run["models"][unit][name]
                out.append({
                    "seed": int(run["seed"]),
                    "condition": agg.condition_label(unit, erp),
                    "model": name,
                    **{metric: metrics.get(metric) for metric in agg.METRICS},
                    "full_tp": metrics.get("full_tp"),
                    "full_fp": metrics.get("full_fp"),
                    "full_fn": metrics.get("full_fn"),
                    "full_denominator": metrics.get("full_denominator"),
                })
    return out


def _pooled(runs: list[dict], key: str) -> dict:
    out = {}
    for unit in ("row", "month"):
        out[unit] = {}
        for name in runs[0][key][unit]:
            pooled = {}
            for run in runs:
                for subtype, bucket in run[key][unit][name].items():
                    entry = pooled.setdefault(subtype, {"hits": 0, "total": 0})
                    entry["hits"] += int(bucket["hits"])
                    entry["total"] += int(bucket["total"])
            out[unit][name] = {
                subtype: {**entry, "pooled_recall": None if entry["total"] == 0 else entry["hits"] / entry["total"]}
                for subtype, entry in sorted(pooled.items())
            }
    return out


def _pooled_intensity(runs: list[dict]) -> dict:
    out = {}
    for name in runs[0]["intensity_recall"]:
        pooled = {}
        clipped = 0
        for run in runs:
            for bucket, entry in run["intensity_recall"][name].items():
                if bucket == "clipped_decreases":
                    clipped += int(entry)
                    continue
                target = pooled.setdefault(bucket, {"hits": 0, "total": 0})
                target["hits"] += int(entry["hits"])
                target["total"] += int(entry["total"])
        out[name] = {
            **{bucket: {**entry, "pooled_recall": None if entry["total"] == 0 else entry["hits"] / entry["total"]}
               for bucket, entry in pooled.items()},
            "clipped_decreases": clipped,
        }
    return out


# ---------------------------------------------------------------- 승인, 정체성, 1회 실행 보호

def protocol_hash() -> str:
    text = json.dumps(PROTOCOL, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def holdout_identity(ignored=()) -> dict:
    commit = head_commit()
    return {
        "holdout_source_commit": commit,
        "source_tree": git("rev-parse", f"{commit}:{SOURCE_TREE}"),
        "source_files": {
            path: git("hash-object", str(ROOT / path)) for path in (*LOCKED_SOURCES, *RUNNER_SOURCES, *HOLDOUT_SOURCES)
        },
        "environment": environment(),
        "untracked_ignored": list(ignored),
    }


def require_clean_for_holdout(out_dir: Path, approval_path: Path) -> dict:
    """추적 파일 변경 금지. 비추적은 허용 목록과 시험 결과 폴더만. 승인 표식은 커밋되어 있어야 한다."""
    dirty, ignored = working_status()
    prefix = _prefix(out_dir)
    approval = _prefix(approval_path, folder=False)
    blocking = []
    for line in dirty:
        path = line[3:].strip().strip('"')
        if line.startswith("??") and prefix is not None and path.startswith(prefix) and path != approval:
            continue
        blocking.append(line)
    if blocking:
        raise RuntimeError("커밋되지 않은 변경이 있어 시험을 실행하지 않는다: " + "; ".join(blocking))
    if approval is None:
        raise RuntimeError("승인 표식이 저장소 밖에 있다.")
    try:
        git("ls-files", "--error-unmatch", approval)
    except Exception as error:
        raise RuntimeError("승인 표식이 커밋되어 있지 않다.") from error
    return holdout_identity(ignored)


def write_approval(approved_by: str, path: Path = APPROVAL_PATH, *, validation_dir: Path = VALIDATION_DIR) -> dict:
    """사람의 실행 승인을 기록한다. 이 파일을 커밋해야 시험이 열린다. 시험은 실행하지 않는다."""
    if not str(approved_by).strip():
        raise RuntimeError("승인자가 비어 있다.")
    if path.exists():
        raise RuntimeError("승인 표식이 이미 있다.")
    dirty, _ignored = working_status()
    if dirty:
        raise RuntimeError("작업 트리가 깨끗할 때만 승인 표식을 만든다: " + "; ".join(dirty))
    manifest = read_lock(Path(validation_dir) / "manifest.json")
    commit = head_commit()
    approval = {
        "approved_by": str(approved_by).strip(),
        "approved_at": _now(),
        "statement": "04E 시험 실행기 검토 후 최종 시험 1회 실행을 승인한다.",
        "validation_manifest_content_hash": manifest["content_hash"],
        "validation_source_commit": manifest["source_commit"],
        "holdout_source_commit": commit,
        "holdout_source_files": {path_: git("rev-parse", f"{commit}:{path_}") for path_ in HOLDOUT_SOURCES},
        "protocol_hash": protocol_hash(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(approval, ensure_ascii=False, indent=2))
    return approval


def read_approval(path: Path, manifest: dict, identity: dict, *, check_source: bool = True) -> dict:
    if not Path(path).exists():
        raise RuntimeError("실행 승인 표식이 없어 시험을 실행하지 않는다.")
    approval = json.loads(Path(path).read_text(encoding="utf-8"))
    if approval.get("validation_manifest_content_hash") != manifest["content_hash"]:
        raise RuntimeError("승인 표식이 다른 검증 종합 잠금을 가리킨다.")
    if approval.get("protocol_hash") != protocol_hash():
        raise RuntimeError("승인 표식의 시험 규약 hash가 현재와 다르다.")
    if not str(approval.get("approved_by", "")).strip():
        raise RuntimeError("승인 표식에 승인자가 없다.")
    if check_source:
        commit = approval.get("holdout_source_commit", "")
        try:
            git("merge-base", "--is-ancestor", commit, "HEAD")
        except Exception as error:
            raise RuntimeError("승인된 실행기 커밋이 현재 이력에 없다.") from error
        for path_, blob in approval.get("holdout_source_files", {}).items():
            if identity["source_files"].get(path_) != blob:
                raise RuntimeError(f"승인 뒤 실행기 파일이 바뀌었다: {path_}")
        if set(approval.get("holdout_source_files", {})) != set(HOLDOUT_SOURCES):
            raise RuntimeError("승인 표식의 실행기 파일 목록이 다르다.")
    return approval


def header_for(plan: Plan, verified: dict, identity: dict, approval: dict) -> dict:
    manifest = verified["manifest"]
    approval_text = json.dumps(approval, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "holdout_version": PROTOCOL_VERSION,
        "protocol": PROTOCOL,
        "protocol_hash": protocol_hash(),
        "plan_hash": plan.plan_hash(),
        "validation_manifest_content_hash": manifest["content_hash"],
        "validation_source_commit": manifest["source_commit"],
        "holdout_source_commit": identity["holdout_source_commit"],
        "source_tree": identity["source_tree"],
        "source_files": identity["source_files"],
        "environment": identity["environment"],
        "approval_hash": hashlib.sha256(approval_text.encode("utf-8")).hexdigest(),
        "representative": verified["representative"],
    }


HEADER_KEYS = (
    "holdout_version", "protocol_hash", "plan_hash", "validation_manifest_content_hash", "validation_source_commit",
    "holdout_source_commit", "source_tree", "source_files", "environment", "approval_hash", "representative",
)


def run_holdout(plan: Plan = FULL_PLAN, *, validation_dir: Path = VALIDATION_DIR, out_dir: Path = HOLDOUT_DIR,
                approval_path: Path = APPROVAL_PATH, confirm: str = "", identity: dict | None = None,
                check_source: bool = True, expected_environment: dict | None = None, log=print) -> dict:
    """승인·잠금·정체성을 모두 확인한 뒤 시험 월을 seed별로 1회 채점한다. 끝나면 다시 열리지 않는다."""
    out_dir = Path(out_dir)
    with RunLock(out_dir) as guard:
        return _run_locked(
            plan, validation_dir=validation_dir, out_dir=out_dir, approval_path=approval_path, confirm=confirm,
            identity=identity, check_source=check_source, expected_environment=expected_environment,
            log=log, token=guard.token,
        )


class RunLock:
    """RUNNING.lock을 배타적으로 만들어 한 프로세스만 실행하게 한다. 자기 표식만 지우고 남의 표식은 건드리지 않는다."""

    def __init__(self, out_dir: Path):
        self.path = Path(out_dir) / "RUNNING.lock"
        self.token = uuid.uuid4().hex

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        owner = {"token": self.token, "pid": os.getpid(), "host": socket.gethostname(), "acquired_at": _now()}
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise RuntimeError(RUN_LOCK_HELD + " 현재 표식: " + _read_text(self.path)) from error
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(owner, ensure_ascii=False))
        return self

    def __exit__(self, *_exc) -> None:
        try:
            current = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if current.get("token") == self.token:
            self.path.unlink()


RUN_LOCK_HELD = (
    "RUNNING.lock이 있어 시험을 실행하지 않는다. 다른 실행이 진행 중이거나 비정상 종료된 것이다. "
    "표식은 자동으로 지우거나 시간 초과로 넘겨받지 않는다. 표식의 pid 프로세스가 실제로 끝났는지 확인하고 "
    "progress.json과 runs/의 봉인을 점검한 뒤 사람이 직접 지운다."
)
MISSING_RESULT = (
    "진행 기록에 완료로 남은 시험 결과 파일이 없다. 자동으로 다시 채점하지 않는다. "
    "같은 content_hash의 검증된 사본을 runs/에 복구한 뒤 다시 실행한다."
)


def _run_locked(plan: Plan, *, validation_dir: Path, out_dir: Path, approval_path: Path, confirm: str,
                identity: dict | None, check_source: bool, expected_environment: dict | None, log, token: str) -> dict:
    if (out_dir / "manifest.json").exists():
        raise RuntimeError(ONE_SHOT_DONE)
    verified = verify_validation(plan, validation_dir, check_source=check_source, expected_environment=expected_environment)
    if not confirm or not verified["manifest"]["content_hash"].startswith(str(confirm)) or len(str(confirm)) < 12:
        raise RuntimeError("확인 문자열은 검증 종합 잠금 content_hash 앞 12자 이상이어야 한다.")
    identity = identity if identity is not None else require_clean_for_holdout(out_dir, approval_path)
    if identity["environment"] != verified["manifest"]["environment"]:
        raise RuntimeError("실행 환경이 검증 잠금과 다르다.")
    approval = read_approval(approval_path, verified["manifest"], identity, check_source=check_source)
    header = header_for(plan, verified, identity, approval)
    start = _open_start(out_dir, header, plan, verified, log)
    progress = _open_progress(out_dir, header, plan, start, token)
    total = len(plan.runs())
    started = time.perf_counter()
    for index, (seed, rate) in enumerate(plan.runs(), start=1):
        key = run_key(seed, rate)
        path = out_dir / "runs" / f"{key}.json"
        entry = progress["runs"][key]
        if entry["status"] == "completed" and not path.exists():
            raise RuntimeError(f"{MISSING_RESULT} ({key}, content_hash {entry.get('content_hash')})")
        if path.exists():
            stored = verify_result(path, header, seed, rate)
            if entry["status"] == "completed":
                if stored["content_hash"] != entry.get("content_hash"):
                    raise RuntimeError(f"시험 결과 봉인이 진행 기록의 content_hash와 다르다. 자동으로 다시 채점하지 않는다: {key}")
            else:
                entry["attempts"].append({"status": "adopted_existing_result", "at": _now()})
                _complete(entry, stored)
                _save_progress(out_dir, progress, token)
            log(f"[{_done(progress)}/{total}] {key} 이미 봉인된 시험 결과 확인, 재계산하지 않음")
            continue
        if entry["status"] == "running":
            entry["attempts"][-1].update({"status": "interrupted", "finished_at": _now()})
        attempt = {"status": "running", "started_at": _now()}
        entry["attempts"].append(attempt)
        entry["status"] = "running"
        _save_progress(out_dir, progress, token)
        log(f"[{index}/{total}] {key} 시험 채점 시작")
        tick = time.perf_counter()
        try:
            scenario = build_scenario(plan.config, int(seed), int(rate[0]), int(rate[1]), header["holdout_source_commit"])
            report = evaluate_seed(scenario, verified["locks"][key], verified["representative"], target="test")
            del scenario
            report.update({key_: header[key_] for key_ in HEADER_KEYS})
            report.update({"run_key": key, "run_id": start["run_id"], "holdout_scored": 1})
            write_sealed(report, path, token)
            stored = verify_result(path, header, seed, rate)
        except BaseException as error:
            attempt.update({
                "status": "failed" if isinstance(error, Exception) else "interrupted",
                "finished_at": _now(),
                "seconds": round(time.perf_counter() - tick, 3),
                "error": f"{type(error).__name__}: {error}",
                "traceback_tail": traceback.format_exc().splitlines()[-6:],
            })
            entry["status"] = attempt["status"]
            progress["partial"] = True
            _save_progress(out_dir, progress, token)
            log(f"[{_done(progress)}/{total}] {key} {attempt['status']}: {attempt['error']} (부분 완료, 같은 정체성으로만 재개)")
            raise
        attempt.update({"status": "completed", "finished_at": _now(), "seconds": stored["elapsed_seconds"]})
        _complete(entry, stored)
        _save_progress(out_dir, progress, token)
        log(f"[{_done(progress)}/{total}] {key} 완료 {stored['elapsed_seconds']:.1f}s, 누적 {time.perf_counter() - started:.1f}s")
    if _done(progress) != total:
        raise RuntimeError("완료되지 않은 seed가 있어 시험 종합 잠금을 만들지 않는다.")
    progress["partial"] = False
    _save_progress(out_dir, progress, token)
    return finalize(plan, out_dir, header, progress, start, token)


def verify_result(path: Path, header: dict, seed: int, rate) -> dict:
    stored = read_lock(path)
    if "content_hash" not in stored:
        raise RuntimeError(f"시험 결과에 봉인이 없다: {path.name}")
    for key in HEADER_KEYS:
        if stored.get(key) != header[key]:
            raise RuntimeError(f"시험 결과의 {key}가 이번 실행 정체성과 다르다: {path.name}")
    if stored.get("seed") != int(seed) or stored.get("rate") != [int(rate[0]), int(rate[1])] or stored.get("target") != "test":
        raise RuntimeError(f"시험 결과의 seed·주입률·대상이 다르다: {path.name}")
    return stored


def finalize(plan: Plan, out_dir: Path, header: dict, progress: dict, start: dict, token: str) -> dict:
    runs = []
    for seed, rate in plan.runs():
        key = run_key(seed, rate)
        path = out_dir / "runs" / f"{key}.json"
        if not path.exists():
            raise RuntimeError(f"{MISSING_RESULT} ({key})")
        stored = verify_result(path, header, seed, rate)
        if stored["content_hash"] != progress["runs"][key].get("content_hash"):
            raise RuntimeError(f"시험 결과 봉인이 진행 기록의 content_hash와 다르다: {key}")
        runs.append(stored)
    attempts = [attempt for entry in progress["runs"].values() for attempt in entry["attempts"]]
    manifest = {
        **{key: header[key] for key in HEADER_KEYS},
        "protocol": PROTOCOL,
        "run_id": start["run_id"],
        "started_at": start["started_at"],
        "target": "test",
        "runs": [
            {
                "run_key": run["run_key"],
                "seed": run["seed"],
                "rate": run["rate"],
                "data_hash": run["data_hash"],
                "content_hash": run["content_hash"],
                "validation_content_hash": run["validation_content_hash"],
                "prediction_hash": run["prediction_hash"],
                "seconds": run["elapsed_seconds"],
            }
            for run in runs
        ],
        "completed": len(runs),
        "total": len(plan.runs()),
        "attempts": {
            "total": len(attempts),
            "failed": sum(1 for attempt in attempts if attempt["status"] == "failed"),
            "interrupted": sum(1 for attempt in attempts if attempt["status"] == "interrupted"),
        },
        "run_seconds_total": round(sum(run["elapsed_seconds"] for run in runs), 3),
        "aggregate": aggregate_holdout(runs),
        "interpretation": (
            "시험 결과는 그대로 보고한다. 시험 결과로 모델·임계값·특징을 다시 고르지 않는다. "
            "신뢰구간은 합성 seed 10개 사이 변동이며 실제 공장으로 일반화하지 않는다."
        ),
        "holdout_scored": len(runs),
    }
    write_sealed(manifest, out_dir / "manifest.json", token)
    return read_lock(out_dir / "manifest.json")


def write_sealed(report: dict, path: Path, token: str) -> None:
    """봉인한 결과를 고유 임시 파일에 다 쓴 뒤 대상 이름으로 배타적으로 옮긴다. 이미 있으면 덮어쓰지 않는다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"봉인된 시험 결과를 덮어쓰지 않는다: {path.name}")
    temporary = path.with_name(f".{path.name}.{token}.{uuid.uuid4().hex}.tmp")
    with open(temporary, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(seal(report), ensure_ascii=False, indent=2))
        handle.flush()
        os.fsync(handle.fileno())
    try:
        if os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
    except FileExistsError as error:
        temporary.unlink()
        raise RuntimeError(f"봉인된 시험 결과를 덮어쓰지 않는다: {path.name}") from error


def _read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return "(읽을 수 없음)"


def _open_start(out_dir: Path, header: dict, plan: Plan, verified: dict, log) -> dict:
    """시작 표식을 배타적으로 만든다. 이미 있으면 같은 정체성일 때만 재개한다."""
    path = out_dir / "START.json"
    if path.exists():
        start = json.loads(path.read_text(encoding="utf-8"))
        for key in HEADER_KEYS:
            if start["header"].get(key) != header[key]:
                raise RuntimeError(f"시작 표식의 {key}가 현재와 달라 시험을 다시 열지 않는다.")
        log(f"시험 실행 {start['run_id']} 재개")
        return start
    for seed, rate in plan.runs():
        scenario = build_scenario(plan.config, int(seed), int(rate[0]), int(rate[1]), header["holdout_source_commit"])
        expected = verified["locks"][run_key(seed, rate)]["data_hash"]
        if scenario.manifest["data_hash"] != expected:
            raise RuntimeError(f"다시 만든 data_hash가 검증 잠금과 다르다: {run_key(seed, rate)}")
        del scenario
    started_at = _now()
    seed_text = json.dumps(header, ensure_ascii=False, sort_keys=True) + started_at
    start = {
        "run_id": hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16],
        "started_at": started_at,
        "header": header,
        "data_checked": True,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(start, ensure_ascii=False, indent=2))
    log(f"시험 실행 {start['run_id']} 시작 표식 기록")
    return start


def _open_progress(out_dir: Path, header: dict, plan: Plan, start: dict, token: str) -> dict:
    path = out_dir / "progress.json"
    if path.exists():
        progress = json.loads(path.read_text(encoding="utf-8"))
        if progress.get("run_id") != start["run_id"]:
            raise RuntimeError("진행 기록의 실행 ID가 시작 표식과 다르다.")
        if list(progress["runs"]) != [run_key(seed, rate) for seed, rate in plan.runs()]:
            raise RuntimeError("진행 기록의 실행 목록이 계획과 다르다.")
        progress["resumes"] = int(progress.get("resumes", 0)) + 1
        return progress
    progress = {
        "run_id": start["run_id"],
        "created_at": _now(),
        "resumes": 0,
        "partial": True,
        "total": len(plan.runs()),
        "runs": {
            run_key(seed, rate): {"seed": seed, "rate": list(rate), "status": "pending", "attempts": []}
            for seed, rate in plan.runs()
        },
    }
    _save_progress(out_dir, progress, token)
    return progress


def _save_progress(out_dir: Path, progress: dict, token: str) -> None:
    path = Path(out_dir) / "progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    progress["completed"] = _done(progress)
    progress["updated_at"] = _now()
    temporary = path.with_name(f".progress.{token}.{uuid.uuid4().hex}.tmp")
    with open(temporary, "x", encoding="utf-8") as handle:
        handle.write(json.dumps(progress, ensure_ascii=False, indent=2))
    os.replace(temporary, path)


def _complete(entry: dict, stored: dict) -> None:
    entry.update({"status": "completed", "content_hash": stored["content_hash"], "seconds": stored["elapsed_seconds"]})


def _done(progress: dict) -> int:
    return sum(1 for entry in progress["runs"].values() if entry["status"] == "completed")


def _prefix(path: Path, folder: bool = True) -> str | None:
    try:
        relative = Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None
    return relative.rstrip("/") + "/" if folder else relative


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def readiness(plan: Plan = FULL_PLAN, *, validation_dir: Path = VALIDATION_DIR, out_dir: Path = HOLDOUT_DIR,
              approval_path: Path = APPROVAL_PATH) -> dict:
    """시나리오를 만들거나 채점하지 않고 실행 가능 여부만 본다."""
    verified = verify_validation(plan, validation_dir)
    return {
        "validation_manifest": verified["manifest"]["content_hash"],
        "validation_locks": len(verified["locks"]),
        "representative": verified["representative"],
        "added_sources_since_validation": verified["added_sources"],
        "approval_present": Path(approval_path).exists(),
        "started": (Path(out_dir) / "START.json").exists(),
        "finished": (Path(out_dir) / "manifest.json").exists(),
        "protocol_hash": protocol_hash(),
        "holdout_scored": 0 if not (Path(out_dir) / "manifest.json").exists() else "sealed",
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="최종 시험 1회 실행기. 승인 표식 없이는 시험을 열지 않는다.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="검증 잠금과 승인 상태만 확인한다(채점 없음).")
    group.add_argument("--status", action="store_true", help="시험 진행 기록을 출력한다.")
    group.add_argument("--write-approval", metavar="NAME", help="실행 승인 표식을 만든다(채점 없음).")
    group.add_argument("--execute", action="store_true", help="승인된 최종 시험을 실행한다.")
    parser.add_argument("--confirm", default="", help="검증 종합 잠금 content_hash 앞 12자 이상")
    args = parser.parse_args(argv)
    if args.check:
        print(json.dumps(readiness(), ensure_ascii=False, indent=2))
        return 0
    if args.status:
        path = HOLDOUT_DIR / "progress.json"
        print("진행 기록 없음" if not path.exists() else json.dumps(
            {key: entry["status"] for key, entry in json.loads(path.read_text(encoding="utf-8"))["runs"].items()}, indent=2))
        return 0
    if args.write_approval:
        print(json.dumps(write_approval(args.write_approval), ensure_ascii=False, indent=2))
        return 0
    started = time.perf_counter()
    manifest = run_holdout(FULL_PLAN, confirm=args.confirm)
    print(json.dumps({
        "run_id": manifest["run_id"],
        "completed": manifest["completed"],
        "content_hash": manifest["content_hash"],
        "wall_seconds": round(time.perf_counter() - started, 3),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
