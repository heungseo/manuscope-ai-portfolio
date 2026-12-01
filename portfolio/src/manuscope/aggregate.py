"""본 규모 검증 결과의 seed 단위 집계. 검증 잠금만 읽고 시험 구간은 다루지 않는다.

통계 단위는 독립 seed 하나다. 평균, 표본표준편차(ddof=1), 고정 난수 seed의 95% percentile
bootstrap 신뢰구간을 낸다. 비교는 같은 seed끼리 차이를 내어 그 차이를 다시 표본추출한다.
정의되지 않은 값(None)은 평균에서 빼고 개수를 따로 적는다.
"""

from __future__ import annotations

import numpy as np

from manuscope.evaluate import MODEL_ORDER

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261201
CI_LEVEL = 0.95
METRICS = (
    "full_f1",
    "full_precision",
    "full_recall",
    "full_normal_fpr",
    "alerts_per_1000",
    "unscored_rate",
    "unscored_positives",
    "f1",
    "conditional_ap",
    "ap_coverage",
)
# 행 규칙은 보류 행이라 두 ERP에서 같다. 행은 ERP 무관 조건 하나로 센다.
CONDITIONS = (
    ("row", "clean"),
    ("month", "clean"),
    ("month", "contaminated"),
)
COMPARISONS = (
    ("M4", "M0"),
    ("M3", "M0"),
    ("M5", "M0"),
    ("M1", "M0"),
    ("M2", "M0"),
    ("M2", "M1"),
    ("M1", "B0"),
    ("M2", "B0"),
)
COMPARISON_METRICS = ("full_f1", "alerts_per_1000")
REPRESENTATIVE_RULE = (
    "주입률×평가 단위×ERP 조건마다 M0~M5 중 검증 seed 평균 full F1이 가장 큰 모델, "
    "같으면 평균 1000건당 경보가 낮은 모델, 그래도 같으면 M0, M1, M2, M3, M4, M5 순의 단순한 모델. "
    "B0는 고르지 않는다. 행은 ERP와 무관하다. 검증 종료 뒤 한 번만 정하고 시험 데이터로 바꾸지 않는다."
)
SUBTYPE_MODELS = ("M0_clean", "M0_contaminated", "M1", "M2")
STATES = ("normal", "error", "carry", "control")


def model_name(base: str, erp: str) -> str:
    return base if base in ("M1", "M2", "B0") else f"{base}_{erp}"


def condition_label(unit: str, erp: str) -> str:
    return "row" if unit == "row" else f"month_{erp}"


def rate_label(rate) -> str:
    return f"{int(rate[0])}pct"


def summarize(values) -> dict:
    defined = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    out = {
        "n": len(defined),
        "undefined": len(values) - len(defined),
        "mean": None,
        "std": None,
        "ci95": None,
        "min": None,
        "max": None,
    }
    if not defined:
        return out
    array = np.asarray(defined, dtype=float)
    out["mean"] = float(array.mean())
    out["std"] = float(array.std(ddof=1)) if len(array) > 1 else None
    out["ci95"] = bootstrap_ci(array)
    out["min"] = float(array.min())
    out["max"] = float(array.max())
    return out


def bootstrap_ci(values) -> list[float]:
    """seed 묶음을 복원추출한 평균의 percentile 구간. 같은 n이면 같은 추출표를 쓴다."""
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(array), size=(BOOTSTRAP_RESAMPLES, len(array)))
    means = array[indices].mean(axis=1)
    tail = (1.0 - CI_LEVEL) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return [float(low), float(high)]


def paired(left, right) -> dict:
    pairs = [
        (float(a), float(b))
        for a, b in zip(left, right)
        if a is not None and b is not None and np.isfinite(float(a)) and np.isfinite(float(b))
    ]
    diffs = [a - b for a, b in pairs]
    out = summarize(diffs)
    out["undefined"] = len(left) - len(pairs)
    out["wins"] = int(sum(1 for value in diffs if value > 1e-12))
    out["losses"] = int(sum(1 for value in diffs if value < -1e-12))
    out["ties"] = len(diffs) - out["wins"] - out["losses"]
    return out


def choose_representative(summary: dict, erp: str) -> dict:
    """seed 평균 지표로 대표 모델 하나를 고른다. 평균이 정의되지 않으면 맨 뒤로 보낸다."""
    ranked = []
    for order, base in enumerate(MODEL_ORDER):
        name = model_name(base, erp)
        f1 = summary[name]["full_f1"]["mean"]
        burden = summary[name]["alerts_per_1000"]["mean"]
        ranked.append((
            -(-1.0 if f1 is None else f1),
            float("inf") if burden is None else burden,
            order,
            name,
        ))
    ranked.sort()
    best = ranked[0]
    return {
        "model": best[3],
        "model_type": MODEL_ORDER[best[2]],
        "mean_full_f1": -best[0],
        "mean_alerts_per_1000": best[1],
        "ranking": [entry[3] for entry in ranked],
    }


def aggregate(runs: list[dict]) -> dict:
    """seed·주입률별 잠금 목록을 받아 주입률마다 집계한다."""
    rates = sorted({tuple(run["rate"]) for run in runs})
    out = {
        "statistics": {
            "unit": "independent_seed",
            "std": "sample_ddof_1",
            "ci": f"{int(CI_LEVEL * 100)}% percentile bootstrap of the seed mean",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "paired": "seed-matched differences are resampled",
            "undefined": "None values are excluded from the mean and counted separately",
        },
        "by_rate": {},
    }
    for rate in rates:
        chosen = sorted((run for run in runs if tuple(run["rate"]) == rate), key=lambda run: run["seed"])
        out["by_rate"][rate_label(rate)] = _aggregate_rate(chosen)
    return out


def _aggregate_rate(runs: list[dict]) -> dict:
    seeds = [int(run["seed"]) for run in runs]
    conditions = {}
    representatives = {}
    for unit, erp in CONDITIONS:
        label = condition_label(unit, erp)
        names = [model_name(base, erp) for base in (*MODEL_ORDER, "B0")]
        summary = {
            name: {
                metric: summarize([run["models"][unit][name].get(metric) for run in runs])
                for metric in METRICS
            }
            for name in names
        }
        comparisons = {}
        for left, right in COMPARISONS:
            key = f"{left}_vs_{right}"
            comparisons[key] = {
                metric: paired(
                    [run["models"][unit][model_name(left, erp)].get(metric) for run in runs],
                    [run["models"][unit][model_name(right, erp)].get(metric) for run in runs],
                )
                for metric in COMPARISON_METRICS
            }
        conditions[label] = {"summary": summary, "comparisons": comparisons}
        representatives[label] = choose_representative(summary, erp)
    return {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "conditions": conditions,
        "representative": representatives,
        "per_seed_selection": _selection_counts(runs),
        "per_seed": _per_seed(runs),
        "thresholds": _thresholds(runs),
        "subtype_recall": _subtypes(runs),
        "month_secondary": _secondary(runs),
        "month_from_rows": {
            name: {
                metric: summarize([run["models"]["month_from_rows"][name].get(metric) for run in runs])
                for metric in ("full_f1", "full_precision", "full_recall", "alerts_per_1000")
            }
            for name in ("M1", "M2")
        },
        "population": _population(runs),
        "mad_diagnostics": _mad(runs),
    }


def _selection_counts(runs: list[dict]) -> dict:
    out = {}
    for key in ("row", "month_clean", "month_contaminated"):
        counts = {}
        for run in runs:
            name = run["validation_selected"][key]["model"]
            counts[name] = counts.get(name, 0) + 1
        out[key] = dict(sorted(counts.items()))
    return out


def _per_seed(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        for unit, erp in CONDITIONS:
            for base in (*MODEL_ORDER, "B0"):
                name = model_name(base, erp)
                metrics = run["models"][unit][name]
                rows.append({
                    "seed": int(run["seed"]),
                    "condition": condition_label(unit, erp),
                    "model": name,
                    **{metric: metrics.get(metric) for metric in METRICS},
                    "full_denominator": metrics.get("full_denominator"),
                    "full_tp": metrics.get("full_tp"),
                    "full_fp": metrics.get("full_fp"),
                    "full_fn": metrics.get("full_fn"),
                })
    return rows


def _thresholds(runs: list[dict]) -> dict:
    per_seed = []
    boundary = {}
    for run in runs:
        entry = {"seed": int(run["seed"])}
        for unit in ("row", "month"):
            block = run["thresholds"][unit]
            entry[f"{unit}_mad"] = block["mad"]["threshold"]
            entry[f"{unit}_if_quantile"] = block["if"]["quantile"]
            entry[f"{unit}_if_threshold"] = block["if"]["threshold"]
            for kind in ("mad", "if"):
                key = f"{unit}_{kind}"
                boundary[key] = boundary.get(key, 0) + int(bool(block[kind]["boundary"]))
        per_seed.append(entry)
    return {"per_seed": per_seed, "boundary_selected_seeds": boundary}


def _subtypes(runs: list[dict]) -> dict:
    out = {}
    for unit in ("row", "month"):
        out[unit] = {}
        for name in SUBTYPE_MODELS:
            pooled = {}
            for run in runs:
                for subtype, bucket in run["subtype_recall"][unit][name].items():
                    entry = pooled.setdefault(subtype, {"hits": 0, "total": 0, "seed_recalls": []})
                    entry["hits"] += int(bucket["hits"])
                    entry["total"] += int(bucket["total"])
                    entry["seed_recalls"].append(bucket["recall"])
            out[unit][name] = {
                subtype: {
                    "hits": entry["hits"],
                    "total": entry["total"],
                    "pooled_recall": None if entry["total"] == 0 else entry["hits"] / entry["total"],
                    "seed_mean_recall": summarize(entry["seed_recalls"])["mean"],
                    "seeds_present": len(entry["seed_recalls"]),
                }
                for subtype, entry in sorted(pooled.items())
            }
    return out


def _secondary(runs: list[dict]) -> dict:
    names = [model_name(base, erp) for erp in ("clean", "contaminated") for base in MODEL_ORDER]
    names = list(dict.fromkeys([*names, "B0"]))
    restricted = {
        name: {
            metric: summarize([run["month_secondary"]["restricted"]["models"][name].get(metric) for run in runs])
            for metric in ("full_f1", "alerts_per_1000")
        }
        for name in names
    }
    burden = {
        name: {
            state: summarize([run["month_secondary"]["all_active"]["alerts_by_state"][name][state] for run in runs])
            for state in STATES
        }
        for name in names
    }
    counts = {
        state: summarize([run["month_secondary"]["all_active"]["state_counts"][state] for run in runs])
        for state in STATES
    }
    return {"restricted": restricted, "all_active_alerts_by_state": burden, "all_active_state_counts": counts}


def _population(runs: list[dict]) -> dict:
    keys = sorted(runs[0]["population"])
    return {key: summarize([run["population"][key] for run in runs]) for key in keys}


def _mad(runs: list[dict]) -> dict:
    out = {}
    for unit in ("row", "month"):
        drivers = {}
        types = {}
        for run in runs:
            block = run["mad_diagnostics"][unit]
            for key, value in block["alerts_by_driver"].items():
                drivers[key] = drivers.get(key, 0) + int(value)
            for key, value in block["normal_alerts_by_movement_type"].items():
                types[key] = types.get(key, 0) + int(value)
        out[unit] = {
            "coverage": summarize([run["mad_diagnostics"][unit]["coverage"] for run in runs]),
            "alerts_by_driver_total": dict(sorted(drivers.items())),
            "normal_alerts_by_movement_type_total": dict(sorted(types.items())),
        }
    return out
