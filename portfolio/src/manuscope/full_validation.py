"""본 규모 학습·검증 실행기. seed·주입률마다 독립 잠금을 쓰고 중단되면 같은 정체성으로만 재개한다.

시험 구간은 단계 뷰가 거절한다. 이 모듈에는 시험 실행 경로가 없다. 04C-3 모델·특징·후보·선택
기준은 evaluate.run_validation을 그대로 부른다. 결과에는 합성 집계와 임계값만 남기고 원장이나
개별 정답 행은 쓰지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from manuscope import aggregate as agg
from manuscope.evaluate import (
    IF_QUANTILES,
    MAD_CANDIDATES,
    MODEL_ORDER,
    MONTH_POPULATION_RULE,
    SELECTION_RULE,
    run_validation,
)
from manuscope.features import MAD_MONTH_FEATURES, MAD_ROW_FEATURES, MONTH_FEATURES, ROW_FEATURES
from manuscope.lock import (
    ALLOWED_UNTRACKED,
    LOCKED_SOURCES,
    ROOT,
    SOURCE_TREE,
    content_hash,
    environment,
    git,
    head_commit,
    read_lock,
    working_status,
    write_lock,
)
from manuscope.phase import PHASE_END, phase_view
from manuscope.synth.benchmark_config import BENCH_FULL, BENCH_SEEDS, STEP3_SHA, BenchmarkConfig
from manuscope.synth.scenario import build_scenario

RUNNER_SOURCES = (
    "portfolio/src/manuscope/aggregate.py",
    "portfolio/src/manuscope/full_validation.py",
)
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "experiments" / "full_validation"
LOCK_VERSION = 1
# 시드별 임계값이 바뀌므로 settings 중 아래 키는 고정 설정 비교에서 뺀다.
SEED_DEPENDENT_SETTINGS = frozenset({
    "row_train_scored",
    "month_train_scored",
    "row_mad_threshold",
    "month_mad_threshold",
    "row_if_quantile",
    "month_if_quantile",
})
IDENTITY_KEYS = ("source_commit", "source_tree", "source_files", "environment", "plan_hash", "step3_sha")
FORBIDDEN_KEYS = frozenset({
    "movement_rows", "observations", "observation_truth", "source_truth",
    "item_month_truth", "stock_rows_clean", "stock_rows_contaminated", "test",
})


@dataclass(frozen=True)
class Plan:
    config: BenchmarkConfig
    seeds: tuple[int, ...]
    rates: tuple[tuple[int, int], ...]

    def runs(self) -> list[tuple[int, tuple[int, int]]]:
        return [(seed, rate) for seed in self.seeds for rate in self.rates]

    def describe(self) -> dict:
        return {
            "config": self.config.name,
            "n_items": self.config.n_items,
            "n_sites": self.config.n_sites,
            "seeds": list(self.seeds),
            "rates": [list(rate) for rate in self.rates],
            "phase": "validation",
            "phase_end": PHASE_END["validation"].isoformat(),
            "model_order": list(MODEL_ORDER),
            "mad_candidates": list(MAD_CANDIDATES),
            "if_quantiles": list(IF_QUANTILES),
            "row_features": list(ROW_FEATURES),
            "month_features": list(MONTH_FEATURES),
            "mad_row_features": list(MAD_ROW_FEATURES),
            "mad_month_features": list(MAD_MONTH_FEATURES),
            "selection_rule": SELECTION_RULE,
            "month_population_rule": MONTH_POPULATION_RULE,
            "representative_rule": agg.REPRESENTATIVE_RULE,
            "comparisons": [list(pair) for pair in agg.COMPARISONS],
            "comparison_metrics": list(agg.COMPARISON_METRICS),
            "bootstrap_resamples": agg.BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": agg.BOOTSTRAP_SEED,
            "ci_level": agg.CI_LEVEL,
        }

    def plan_hash(self) -> str:
        text = json.dumps(self.describe(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


FULL_PLAN = Plan(BENCH_FULL, BENCH_SEEDS, ((1, 100), (4, 100)))


def run_key(seed: int, rate) -> str:
    return f"seed{int(seed)}_rate{int(rate[0])}"


def output_prefix(out_dir: Path) -> str | None:
    try:
        return Path(out_dir).resolve().relative_to(ROOT).as_posix().rstrip("/") + "/"
    except ValueError:
        return None


def require_clean_for_run(out_dir: Path) -> dict:
    """추적 파일이 커밋과 같아야 한다. 비추적은 허용 목록과 이 실행의 결과 폴더만 허용한다."""
    dirty, ignored = working_status()
    prefix = output_prefix(out_dir)
    blocking = []
    for line in dirty:
        path = line[3:].strip().strip('"')
        if line.startswith("??") and prefix is not None and path.startswith(prefix):
            continue
        blocking.append(line)
    if blocking:
        raise RuntimeError("커밋되지 않은 변경이 있어 본 검증을 실행하지 않는다: " + "; ".join(blocking))
    return source_identity(ignored)


def source_identity(ignored=()) -> dict:
    commit = head_commit()
    return {
        "source_commit": commit,
        "source_tree": git("rev-parse", f"{commit}:{SOURCE_TREE}"),
        "source_files": {path: git("hash-object", str(ROOT / path)) for path in (*LOCKED_SOURCES, *RUNNER_SOURCES)},
        "environment": environment(),
        "untracked_ignored": list(ignored),
    }


def header_for(plan: Plan, identity: dict) -> dict:
    return {
        "lock_version": LOCK_VERSION,
        "plan": plan.describe(),
        "plan_hash": plan.plan_hash(),
        "step3_sha": STEP3_SHA,
        "source_commit": identity["source_commit"],
        "source_tree": identity["source_tree"],
        "source_files": identity["source_files"],
        "environment": identity["environment"],
    }


def run_plan(plan: Plan = FULL_PLAN, out_dir: Path = OUTPUT_DIR, *, identity: dict | None = None, log=print) -> dict:
    """끝난 잠금은 확인 후 건너뛰고, 남은 실행만 한다. 실패하면 기록하고 멈춘다."""
    out_dir = Path(out_dir)
    identity = identity if identity is not None else require_clean_for_run(out_dir)
    header = header_for(plan, identity)
    progress = _open_progress(out_dir, header, plan)
    keys = [run_key(seed, rate) for seed, rate in plan.runs()]
    total = len(keys)
    started = time.perf_counter()
    for index, (seed, rate) in enumerate(plan.runs(), start=1):
        key = run_key(seed, rate)
        path = run_path(out_dir, key)
        entry = progress["runs"][key]
        if path.exists():
            stored = verify_run_lock(path, header, seed, rate)
            if entry["status"] != "completed":
                entry["attempts"].append({"status": "adopted_existing_lock", "at": _now()})
            _complete(entry, stored)
            _save_progress(out_dir, progress)
            log(f"[{_done(progress)}/{total}] {key} 이미 완료된 잠금 확인, 건너뜀")
            continue
        if entry["status"] == "running":
            entry["attempts"][-1].update({"status": "interrupted", "finished_at": _now()})
        attempt = {"status": "running", "started_at": _now()}
        entry["attempts"].append(attempt)
        entry["status"] = "running"
        _save_progress(out_dir, progress)
        log(f"[{index}/{total}] {key} 시작")
        tick = time.perf_counter()
        try:
            lock = run_one(plan, seed, rate, header, identity)
            write_lock(lock, path)
            stored = verify_run_lock(path, header, seed, rate)
        except BaseException as error:
            attempt.update({
                "status": "failed" if isinstance(error, Exception) else "interrupted",
                "finished_at": _now(),
                "seconds": round(time.perf_counter() - tick, 3),
                "error": f"{type(error).__name__}: {error}",
                "traceback_tail": traceback.format_exc().splitlines()[-6:],
            })
            entry["status"] = attempt["status"]
            _save_progress(out_dir, progress)
            log(f"[{_done(progress)}/{total}] {key} {attempt['status']}: {attempt['error']}")
            raise
        attempt.update({"status": "completed", "finished_at": _now(), "seconds": stored["elapsed_seconds"]})
        _complete(entry, stored)
        _save_progress(out_dir, progress)
        spent = time.perf_counter() - started
        log(
            f"[{_done(progress)}/{total}] {key} 완료 {stored['elapsed_seconds']:.1f}s, "
            f"누적 {spent:.1f}s, data_hash {stored['data_hash'][:12]}"
        )
    if _done(progress) != total:
        raise RuntimeError("완료되지 않은 실행이 있어 종합 잠금을 만들지 않는다.")
    manifest = finalize(plan, out_dir, header, progress)
    return {"progress": progress, "manifest": manifest}


def run_one(plan: Plan, seed: int, rate, header: dict, identity: dict) -> dict:
    """한 seed·주입률의 학습·검증. 시험 점수는 0이어야 한다."""
    started = time.perf_counter()
    scenario = build_scenario(plan.config, int(seed), int(rate[0]), int(rate[1]), header["source_commit"])
    built = time.perf_counter() - started
    view = phase_view(scenario, "validation")
    report = run_validation(view, seed=int(seed))
    if report.get("test_scores") != 0 or report.get("phase") != "validation":
        raise RuntimeError("검증 보고에 시험 점수가 있거나 단계가 검증이 아니다.")
    if report["data_hash"] != scenario.manifest["data_hash"]:
        raise RuntimeError("검증 뷰의 data_hash가 시나리오와 다르다.")
    lock = dict(report)
    lock.update({
        "full_lock_version": LOCK_VERSION,
        "run_key": run_key(seed, rate),
        "plan_hash": header["plan_hash"],
        "step3_sha": header["step3_sha"],
        "source_commit": header["source_commit"],
        "source_tree": header["source_tree"],
        "source_files": header["source_files"],
        "untracked_ignored": identity.get("untracked_ignored", []),
        "fixed_settings_hash": fixed_settings_hash(report["settings"]),
        "injected": {
            "rows": int(scenario.manifest["injected_rows"]),
            "error_events": int(scenario.manifest["error_events"]),
            "by_split": scenario.manifest["counts_by_split"],
        },
        "scenario_seconds": round(built, 3),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    })
    leaked = FORBIDDEN_KEYS & set(lock)
    if leaked:
        raise RuntimeError("잠금에 원장 또는 개별 정답 항목이 들어갔다: " + ", ".join(sorted(leaked)))
    return lock


def fixed_settings_hash(settings: dict) -> str:
    fixed = {key: value for key, value in settings.items() if key not in SEED_DEPENDENT_SETTINGS}
    text = json.dumps(fixed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_run_lock(path: Path, header: dict, seed: int, rate) -> dict:
    stored = read_lock(path)
    if "content_hash" not in stored:
        raise RuntimeError(f"seed 잠금에 봉인이 없다: {path.name}")
    for key in IDENTITY_KEYS:
        if stored.get(key) != header[key]:
            raise RuntimeError(f"seed 잠금의 {key}가 이번 실행 정체성과 다르다: {path.name}")
    if stored.get("seed") != int(seed) or stored.get("rate") != [int(rate[0]), int(rate[1])]:
        raise RuntimeError(f"seed 잠금의 seed 또는 주입률이 다르다: {path.name}")
    if stored.get("test_scores") != 0 or stored.get("phase") != "validation":
        raise RuntimeError(f"seed 잠금에 시험 점수가 있거나 검증 단계가 아니다: {path.name}")
    if stored.get("config") != header["plan"]["config"]:
        raise RuntimeError(f"seed 잠금의 벤치마크 설정이 다르다: {path.name}")
    return stored


def finalize(plan: Plan, out_dir: Path, header: dict, progress: dict) -> dict:
    """20개 잠금을 다시 확인하고 고정 설정이 모두 같을 때만 종합 잠금을 봉인한다."""
    runs = []
    for seed, rate in plan.runs():
        runs.append(verify_run_lock(run_path(out_dir, run_key(seed, rate)), header, seed, rate))
    fixed = {run["fixed_settings_hash"] for run in runs}
    if len(fixed) != 1:
        raise RuntimeError("seed마다 고정 설정이 달라 종합 잠금을 만들지 않는다.")
    hashes = {}
    for run in runs:
        hashes.setdefault((run["seed"], tuple(run["rate"])), run["data_hash"])
    if len(set(hashes.values())) != len(runs):
        raise RuntimeError("서로 다른 seed·주입률의 data_hash가 겹친다.")
    summary = agg.aggregate(runs)
    attempts = [attempt for entry in progress["runs"].values() for attempt in entry["attempts"]]
    manifest = {
        **header,
        "phase": "validation",
        "runs": [
            {
                "run_key": run["run_key"],
                "seed": run["seed"],
                "rate": run["rate"],
                "data_hash": run["data_hash"],
                "content_hash": run["content_hash"],
                "config_hash": run["config_hash"],
                "fixed_settings_hash": run["fixed_settings_hash"],
                "thresholds": {
                    unit: {kind: run["thresholds"][unit][kind]["threshold"] for kind in ("mad", "if")}
                    for unit in ("row", "month")
                },
                "if_quantiles": {unit: run["thresholds"][unit]["if"]["quantile"] for unit in ("row", "month")},
                "validation_selected": {
                    key: value["model"] for key, value in run["validation_selected"].items()
                },
                "seconds": run["elapsed_seconds"],
            }
            for run in runs
        ],
        "completed": len(runs),
        "total": len(plan.runs()),
        "fixed_settings_hash": fixed.pop(),
        "attempts": {
            "total": len(attempts),
            "failed": sum(1 for attempt in attempts if attempt["status"] == "failed"),
            "interrupted": sum(1 for attempt in attempts if attempt["status"] == "interrupted"),
        },
        "run_seconds_total": round(sum(run["elapsed_seconds"] for run in runs), 3),
        "aggregate": summary,
        "representative": {
            label: block["representative"] for label, block in summary["by_rate"].items()
        },
        "representative_rule": agg.REPRESENTATIVE_RULE,
        "threshold_policy": (
            "시험에서는 각 seed·주입률 잠금의 수치 임계값을 그대로 쓴다. 서로 다른 점수 척도의 임계값을 평균하지 않는다. "
            "고정 대표 모델 유형은 모든 시험 seed에 같게 적용하고, 개별 seed 선택 정책은 보조 성능으로 분리한다. "
            "일반화된 단일 운영 임계값을 검증했다고 주장하지 않는다."
        ),
        "test_scores": 0,
    }
    path = out_dir / "manifest.json"
    if path.exists():
        stored = read_lock(path)
        if stored.get("content_hash") != content_hash(manifest):
            raise RuntimeError("이미 봉인된 종합 잠금과 다시 계산한 결과가 다르다.")
        return stored
    write_lock(manifest, path)
    return read_lock(path)


def run_path(out_dir: Path, key: str) -> Path:
    return Path(out_dir) / "runs" / f"{key}.json"


def _open_progress(out_dir: Path, header: dict, plan: Plan) -> dict:
    path = Path(out_dir) / "progress.json"
    if path.exists():
        progress = json.loads(path.read_text(encoding="utf-8"))
        for key in (*IDENTITY_KEYS, "plan"):
            if progress["header"].get(key) != header[key]:
                raise RuntimeError(f"진행 기록의 {key}가 현재 실행과 달라 재개하지 않는다.")
        expected = [run_key(seed, rate) for seed, rate in plan.runs()]
        if list(progress["runs"]) != expected:
            raise RuntimeError("진행 기록의 실행 목록이 계획과 다르다.")
        progress["resumes"] = int(progress.get("resumes", 0)) + 1
        return progress
    progress = {
        "header": header,
        "created_at": _now(),
        "resumes": 0,
        "total": len(plan.runs()),
        "runs": {
            run_key(seed, rate): {"seed": seed, "rate": list(rate), "status": "pending", "attempts": []}
            for seed, rate in plan.runs()
        },
    }
    _save_progress(out_dir, progress)
    return progress


def _save_progress(out_dir: Path, progress: dict) -> None:
    path = Path(out_dir) / "progress.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    progress["completed"] = _done(progress)
    progress["updated_at"] = _now()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _complete(entry: dict, stored: dict) -> None:
    entry.update({
        "status": "completed",
        "content_hash": stored["content_hash"],
        "data_hash": stored["data_hash"],
        "seconds": stored["elapsed_seconds"],
    })


def _done(progress: dict) -> int:
    return sum(1 for entry in progress["runs"].values() if entry["status"] == "completed")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def verify_extended_source(stored: dict) -> list[str]:
    """잠금 소스 커밋의 portfolio/src 파일이 지금도 그대로이고 새 파일만 더해졌는지 본다."""
    commit = stored.get("source_commit", "")
    if not commit:
        raise RuntimeError("잠금에 소스 커밋이 없다.")
    git("merge-base", "--is-ancestor", commit, "HEAD")
    if git("rev-parse", f"{commit}:{SOURCE_TREE}") != stored.get("source_tree"):
        raise RuntimeError("잠금의 소스 트리가 그 커밋과 다르다.")
    old = _tree(commit)
    new = _tree("HEAD")
    changed = sorted(path for path, blob in old.items() if new.get(path) != blob)
    if changed:
        raise RuntimeError("잠금 소스의 파일이 바뀌었다: " + ", ".join(changed))
    current = {path: git("hash-object", str(ROOT / path)) for path in LOCKED_SOURCES}
    if current != stored.get("source_files"):
        raise RuntimeError("핵심 소스 파일 hash가 잠금과 다르다.")
    return sorted(path for path in new if path not in old)


def _tree(revision: str) -> dict[str, str]:
    listing = git("ls-tree", "-r", f"{revision}:{SOURCE_TREE}")
    out = {}
    for line in listing.splitlines():
        meta, path = line.split("\t", 1)
        out[path] = meta.split()[2]
    return out


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="본 규모 학습·검증(시험 구간 미실행).")
    parser.add_argument("--status", action="store_true", help="진행 기록만 출력한다.")
    args = parser.parse_args(argv)
    if args.status:
        path = OUTPUT_DIR / "progress.json"
        if not path.exists():
            print("진행 기록 없음")
            return 0
        progress = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps({key: entry["status"] for key, entry in progress["runs"].items()}, indent=2))
        return 0
    started = time.perf_counter()
    result = run_plan(FULL_PLAN, OUTPUT_DIR)
    manifest = result["manifest"]
    print(json.dumps({
        "source_commit": manifest["source_commit"],
        "completed": manifest["completed"],
        "total": manifest["total"],
        "content_hash": manifest["content_hash"],
        "wall_seconds": round(time.perf_counter() - started, 3),
        "representative": manifest["representative"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
