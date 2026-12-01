"""동결 연구 결과(읽기 전용). 검증·최종 시험 manifest를 동결 태그의 blob hash와 대조한 뒤에만 표로 바꾼다.

실험을 다시 돌리는 기능은 없다. 수치는 manifest 원문 값이며 여기서 새로 계산하지 않는다(정렬·표 변환만 한다).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from manuscope_agent.qa_tools import HOLDOUT_CONTENT_HASH, HOLDOUT_MANIFEST, HOLDOUT_MANIFEST_BLOB, ToolCallRejected, load_research_manifest
from manuscope_agent.tools import HOLDOUT_FREEZE_TAG, HOLDOUT_RESULT_COMMIT, PORTFOLIO, blob_hash

VALIDATION_MANIFEST = PORTFOLIO / "experiments" / "full_validation" / "manifest.json"
VALIDATION_MANIFEST_BLOB = "897d0c148bc2be28eb5711c810203663c0419f44"
STAGES = {"validation": "검증(모델 선택용)", "holdout": "최종 시험(봉인, 1회)"}
RATES = {"1pct": "주입률 1%", "4pct": "주입률 4%"}
CONDITIONS = {"row": "행 단위", "month_clean": "월 단위 · 깨끗한 ERP", "month_contaminated": "월 단위 · 오염된 ERP"}
MODELS = {
    "M0": "규칙",
    "M1": "단독 ML(MAD)",
    "M2": "단독 ML(Isolation Forest)",
    "M3": "규칙 OR MAD",
    "M4": "규칙 OR IF",
    "M5": "규칙 OR (MAD AND IF)",
    "B0": "무작위 기준선",
}
NOTICES = (
    "모든 수치는 합성 자료 실험이다. 실제 공장 성능은 측정하지 않았다.",
    "신뢰구간은 독립 합성 seed 10개의 변동(평균의 95% 부트스트랩)이며 실제 현장 변동이 아니다.",
    "4% 월·오염 ERP의 M5−M0 차이는 신뢰구간이 0을 포함해 개선이 입증되지 않았다. 경보 부담은 크게 늘었다.",
    "이 화면은 동결 manifest를 읽기만 한다. 실험 재실행·최종 시험 재실행 기능은 없다.",
)


def load_manifests(validation_path: Path = VALIDATION_MANIFEST, holdout_path: Path = HOLDOUT_MANIFEST) -> dict:
    if blob_hash(validation_path) != VALIDATION_MANIFEST_BLOB:
        raise ToolCallRejected("검증 manifest가 동결 태그의 파일과 다르다. 연구 화면을 표시하지 않는다.")
    validation = json.loads(Path(validation_path).read_text(encoding="utf-8"))
    holdout = load_research_manifest(holdout_path)
    return {
        "validation": validation,
        "holdout": holdout,
        "integrity": {
            "freeze_tag": HOLDOUT_FREEZE_TAG,
            "result_commit": HOLDOUT_RESULT_COMMIT,
            "validation_blob": VALIDATION_MANIFEST_BLOB,
            "holdout_blob": HOLDOUT_MANIFEST_BLOB,
            "holdout_content_hash": HOLDOUT_CONTENT_HASH,
            "holdout_scored": holdout["holdout_scored"],
            "validation_runs": f"{validation['completed']}/{validation['total']}",
        },
    }


def base_model(name: str) -> str:
    return name.split("_")[0]


def model_table(manifest: dict, rate: str, condition: str) -> pd.DataFrame:
    block = manifest["aggregate"]["by_rate"][rate]["conditions"][condition]
    representative = block.get("representative") or manifest["representative"][rate][condition]["model"]
    rows = []
    for name, stats in block["summary"].items():
        f1 = stats["full_f1"]
        rows.append({
            "모델": base_model(name),
            "설명": MODELS.get(base_model(name), ""),
            "평균 F1": f1["mean"],
            "F1 표준편차": f1["std"],
            "CI 하한": f1["ci95"][0],
            "CI 상한": f1["ci95"][1],
            "정밀도": stats["full_precision"]["mean"],
            "재현율": stats["full_recall"]["mean"],
            "경보/1000건": stats["alerts_per_1000"]["mean"],
            "seed 수": f1["n"],
            "대표 모델": name == representative,
        })
    return pd.DataFrame(rows)


def comparison_table(manifest: dict, rate: str, condition: str) -> pd.DataFrame:
    block = manifest["aggregate"]["by_rate"][rate]["conditions"][condition]["comparisons"]
    rows = []
    for name, stats in block.items():
        f1 = stats["full_f1"]
        alerts = stats.get("alerts_per_1000", {})
        excludes_zero = f1["ci95"][0] > 0 or f1["ci95"][1] < 0
        rows.append({
            "비교": name.replace("_vs_", " − "),
            "F1 차이 평균": f1["mean"],
            "CI 하한": f1["ci95"][0],
            "CI 상한": f1["ci95"][1],
            "승/무/패": f"{f1['wins']}/{f1['ties']}/{f1['losses']}",
            "경보 차이/1000건": alerts.get("mean"),
            "판단": "0 미포함(차이 있음)" if excludes_zero else "0 포함(입증 안 됨)",
        })
    return pd.DataFrame(rows)


def stage_frame(manifests: dict, rate: str, condition: str) -> pd.DataFrame:
    frames = []
    for stage in ("validation", "holdout"):
        frame = model_table(manifests[stage], rate, condition)
        frame.insert(0, "단계", STAGES[stage])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
