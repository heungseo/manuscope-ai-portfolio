"""동결된 STEP 3 검증·수불 도구와 04C-3 탐지 클래스의 호출 어댑터.

도구 파일의 git blob hash가 04D 검증 종합 잠금에 기록된 값과 같을 때만 호출한다.
도구를 고치거나 감싸서 판정을 바꾸지 않고, 입력은 복사본만 넘긴다.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from datetime import date
from pathlib import Path
from typing import Mapping

import pandas as pd

from manuscope.schema import REQUIRED_TABLES, Period, ValidationResult
from manuscope.synth.config import STEP3_SHA

# manuscope 패키지가 같은 이름의 함수를 내보내므로 모듈 객체를 직접 가져온다.
schema = importlib.import_module("manuscope.schema")
reconcile = importlib.import_module("manuscope.reconcile")
detect = importlib.import_module("manuscope.detect")

PORTFOLIO = Path(__file__).resolve().parents[2]
RESEARCH_MANIFEST = PORTFOLIO / "experiments" / "full_validation" / "manifest.json"
HOLDOUT_RESULT_COMMIT = "73c61435fbb01c9ea88155502c5ae1a07bb44dc0"
HOLDOUT_FREEZE_TAG = "step4-holdout-freeze"
FROZEN_TOOLS = {
    "manuscope.schema.validate": (schema, "portfolio/src/manuscope/schema.py"),
    "manuscope.reconcile.reconcile": (reconcile, "portfolio/src/manuscope/reconcile.py"),
    "manuscope.detect": (detect, "portfolio/src/manuscope/detect.py"),
}


class FrozenEngineMismatch(RuntimeError):
    pass


def blob_hash(path: Path) -> str:
    """git이 LF로 저장한 텍스트 파일의 blob hash. 작업 폴더의 CRLF는 LF로 본다."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def engine_identity(manifest_path: Path = RESEARCH_MANIFEST) -> dict:
    recorded = json.loads(manifest_path.read_text(encoding="utf-8")).get("source_files", {})
    tools = {}
    for name, (module, repo_path) in FROZEN_TOOLS.items():
        current = blob_hash(Path(module.__file__))
        tools[name] = {"path": repo_path, "blob": current, "research_blob": recorded.get(repo_path)}
    return {
        "step3_freeze": STEP3_SHA,
        "holdout_freeze_tag": HOLDOUT_FREEZE_TAG,
        "holdout_result_commit": HOLDOUT_RESULT_COMMIT,
        "tools": tools,
        "matches_research_lock": all(entry["blob"] == entry["research_blob"] for entry in tools.values()),
    }


def require_frozen_engine(manifest_path: Path = RESEARCH_MANIFEST) -> dict:
    identity = engine_identity(manifest_path)
    if not identity["matches_research_lock"]:
        changed = [name for name, entry in identity["tools"].items() if entry["blob"] != entry["research_blob"]]
        raise FrozenEngineMismatch("동결 도구가 04D 잠금 기록과 다르다: " + ", ".join(changed))
    return identity


def run_validate(tables: Mapping[str, pd.DataFrame], *, period: Period, as_of: date | None) -> ValidationResult:
    data = {name: tables[name].copy(deep=True) for name in REQUIRED_TABLES if name in tables}
    if as_of is None:
        return schema.validate(data, period=period)
    return schema.validate(data, period=period, as_of=as_of)


def run_reconcile(validation: ValidationResult) -> pd.DataFrame:
    return reconcile.reconcile(validation)


def mad_detector(group_column: str):
    return detect.MadDetector(group_column=group_column)


def isolation_forest(seed: int):
    return detect.IsolationForestDetector(seed=seed)
