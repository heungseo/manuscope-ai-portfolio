"""검증 잠금의 소스·환경·데이터 동일성.

잠금은 실행한 소스 커밋과 핵심 파일 blob hash를 남긴다. 결과만 더한 다음 커밋에서도
그 파일과 portfolio/src 트리가 같으면 통과한다. 결과 파일은 자기 커밋을 가리키지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE_TREE = "portfolio/src"
LOCKED_SOURCES = (
    "portfolio/pyproject.toml",
    "portfolio/requirements.txt",
    "portfolio/src/manuscope/__init__.py",
    "portfolio/src/manuscope/schema.py",
    "portfolio/src/manuscope/reconcile.py",
    "portfolio/src/manuscope/generator.py",
    "portfolio/src/manuscope/month_slice.py",
    "portfolio/src/manuscope/metrics.py",
    "portfolio/src/manuscope/detect.py",
    "portfolio/src/manuscope/features.py",
    "portfolio/src/manuscope/phase.py",
    "portfolio/src/manuscope/evaluate.py",
    "portfolio/src/manuscope/lock.py",
    "portfolio/src/manuscope/synth/__init__.py",
    "portfolio/src/manuscope/synth/benchmark_config.py",
    "portfolio/src/manuscope/synth/book.py",
    "portfolio/src/manuscope/synth/config.py",
    "portfolio/src/manuscope/synth/experiment.py",
    "portfolio/src/manuscope/synth/inject.py",
    "portfolio/src/manuscope/synth/scenario.py",
    "portfolio/src/manuscope/synth/stochastic.py",
)
# Google Drive가 저장소 밖 작업 폴더에 만드는 비추적 설정 파일. 코드가 지우지 않고 기록만 한다.
ALLOWED_UNTRACKED = ("desktop.ini", "src/desktop.ini")
VOLATILE = frozenset({"elapsed_seconds", "run_head", "content_hash", "untracked_ignored"})


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def head_commit() -> str:
    return git("rev-parse", "HEAD")


def working_status() -> tuple[list[str], list[str]]:
    """추적 파일 변경과 허용 밖 비추적 파일, 허용된 비추적 파일을 나눈다."""
    lines = git("status", "--porcelain", "--untracked-files=all").splitlines()
    dirty = []
    ignored = []
    for line in lines:
        code, path = line[:2], line[3:].strip().strip('"')
        if code == "??":
            if path in ALLOWED_UNTRACKED:
                ignored.append(path)
            else:
                dirty.append(line)
        else:
            dirty.append(line)
    return dirty, ignored


def require_clean_source() -> dict:
    """추적 파일이 커밋과 같을 때만 실행 정체성을 돌려준다."""
    dirty, ignored = working_status()
    if dirty:
        raise RuntimeError("커밋되지 않은 변경이 있어 검증 잠금을 만들지 않는다: " + "; ".join(dirty))
    commit = head_commit()
    return {
        "source_commit": commit,
        "source_tree": git("rev-parse", f"{commit}:{SOURCE_TREE}"),
        "source_files": current_file_hashes(),
        "untracked_ignored": ignored,
    }


def current_file_hashes() -> dict[str, str]:
    return {path: git("hash-object", str(ROOT / path)) for path in LOCKED_SOURCES}


def environment() -> dict:
    import numpy
    import pandas
    import sklearn

    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pandas.__version__,
        "numpy": numpy.__version__,
    }


def content_hash(payload: dict) -> str:
    fixed = {key: value for key, value in payload.items() if key not in VOLATILE}
    text = json.dumps(fixed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_hash(settings: dict) -> str:
    text = json.dumps(settings, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seal(report: dict) -> dict:
    sealed = dict(report)
    sealed["content_hash"] = content_hash(sealed)
    return sealed


def write_lock(report: dict, path: Path) -> None:
    if path.exists():
        raise RuntimeError("잠긴 검증 설정을 덮어쓰지 않는다.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(seal(report), ensure_ascii=False, indent=2), encoding="utf-8")


def read_lock(path: Path) -> dict:
    stored = json.loads(path.read_text(encoding="utf-8"))
    if "content_hash" in stored and stored["content_hash"] != content_hash(stored):
        raise RuntimeError("잠금 파일이 기록 후 수정되었다.")
    return stored


def assert_lock_matches(path: Path, report: dict) -> None:
    """실행시간과 실행 시점 HEAD를 뺀 모든 고정 항목을 비교한다."""
    stored = read_lock(path)
    if stored.get("test_scores") != 0:
        raise RuntimeError("잠금에 시험 점수가 있다.")
    left = {key: value for key, value in stored.items() if key not in VOLATILE}
    right = {key: value for key, value in report.items() if key not in VOLATILE}
    for key in sorted(set(left) | set(right)):
        if key == "source_commit":
            continue
        if left.get(key) != right.get(key):
            raise RuntimeError(f"잠금 항목이 다르다: {key}")


def verify_source(stored: dict) -> None:
    """현재 소스가 잠금을 만든 소스와 같은지 본다. 결과만 더한 후속 커밋도 허용한다."""
    commit = stored.get("source_commit", "")
    if not commit:
        raise RuntimeError("잠금에 소스 커밋이 없다.")
    try:
        git("merge-base", "--is-ancestor", commit, "HEAD")
    except subprocess.CalledProcessError as error:
        raise RuntimeError("잠금의 소스 커밋이 현재 이력에 없다.") from error
    if git("rev-parse", f"HEAD:{SOURCE_TREE}") != stored.get("source_tree"):
        raise RuntimeError("portfolio/src 트리가 잠금과 다르다.")
    if git("rev-parse", f"{commit}:{SOURCE_TREE}") != stored.get("source_tree"):
        raise RuntimeError("잠금의 소스 트리가 그 커밋과 다르다.")
    if current_file_hashes() != stored.get("source_files"):
        raise RuntimeError("핵심 소스 파일 hash가 잠금과 다르다.")
    if environment() != stored.get("environment"):
        raise RuntimeError("실행 환경이 잠금과 다르다.")


def assert_ready_for_test(path: Path, *, seed: int, rate: list[int], data_hash: str, settings_hash: str) -> dict:
    """시험 실행 전 확인. 하나라도 다르면 시험을 거부한다. 이 단계에서는 시험을 실행하지 않는다."""
    stored = read_lock(path)
    if stored.get("test_scores") != 0:
        raise RuntimeError("잠금에 시험 점수가 있다.")
    verify_source(stored)
    if stored.get("seed") != seed or stored.get("rate") != list(rate):
        raise RuntimeError("잠금과 seed 또는 주입률이 다르다.")
    if stored.get("data_hash") != data_hash:
        raise RuntimeError("잠금과 데이터 hash가 다르다.")
    if stored.get("config_hash") != settings_hash:
        raise RuntimeError("잠금과 설정 hash가 다르다.")
    return stored
