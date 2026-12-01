"""대시보드 세션: 합성 데모 실행 폴더 하나와 그 위의 결정·재검증·질의.

세션 폴더 구조는 CLI 데모와 같다(inputs/, demo_manifest.json, audit.sqlite, passN.json/md). 결정과 재검증은
기존 ReviewAgent.decide/resume만 부르고, 입력 원본은 바꾸지 않는다. 같은 제출을 두 번 처리하지 않도록 제출
번호(nonce)를 기록하고(기록·거부까지 간 제출만 중복으로 본다), 세션마다 파일 잠금으로 동시 처리를 막는다.
로컬 데모용 보호이며 인증·권한 관리가 아니다.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from pathlib import Path

from manuscope_agent.audit import AuditStore
from manuscope_agent.cli import run_demo
from manuscope_agent.demo_data import DEMO_SEED, build_demo
from manuscope_agent.orchestrator import DecisionRefused, ReviewAgent, SystemClock
from manuscope_agent.qa import QALog, QueryAgent, contains_sensitive
from manuscope_agent.qa_context import ContextError, RunContext, load_context
from manuscope_agent.report import write_report
from manuscope_agent.tables import load_tables, save_tables

PORTFOLIO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PORTFOLIO.parent / "out" / "dashboard_sessions"
ROOT_ENV = "MANUSCOPE_DASHBOARD_ROOT"
SESSION_FILE = "session.json"
SUBMISSIONS_FILE = "ui_submissions.jsonl"
LOCK_STALE_SECONDS = 120
SENSITIVE_DECISION = ("담당자 이름이나 결정 근거에 비밀번호·키·토큰·연락처·계좌 같은 민감 정보로 보이는 내용이 있어 기록하지 않았다. "
                      "원문은 저장하지 않았다. 합성 데모 정보만 적는다.")
SENSITIVE_NOTICE = (
    "민감정보 판별은 완전하지 않다. 실제 회사명·거래처명·원장·계정·개인정보·비밀은 질문·담당자 이름·근거에 적지 않는다. "
    "의심 입력으로 거부한 내용은 원문을 저장하지 않는다(시각·유형·거부 사유만 남김)."
)
INPUT_CHANGED = (
    "입력 원본 파일이 이 세션을 만들 때와 다르다. 결정·재검증은 막히거나 거부될 수 있다. "
    "원본을 되돌리거나 새 데모 세션을 만든다. 차단 정책은 완화하지 않는다."
)
KINDS = {
    "interactive": "새 데모 세션(담당자가 직접 결정)",
    "scripted": "예시 실행(결정은 데모 스크립트 대행 완료본)",
}


class DashboardRefused(RuntimeError):
    """화면에서 막은 요청. 감사 로그의 거부 기록과 별개로 사용자에게 사유를 보여 준다."""


class Busy(DashboardRefused):
    pass


def explain_load_error(error: Exception) -> str:
    """내부 예외를 화면용 한국어 안내로 바꾼다. 차단 정책은 그대로다."""
    text = str(error)
    if isinstance(error, ContextError) or "보고서" in text or "입력" in text or "감사" in text:
        if "입력" in text and ("hash" in text or "매니페스트" in text or "바뀐 입력" in text):
            return ("입력 자료가 보고서 작성 때와 달라 이 실행을 열지 않았다. "
                    "원본을 바꾸지 않은 세션만 사용한다. 새 데모 세션을 만든다.")
        if "보고서 hash" in text or "바뀐 보고서" in text or ("보고서" in text and "hash" in text):
            return ("보고서 내용이 감사 로그 기록과 맞지 않아 이 실행을 열지 않았다. "
                    "파일을 직접 고친 뒤에는 표시하지 않는다. 새 데모 세션을 만든다.")
        if "실행 차수" in text or "없는 실행" in text or "실행 기록" in text:
            return "선택한 실행·차수 기록이 없거나 서로 맞지 않아 열지 않았다. 세션 목록에서 다른 차수를 고른다."
        if "보고서 파일" in text:
            return "보고서 파일이 없어 이 실행을 열지 않았다. 세션이 완전한지 확인하거나 새 세션을 만든다."
        return f"실행 자료를 신뢰할 수 없어 열지 않았다. {text}"
    return f"실행을 열지 못했다. {text}"


def sessions_root() -> Path:
    return Path(os.environ.get(ROOT_ENV) or DEFAULT_ROOT)


def now_text() -> str:
    return SystemClock().now()


@contextmanager
def file_lock(path: Path, message: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        try:
            handle = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            age = time.time() - path.stat().st_mtime if path.exists() else 0
            if attempt == 0 and age > LOCK_STALE_SECONDS:
                path.unlink(missing_ok=True)
                continue
            raise Busy(message) from None
    try:
        os.write(handle, now_text().encode("utf-8"))
        os.close(handle)
        yield
    finally:
        path.unlink(missing_ok=True)


def create_session(kind: str = "interactive", *, root: Path | None = None) -> "Session":
    """새 합성 데모 세션. 세션마다 독립 폴더·감사 DB를 쓴다. 연구 seed나 시험 자료에는 접근하지 않는다."""
    if kind not in KINDS:
        raise DashboardRefused(f"알 수 없는 세션 종류다: {kind}")
    root = Path(root or sessions_root())
    with file_lock(root / ".create.lock", "다른 세션을 만드는 중이다. 잠시 뒤 목록을 새로 고친다."):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        session_id = f"S{stamp}-{secrets.token_hex(3)}"
        folder = root / session_id
        folder.mkdir(parents=True, exist_ok=False)
        if kind == "scripted":
            with redirect_stdout(StringIO()):
                code = run_demo(folder)
            if code != 0:
                raise DashboardRefused("예시 실행의 재현 확인이 일치하지 않았다.")
        else:
            tables, manifest = build_demo(DEMO_SEED)
            data_dir = folder / "inputs"
            save_tables(tables, data_dir)
            (folder / "demo_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            store = AuditStore(folder / "audit.sqlite")
            try:
                report = ReviewAgent(store, clock=SystemClock()).start(load_tables(data_dir), input_ref=str(data_dir), data_manifest=manifest)
                write_report(report, folder, "pass1")
            finally:
                store.close()
        context = load_context(folder)
        meta = {
            "session_id": session_id,
            "kind": kind,
            "label": KINDS[kind],
            "created_at": now_text(),
            "seed": DEMO_SEED,
            "run_id": context.run_id,
            "synthetic_only": context.synthetic_only,
            "input_hashes": input_file_hashes(folder),
        }
        (folder / SESSION_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return Session(folder)


def list_sessions(root: Path | None = None) -> list[dict]:
    root = Path(root or sessions_root())
    if not root.exists():
        return []
    out = []
    for meta_path in sorted(root.glob(f"*/{SESSION_FILE}"), reverse=True):
        try:
            out.append(json.loads(meta_path.read_text(encoding="utf-8")) | {"folder": str(meta_path.parent)})
        except (OSError, json.JSONDecodeError):
            continue
    return out


def input_file_hashes(folder: Path) -> dict[str, str]:
    """엔진이 읽는 입력 표(*.json)만 본다. 동기화 도구가 만드는 desktop.ini 같은 파일은 입력이 아니다."""
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((Path(folder) / "inputs").glob("*.json"))}


@dataclass
class Session:
    folder: Path

    def __post_init__(self):
        self.folder = Path(self.folder)
        if not (self.folder / SESSION_FILE).exists():
            raise DashboardRefused("대시보드 세션 폴더가 아니다.")

    # ---- 읽기 ----
    @property
    def meta(self) -> dict:
        return json.loads((self.folder / SESSION_FILE).read_text(encoding="utf-8"))

    @property
    def session_id(self) -> str:
        return self.meta["session_id"]

    def context(self, pass_no: int | None = None) -> RunContext:
        """보고서 hash·입력 hash를 감사 로그와 대조한 읽기 전용 범위."""
        return load_context(self.folder, pass_no=pass_no)

    def passes(self) -> list[dict]:
        store = AuditStore.open_readonly(self.folder / "audit.sqlite")
        try:
            return store.passes(self.meta["run_id"])
        finally:
            store.close()

    def inputs_unchanged(self) -> bool:
        return input_file_hashes(self.folder) == self.meta["input_hashes"]

    def submissions(self) -> list[dict]:
        path = self.folder / SUBMISSIONS_FILE
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def query_log(self) -> list[dict]:
        path = self.folder / "qa_audit.sqlite"
        if not path.exists():
            return []
        log = QALog(path)
        try:
            return log.events()
        finally:
            log.close()

    # ---- 쓰기(기존 에이전트 호출만) ----
    def decide(self, proposal_id: str, decision: str, *, actor: str, reason: str, candidate_id: str | None = None,
               nonce: str) -> str:
        """담당자 결정 한 건. 현재 차수의 승인 대기 제안만 받고, 판단은 ReviewAgent.decide의 검사를 그대로 따른다."""
        with self._guard(nonce, "decide") as note:
            if contains_sensitive(actor) or contains_sensitive(reason):
                note.update(category="sensitive_input", result="blocked", reason=SENSITIVE_DECISION)
                raise DashboardRefused(SENSITIVE_DECISION)
            report = self.context().report
            pending = {entry["proposal_id"]: entry for entry in report["pending_approvals"]}
            if proposal_id not in pending:
                raise DashboardRefused("현재 실행 차수의 승인 대기 목록에 없는 제안이다. 재검증 결과를 먼저 확인한다.")
            store = AuditStore(self.folder / "audit.sqlite")
            try:
                previous = [d for d in store.decisions(self.meta["run_id"]) if d["proposal_id"] == proposal_id]
                last = previous[-1] if previous else None
                if (last is not None and last["decision"] == decision == "hold"
                        and last["actor"] == str(actor).strip() and last["reason"] == str(reason).strip()):
                    raise DashboardRefused(f"같은 보류가 이미 기록되어 있다({last['decision_id']}). 중복 제출로 보고 기록하지 않는다.")
                try:
                    decision_id = ReviewAgent(store, clock=SystemClock()).decide(
                        self.meta["run_id"], proposal_id, decision, actor=actor, reason=reason, candidate_id=candidate_id)
                except DecisionRefused as error:
                    note.update(result="refused", reason=str(error))
                    raise DashboardRefused(f"기록 거부(감사 로그에 남김): {error}") from None
            finally:
                store.close()
            note.update(result="recorded", decision_id=decision_id, proposal_id=proposal_id, decision=decision)
            return decision_id

    def resume(self, *, nonce: str) -> dict:
        """새 결정이 있을 때만 다음 실행 차수를 만든다. 입력 원본 hash가 그대로인지 앞뒤로 확인한다."""
        with self._guard(nonce, "resume") as note:
            if not self.inputs_unchanged():
                raise DashboardRefused("입력 자료가 세션을 만들 때와 달라 재검증하지 않았다. 원본을 되돌리거나 새 세션을 만든다.")
            report = self.context().report
            known = {d["decision_id"] for d in report["decisions"]}
            store = AuditStore(self.folder / "audit.sqlite")
            try:
                fresh = [d for d in store.decisions(self.meta["run_id"]) if d["decision_id"] not in known]
                if not fresh:
                    raise DashboardRefused("마지막 실행 차수 뒤 새 결정이 없어 재검증하지 않았다. 결정을 먼저 기록한다.")
                result = ReviewAgent(store, clock=SystemClock()).resume(self.meta["run_id"], load_tables(self.folder / "inputs"))
                write_report(result, self.folder, f"pass{result['pass_no']}")
            finally:
                store.close()
            if not self.inputs_unchanged():
                raise DashboardRefused("재검증 중 입력 자료가 바뀌어 결과를 신뢰할 수 없다. 새 세션을 만든다.")
            note.update(result="recorded", pass_no=result["pass_no"], status=result["status"])
            return result

    def ask(self, question: str, pass_no: int | None = None) -> dict:
        """오프라인 라우터(LLM 미사용) 읽기 전용 질의. 질의 기록은 세션의 별도 질의 로그에 남긴다."""
        log = QALog(self.folder / "qa_audit.sqlite")
        try:
            return QueryAgent(self.context(pass_no), log=log).ask(question)
        finally:
            log.close()

    @contextmanager
    def _guard(self, nonce: str, action: str):
        if not nonce:
            raise DashboardRefused("제출 번호가 없다.")
        with file_lock(self.folder / ".action.lock", "다른 결정·재검증을 처리 중이다. 두 번 누르지 않는다."):
            if any(item["nonce"] == nonce and item["result"] in ("recorded", "refused") for item in self.submissions()):
                raise DashboardRefused("이미 처리한 제출이다(중복 클릭). 다시 기록하지 않는다.")
            note = {"nonce": nonce, "action": action, "time": now_text(), "result": "error"}
            try:
                yield note
            except DashboardRefused as error:
                if note["result"] == "error":
                    note.update(result="blocked", reason=str(error))
                raise
            finally:
                with (self.folder / SUBMISSIONS_FILE).open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(note, ensure_ascii=False) + "\n")


def new_nonce() -> str:
    return secrets.token_hex(8)
