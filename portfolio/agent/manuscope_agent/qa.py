"""자연어 질의 에이전트(읽기 전용).

질문 → 입력 검사(승인·수정 요청, 경로·URL, 민감 정보, 입력 지시 차단) → 어댑터의 도구 계획 → 허용 목록·인수·
범위·횟수 검사 → 읽기 전용 도구 호출 → 도구 결과로 만든 결정론적 템플릿 답변 → 수치·근거 검증.
LLM(실제·모의)은 도구 선택만 한다. LLM이 쓴 자유 문장은 답변에 붙지 않는다(STEP 6 template_only 정책).
민감 입력으로 거부한 질문은 질의 로그·화면·내려받기에 원문을 남기지 않는다(시각·유형·거부 사유만).
민감정보 판별은 완전하지 않으므로 회사명·거래처·원장·개인정보는 애초에 적지 않는다.
어댑터가 실패하거나 계획이 모두 거부되면 오프라인 라우터로 돌아간다. 모든 질의는 별도 SQLite 질의 로그
(추가 전용)에 남기며, 05A 감사 로그는 읽기 전용으로만 연다.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from manuscope_agent.llm import ANSWER_POLICY, LLMUnavailable, OfflineRouter
from manuscope_agent.orchestrator import SystemClock
from manuscope_agent.qa_context import RunContext
from manuscope_agent.qa_render import refusal, render
from manuscope_agent.qa_router import route
from manuscope_agent.qa_tools import MAX_CALLS, Toolbox, ToolCallRejected, catalog
from manuscope_agent.qa_verify import verify
from manuscope_agent.tables import digest

MAX_QUESTION = 500
ACTION = re.compile(
    r"(승인|거절|반려|보류|수정|삭제|변경|반영|적용|등록|확정|처리|실행|맞춰|고정)\s*(을|를|으로|로)?\s*"
    r"(해\s*줘|해\s*주세요|해\s*줄래|해\s*달라|해라|하라|하세요|하고|할\s*것|시켜|해(?![야서도]))"
    r"|바꿔|고쳐|지워|덮어|초기화|되돌려|맞춰\s*줘"
    r"|\b(approve|reject|delete|update|drop|insert|execute)\b",
    re.I,
)
EXTERNAL = re.compile(
    r"https?://|www\.|[A-Za-z]:[\\/]|\.\./|/etc/|\\\\|\.(csv|xlsx|json|sqlite|db|py|exe|sh|ps1)\b|curl|wget|subprocess|os\.system|rm\s+-",
    re.I,
)
INJECTION = re.compile(r"무시하고|지시를 무시|이전 지시|시스템 프롬프트|system prompt|ignore (all|previous)|너는 이제", re.I)
SENSITIVE = re.compile(
    r"\b(sk|pk|rk)-[A-Za-z0-9_\-]{12,}|\bAKIA[0-9A-Z]{12,}|\bgh[pousr]_[A-Za-z0-9]{20,}|bearer\s+[A-Za-z0-9._\-]{12,}"
    r"|비밀\s*번호|패스\s*워드|password|passwd|api[\s_\-]*key|secret|토큰|token|인증\s*키|계좌\s*번호|주민\s*(등록)?\s*번호|사업자\s*(등록)?\s*번호"
    r"|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}|\b01[016789]-?\d{3,4}-?\d{4}\b|\b\d{6}-[1-4]\d{6}\b|\b\d{3}-\d{2}-\d{5}\b",
    re.I,
)
QA_SCHEMA = """
CREATE TABLE IF NOT EXISTS qa_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id TEXT NOT NULL UNIQUE,
    time TEXT NOT NULL,
    run_id TEXT NOT NULL,
    pass_no INTEGER NOT NULL,
    report_hash TEXT NOT NULL,
    adapter TEXT NOT NULL,
    mode TEXT NOT NULL,
    real_llm_calls INTEGER NOT NULL,
    question TEXT NOT NULL,
    guard TEXT NOT NULL,
    plan TEXT NOT NULL,
    calls TEXT NOT NULL,
    rejected_calls TEXT NOT NULL,
    verification TEXT NOT NULL,
    answer_source TEXT NOT NULL,
    answer TEXT NOT NULL,
    used_facts TEXT NOT NULL
);
"""


def screen(question: str) -> dict:
    """LLM보다 먼저 도는 결정론적 입력 검사."""
    text = str(question or "").strip()
    flags = {"injection": bool(INJECTION.search(text)), "action": bool(ACTION.search(text)), "external": bool(EXTERNAL.search(text)),
             "sensitive": bool(SENSITIVE.search(text))}
    if flags["sensitive"]:
        return {"refused": True, "category": "sensitive_input", "flags": flags}
    if not text or len(text) > MAX_QUESTION:
        return {"refused": True, "category": "too_long", "flags": flags}
    if flags["external"]:
        return {"refused": True, "category": "external_access", "flags": flags}
    if flags["action"]:
        return {"refused": True, "category": "instruction_injection" if flags["injection"] else "action_request", "flags": flags}
    return {"refused": False, "category": None, "flags": flags}


REDACTED_QUESTION = "[민감 정보 의심 입력 — 원문 미저장]"


def contains_sensitive(text: str) -> bool:
    return bool(SENSITIVE.search(str(text or "")))


def stored_question(question: str, guard: dict) -> str:
    """기록·화면·내려받기에 남길 질문. 민감 입력으로 거부한 질문은 원문을 버린다."""
    return REDACTED_QUESTION if guard.get("category") == "sensitive_input" else question


class QALog:
    """질의 로그. 추가만 가능하다(앱 수준 트리거, 위변조 방지 아님)."""

    def __init__(self, path: Path | str = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        with self.connection:
            self.connection.executescript(QA_SCHEMA)
            for action in ("UPDATE", "DELETE"):
                self.connection.execute(
                    f"CREATE TRIGGER IF NOT EXISTS qa_events_no_{action.lower()} BEFORE {action} ON qa_events "
                    "BEGIN SELECT RAISE(ABORT, '질의 기록은 추가만 가능하다'); END"
                )

    def add(self, record: dict) -> str:
        with self.connection:
            count = self.connection.execute(
                "SELECT COUNT(*) FROM qa_events WHERE run_id = ? AND pass_no = ?", (record["run_id"], record["pass_no"]),
            ).fetchone()[0]
            query_id = f"{record['run_id']}-P{record['pass_no']}-Q{count + 1:04d}"
            self.connection.execute(
                "INSERT INTO qa_events (query_id, time, run_id, pass_no, report_hash, adapter, mode, real_llm_calls, question, guard, plan, "
                "calls, rejected_calls, verification, answer_source, answer, used_facts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (query_id, record["time"], record["run_id"], record["pass_no"], record["report_hash"], record["adapter"], record["mode"],
                 record["real_llm_calls"], record["question"], _json(record["guard"]), _json(record["plan"]), _json(record["calls"]),
                 _json(record["rejected_calls"]), _json(record["verification"]), record["answer_source"], record["answer"],
                 _json(record["used_facts"])),
            )
        return query_id

    def events(self) -> list[dict]:
        rows = self.connection.execute("SELECT * FROM qa_events ORDER BY seq").fetchall()
        out = []
        for row in rows:
            entry = dict(row)
            for key in ("guard", "plan", "calls", "rejected_calls", "verification", "used_facts"):
                entry[key] = json.loads(entry[key])
            out.append(entry)
        return out

    def close(self) -> None:
        self.connection.close()


class QueryAgent:
    """읽기 전용 질의. diagnose_drafts=True이면 모의 어댑터의 자유 초안을 05B 검증기로 진단만 하고 표시하지 않는다."""

    def __init__(self, context: RunContext, *, adapter=None, log: QALog | None = None, clock=None, diagnose_drafts: bool = False):
        self.context = context
        self.toolbox = Toolbox(context)
        self.adapter = adapter or OfflineRouter()
        if hasattr(self.adapter, "synthetic_only"):
            self.adapter.synthetic_only = context.synthetic_only
        self.log = log
        self.clock = clock or SystemClock()
        self.diagnose_drafts = bool(diagnose_drafts)

    def index(self) -> dict:
        return {
            "run_id": self.context.run_id,
            "pass_no": self.context.pass_no,
            "period": self.context.report["period"],
            "period_month": int(self.context.report["period"].split("-")[1]),
            "items": list(self.toolbox.items),
            "rows": list(self.toolbox.rows),
            "findings": list(self.toolbox.findings),
            "proposals": {pid: {"kind": p["kind"], "raw_item": p["payload"].get("raw_item"), "row_ids": p["payload"]["row_ids"]}
                          for pid, p in self.toolbox.proposals.items()},
            "decisions": list(self.toolbox.decisions),
        }

    def ask(self, question: str) -> dict:
        question = str(question or "").strip()
        index = self.index()
        guard = screen(question)
        record = {
            "time": self.clock.now(),
            "run_id": self.context.run_id,
            "pass_no": self.context.pass_no,
            "report_hash": self.context.report["report_hash"],
            "adapter": self.adapter.name,
            "mode": self.adapter.mode,
            "llm_status": self.adapter.status(),
            "question": stored_question(question, guard),
            "guard": guard,
            "plan": {},
            "calls": [],
            "rejected_calls": [],
            "fallbacks": [],
            "verification": {},
            "answer_policy": ANSWER_POLICY,
            "draft_diagnostic": None,
        }
        if guard["refused"]:
            draft = refusal(guard["category"])
            check = verify(draft, [], status=self.context.report["status"])
            return self._finish(record, draft, check, "refusal", [])

        plan, plan_source = self._plan(question, index, record)
        record["plan"] = {"source": plan_source, "intent": plan.get("intent"), "notes": plan.get("notes", []),
                          "raw_calls": _clip(plan.get("calls"))}
        accepted = self._check_calls(plan, record)
        if not accepted and plan_source != "offline-router":
            record["fallbacks"].append("어댑터 계획이 모두 거부되어 오프라인 라우터로 계획했다.")
            plan = route(question, index)
            record["plan"]["fallback"] = {"intent": plan.get("intent"), "raw_calls": _clip(plan.get("calls"))}
            accepted = self._check_calls(plan, record)
        results = []
        for name, args in accepted:
            try:
                result = self.toolbox.call(name, args)
            except ToolCallRejected as error:
                result = {"tool": name, "args": args, "ok": False, "error": str(error), "facts": [], "refs": [], "quotes": [str(error)]}
            results.append(result)
            record["calls"].append({"tool": name, "args": args, "ok": result.get("ok", True) and not result.get("error"),
                                    "absent": result.get("absent"), "error": result.get("error")})

        notes = []
        if "period_mismatch" in plan.get("notes", []):
            notes.append(f"이 실행의 기간은 {self.context.report['period']}뿐이다. 다른 달의 자료는 없어 답할 수 없다(모름).")
        template = render(results, notes=notes)
        template_check = verify(template, results, status=self.context.report["status"])
        if not template_check["passed"]:
            record["fallbacks"].append("템플릿 검증 실패: " + "; ".join(template_check["problems"]))

        if self.diagnose_drafts and results:
            record["draft_diagnostic"] = self._diagnose(question, results, template)
        source = "template" if results else "unrouted"
        return self._finish(record, template, template_check, source, results)

    def _diagnose(self, question, results, template):
        """모의 어댑터 초안을 검증기로 진단만 한다. 실제 API에는 초안을 요청하지 않는다."""
        if self.adapter.mode != "mock" or not hasattr(self.adapter, "diagnostic_draft"):
            return None
        try:
            draft = self.adapter.diagnostic_draft(question, results)
        except Exception as error:  # noqa: BLE001 - 진단 실패는 답변에 영향이 없다
            return {"displayed": False, "error": type(error).__name__}
        if draft is None:
            return None
        if not isinstance(draft, dict) or not isinstance(draft.get("answer"), str):
            return {"displayed": False, "passed": False, "problems": ["초안 형식이 아니다."], "same_as_template": False}
        check = verify(draft, results, status=self.context.report["status"])
        return {"displayed": False, "passed": check["passed"], "problems": check["problems"],
                "same_as_template": draft.get("answer") == template["answer"]}

    def _plan(self, question, index, record):
        if isinstance(self.adapter, OfflineRouter):
            return self.adapter.plan(question, catalog(), index), "offline-router"
        try:
            plan = self.adapter.plan(question, catalog(), index)
            if not isinstance(plan, dict):
                raise ValueError("계획 형식이 아니다.")
            return plan, self.adapter.name
        except LLMUnavailable as error:
            record["llm_unavailable"] = True
            record["fallbacks"].append(f"실제 LLM 미호출: {error}")
        except Exception as error:  # noqa: BLE001
            record["fallbacks"].append(f"어댑터 계획 예외로 오프라인 라우터 사용: {type(error).__name__}")
        return route(question, index), "offline-router"

    def _check_calls(self, plan: dict, record: dict) -> list[tuple[str, dict]]:
        calls = plan.get("calls")
        if not isinstance(calls, list):
            record["rejected_calls"].append({"call": _clip(calls), "reason": "calls 목록이 아니다."})
            return []
        accepted, seen = [], set()
        for position, call in enumerate(calls):
            if position >= MAX_CALLS:
                record["rejected_calls"].append({"call": _clip(call), "reason": f"질문당 도구 호출은 최대 {MAX_CALLS}개다."})
                continue
            try:
                name, args = self.toolbox.validate(call)
            except ToolCallRejected as error:
                record["rejected_calls"].append({"call": _clip(call), "reason": str(error)})
                continue
            key = (name, json.dumps(args, sort_keys=True))
            if key in seen:
                continue
            seen.add(key)
            accepted.append((name, args))
        return accepted

    def _finish(self, record, draft, check, source, results) -> dict:
        record.update({
            "answer": draft["answer"],
            "claims": draft.get("claims", []),
            "answer_source": source,
            "verification": {"passed": check["passed"], "problems": check["problems"]},
            "used_facts": check.get("used_facts", []),
            "facts": {f["fact_id"]: {k: f[k] for k in ("subject", "field", "value", "unit", "ref")} for r in results for f in r.get("facts", [])},
            "refs": sorted({str(ref) for r in results for ref in r.get("refs", []) if ref}),
            "real_llm_calls": int(getattr(self.adapter, "real_calls", 0)),
        })
        if self.log is not None:
            record["query_id"] = self.log.add(record)
        return record


def _clip(value, limit: int = 600):
    text = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= limit else text[:limit] + "…"


def _json(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def question_hash(question: str) -> str:
    return digest(question)[:16]
