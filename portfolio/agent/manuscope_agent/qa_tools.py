"""자연어 질의용 읽기 전용 도구.

도구는 허용 목록에 있는 것만 부르고, 인수는 타입·형식·현재 실행 범위를 검사한 뒤에만 쓴다.
모든 수치는 사실(fact) 단위로 돌려준다: 대상(subject)·항목(field)·값·단위·보고서 참조.
답변 검증은 이 사실과 대조한다. 도구는 원장·감사 로그·파일을 바꾸지 않고 계산을 새로 하지 않는다.
연구 집계는 봉인된 시험 manifest를 읽기만 하고, git blob hash가 동결 태그의 값과 같을 때만 쓴다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from manuscope_agent.audit import TRUST_BOUNDARY
from manuscope_agent.qa_context import RunContext
from manuscope_agent.report import CHECK_TEXT, as_of_explanation
from manuscope_agent.tables import is_missing, plain
from manuscope_agent.tools import HOLDOUT_FREEZE_TAG, HOLDOUT_RESULT_COMMIT, PORTFOLIO, blob_hash

MAX_CALLS = 4
MAX_ARG_LENGTH = 64
ID_TEXT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
HOLDOUT_MANIFEST = PORTFOLIO / "experiments" / "holdout" / "manifest.json"
HOLDOUT_MANIFEST_BLOB = "909916f7f56b413d25a3feed3b5870eb46214fc5"
HOLDOUT_CONTENT_HASH = "bdcde4b6d7a7a3e1b9670dbc56f7ddabb061e963bfdb9a6a50d27970703a8cc3"
SCRIPTED_ACTOR_MARK = "스크립트 대행"
BALANCE_FIELDS = (
    ("opening", "기초"),
    ("production", "생산"),
    ("outsourced", "외주"),
    ("sales", "순판매"),
    ("calculated_closing", "계산 기말"),
    ("erp_closing", "ERP 기말"),
)
LIMITATIONS = (
    "합성 벤치마크 seed 10개와 설계 주입률(1%·4%)에서 잰 값이다. 실제 공장 성능은 측정하지 않았다.",
    "신뢰구간은 합성 seed 10개 사이 변동이며 실제 공장으로 일반화하지 않는다.",
    "월 단위 ML의 독립 효과는 확인하지 못했다. 개선이 입증되지 않았고 동등성도 입증하지 않았다.",
    "행 단위 ML은 추가 수량 오류를 잡지만 경보 부담도 함께 늘린다.",
    "합법 단위 오류와 다른 row ID로 들어온 중복은 탐지 한계로 남는다.",
    "검증과 시험 결과가 비슷해도 과적합이 없다고 일반화하지 않는다.",
)


class ToolCallRejected(ValueError):
    pass


@dataclass(frozen=True)
class ArgSpec:
    kind: str
    required: bool = True
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: dict


TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec("summary", "실행 상태·건수·기준일 요약", {}),
        ToolSpec("item_balance", "품목 하나의 그룹 수불(정수 EA, 동결 도구 결과)", {"item_id": ArgSpec("item")}),
        ToolSpec("list_findings", "조사 결과 목록(품목·출처로 거르기)", {
            "item_id": ArgSpec("item", required=False),
            "source": ArgSpec("enum", required=False, choices=("rule", "ml")),
        }),
        ToolSpec("finding", "조사 결과 하나의 근거·수치·원인 후보", {"finding_id": ArgSpec("finding")}),
        ToolSpec("pending_approvals", "담당자 결정을 기다리는 제안", {}),
        ToolSpec("candidate_details", "매핑·환산 제안의 후보와 규격 검사", {"proposal_id": ArgSpec("proposal")}),
        ToolSpec("row_source", "원장 행 하나의 원천 기록", {"row_id": ArgSpec("row")}),
        ToolSpec("decision_details", "담당자 결정 하나", {"decision_id": ArgSpec("decision")}),
        ToolSpec("audit_summary", "감사 로그 건수와 보고서 hash 대조", {}),
        ToolSpec("research_summary", "동결된 STEP 4 최종 시험 집계(읽기 전용)", {
            "topic": ArgSpec("enum", choices=("row", "month", "limitations")),
        }),
    )
}


def catalog() -> list[dict]:
    out = []
    for spec in TOOLS.values():
        args = {}
        for name, arg in spec.args.items():
            entry = {"type": "string", "required": arg.required, "kind": arg.kind}
            if arg.choices:
                entry["enum"] = list(arg.choices)
            args[name] = entry
        out.append({"name": spec.name, "description": spec.description, "args": args})
    return out


def fact(subject: str, field: str, value, unit: str, ref: str, *, label: str, min_decimals: int = 0) -> dict:
    return {
        "fact_id": f"{subject}|{field}",
        "subject": subject,
        "field": field,
        "label": label,
        "value": value,
        "unit": unit,
        "ref": ref,
        "min_decimals": min_decimals,
    }


class Toolbox:
    """현재 실행·차수에 묶인 읽기 전용 도구 모음."""

    def __init__(self, context: RunContext):
        self.context = context
        report = context.report
        self.items = [row["item_id"] for row in report["reconcile"] if row.get("item_id")]
        self.findings = {f["finding_id"]: f for f in report["findings"]}
        self.proposals = {p["proposal_id"]: p for p in report["proposals"]}
        self.decisions = {d["decision_id"]: d for d in context.audit["decisions"]}
        self.rows = {str(raw["row_id"]): raw for raw in context.tables["movements"].to_dict(orient="records")}

    # ---- 인수 검사 ----
    def validate(self, call) -> tuple[str, dict]:
        if not isinstance(call, dict):
            raise ToolCallRejected("도구 호출 형식이 아니다.")
        name = call.get("tool")
        if not isinstance(name, str) or name not in TOOLS:
            raise ToolCallRejected(f"허용 목록에 없는 도구다: {str(name)[:40]}")
        args = call.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ToolCallRejected("인수는 이름-값 묶음이어야 한다.")
        spec = TOOLS[name]
        unknown = sorted(set(args) - set(spec.args))
        if unknown:
            raise ToolCallRejected(f"{name}에 없는 인수다: {', '.join(unknown)[:60]}")
        clean = {}
        for arg_name, arg in spec.args.items():
            value = args.get(arg_name)
            if value is None:
                if arg.required:
                    raise ToolCallRejected(f"{name}.{arg_name} 인수가 필요하다.")
                continue
            if not isinstance(value, str):
                raise ToolCallRejected(f"{name}.{arg_name}는 문자열이어야 한다.")
            value = value.strip()
            if not value or len(value) > MAX_ARG_LENGTH:
                raise ToolCallRejected(f"{name}.{arg_name} 길이가 허용 범위를 벗어난다.")
            if arg.kind == "enum":
                if value not in arg.choices:
                    raise ToolCallRejected(f"{name}.{arg_name}는 {', '.join(arg.choices)} 중 하나다.")
            elif not ID_TEXT.match(value):
                raise ToolCallRejected(f"{name}.{arg_name}에 ID로 쓸 수 없는 문자가 있다(경로·URL·명령 금지).")
            else:
                value = self._normalize(arg.kind, value)
            clean[arg_name] = value
        return name, clean

    def _normalize(self, kind: str, value: str) -> str:
        pool = {
            "item": self.items,
            "finding": list(self.findings),
            "proposal": list(self.proposals),
            "row": list(self.rows),
            "decision": list(self.decisions),
        }[kind]
        if value in pool:
            return value
        matches = [entry for entry in pool if entry.endswith("-" + value)]
        return matches[0] if len(matches) == 1 else value

    # ---- 호출 ----
    def call(self, name: str, args: dict) -> dict:
        result = getattr(self, f"_tool_{name}")(**args)
        result.setdefault("ok", True)
        result.setdefault("quotes", [])
        result.setdefault("must_say", [])
        result.setdefault("notes", [])
        result["tool"] = name
        result["args"] = args
        result["scope"] = {"run_id": self.context.run_id, "pass_no": self.context.pass_no,
                           "report_hash": self.context.report["report_hash"]}
        return result

    def _absent(self, kind: str, value: str) -> dict:
        label = {"item": "품목", "finding": "조사 결과", "proposal": "제안", "row": "원장 행", "decision": "결정"}[kind]
        return {
            "ok": False,
            "absent": {"kind": kind, "id": value},
            "facts": [],
            "refs": [value],
            "message": f"이 실행({self.context.run_id}, 기간 {self.context.report['period']})에 없는 {label}이다: {value}",
        }

    def _tool_summary(self) -> dict:
        report = self.context.report
        ref = self.context.report_ref("summary")
        labels = {
            "items": ("품목", "개"),
            "final_normal_items": ("최종 정상", "개"),
            "rule_findings": ("규칙 경보", "건"),
            "ml_candidates": ("ML 검토 후보", "건"),
            "pending_approvals": ("승인 대기", "건"),
            "accepted_rows": ("통과", "행"),
            "held_rows": ("보류", "행"),
        }
        facts = [fact("run", key, report["summary"][key], unit, ref, label=label) for key, (label, unit) in labels.items()]
        must = [["최종 정상 판정을 하지 않", "최종 정상 아님"]] if not report["final_normal_allowed"] else [["실사 아님", "실사가 아니"]]
        return {
            "data": {
                "status": report["status"],
                "status_text": report["status_text"],
                "final_normal_allowed": report["final_normal_allowed"],
                "period": report["period"],
                "as_of": report["as_of"],
                "global_reasons": report["global_reasons"],
                "as_of_explanation": as_of_explanation(report),
                "data_scope": report.get("data_scope"),
            },
            "facts": facts,
            "refs": [self.context.run_id],
            "quotes": [report["status_text"], *as_of_explanation(report)],
            "must_say": must,
        }

    def _tool_item_balance(self, item_id: str) -> dict:
        row = next((r for r in self.context.report["reconcile"] if r.get("item_id") == item_id), None)
        if row is None:
            return self._absent("item", item_id)
        finding = self.findings.get(f"F-ITEM-{item_id}")
        comparable = finding is None or finding["comparability"] == "comparable"
        ref = self.context.report_ref(f"reconcile[{item_id}]")
        facts = [fact(item_id, key, row[key], "EA", ref, label=label) for key, label in BALANCE_FIELDS if row.get(key) is not None]
        must = [["실사 아님", "실사가 아니"]]
        if row.get("delta") is not None:
            if comparable:
                facts.append(fact(item_id, "delta", row["delta"], "EA", ref, label="차이(계산 기말-ERP 기말)"))
            else:
                facts.append(fact(item_id, "partial_delta", row["delta"], "EA", ref, label="참고 차이(불완전 계산)"))
                must.append(["비교불가"])
        if not row.get("final_normal"):
            must.append(["최종 정상 아님", "최종 정상 판정을 하지 않", "최종 정상이 아니"])
        reasons = [reason for reason in str(row.get("reasons") or "").split(";") if reason]
        return {
            "data": {
                "item_id": item_id,
                "formula": "계산 기말 = 기초 + 생산 + 외주 - 순판매(판매-반품), 정수 EA",
                "complete": row.get("complete"),
                "final_normal": row.get("final_normal"),
                "comparable": comparable,
                "reasons": reasons,
                "erp_is_physical_count": row.get("erp_is_physical_count"),
                "post_approval_records": row.get("post_approval_records") or "",
                "finding_id": None if finding is None else finding["finding_id"],
                "comparability_reason": None if finding is None else finding["comparability_reason"],
            },
            "facts": facts,
            "refs": [item_id] + ([] if finding is None else [finding["finding_id"]]),
            "quotes": ([] if finding is None or not finding["comparability_reason"] else [finding["comparability_reason"]])
                      + ([row["post_approval_records"]] if row.get("post_approval_records") else []),
            "must_say": must,
        }

    def _tool_list_findings(self, item_id: str | None = None, source: str | None = None) -> dict:
        if item_id is not None and item_id not in self.items:
            return self._absent("item", item_id)
        chosen = []
        for finding in self.context.report["findings"]:
            if item_id is not None and finding["item_id"] != item_id:
                continue
            if source == "rule" and finding["source"] != "rule":
                continue
            if source == "ml" and finding["source"] == "rule":
                continue
            chosen.append({key: finding[key] for key in ("finding_id", "kind", "source", "item_id", "comparability")}
                          | {"codes": finding["rule"]["codes"], "evidence": [row["row_id"] for row in finding["evidence_rows"]]})
        held = sorted({row["row_id"] for f in self.context.report["findings"] if f["kind"] == "rule_row_hold" for row in f["evidence_rows"]})
        ref = self.context.report_ref("findings")
        facts = [fact("findings" if item_id is None else item_id, f"findings_{source or 'all'}", len(chosen), "건", ref, label="조사 결과")]
        if item_id is None and source in (None, "rule"):
            facts.append(fact("run", "held_rows", self.context.report["summary"]["held_rows"], "행", self.context.report_ref("summary"), label="보류"))
        return {
            "data": {"findings": chosen, "held_row_ids": held},
            "facts": facts,
            "refs": [entry["finding_id"] for entry in chosen] + [eid for entry in chosen for eid in entry["evidence"]]
                    + [entry["item_id"] for entry in chosen if entry["item_id"]] + ([item_id] if item_id else []),
        }

    def _tool_finding(self, finding_id: str) -> dict:
        finding = self.findings.get(finding_id)
        if finding is None:
            return self._absent("finding", finding_id)
        ref = self.context.report_ref(f"findings[{finding_id}]")
        facts, must = [], [["미확정"]]
        subject = finding["item_id"] or finding_id
        for key in ("opening", "production", "outsourced", "sales", "calculated_closing", "erp_closing"):
            value = finding["numbers"].get(key)
            if value is not None:
                facts.append(fact(subject, key, value, "EA", ref, label=dict(BALANCE_FIELDS)[key]))
        if finding.get("difference_ea") is not None and finding["kind"] == "rule_item":
            facts.append(fact(subject, "delta", finding["difference_ea"], "EA", ref, label="차이(계산 기말-ERP 기말)"))
        if finding.get("partial_delta_ea") is not None:
            facts.append(fact(subject, "partial_delta", finding["partial_delta_ea"], "EA", ref, label="참고 차이(불완전 계산)"))
            must.append(["비교불가"])
        if finding["kind"] == "rule_row_hold":
            row_id = finding["evidence_rows"][0]["row_id"]
            facts.append(fact(row_id, "quantity", finding["numbers"]["quantity"], finding["numbers"]["unit"] or "", ref, label="원천 수량"))
            must.append(["비교불가", "수불에 넣지 않", "보류"])
        if finding["kind"] == "rule_global":
            facts.append(fact("run", "unattributed_rows", finding["numbers"]["unattributed_rows"], "행", ref, label="미귀속"))
        if finding["kind"] == "ml_candidate":
            row_id = finding["evidence_rows"][0]["row_id"] if finding["evidence_rows"] else finding_id
            signal = finding["ml_signal"]
            facts += [
                fact(row_id, "quantity_ea", finding["observed"]["value_ea"], "EA", ref, label="이번 달 행 EA"),
                fact(row_id, "history_median", finding["expected"]["value_ea"], "EA", ref, label="데모 이력 중앙값"),
                fact(row_id, "ml_difference", finding["difference_ea"], "EA", ref, label="이력 중앙값과의 차이"),
                fact(row_id, "mad_score", signal["mad_score"], "", ref, label="MAD 점수(데모)", min_decimals=1),
                fact(row_id, "threshold", signal["threshold"], "", ref, label="데모 표시 기준", min_decimals=1),
                fact(row_id, "history_n", signal["history_n"], "건", ref, label="이력"),
            ]
            must.append(["확정 오류가 아니", "확정 오류 아님", "오류로 확정하지 않"])
            must.append(["데모"])
        if finding["kind"] == "rule_item":
            must.append(["실사 아님", "실사가 아니"])
        quotes = [c["cause"] for c in finding["cause_candidates"]] + list(finding["questions"]) + list(finding["rule"]["messages"])
        if finding["comparability_reason"]:
            quotes.append(finding["comparability_reason"])
        evidence = [row["row_id"] for row in finding["evidence_rows"]]
        return {
            "data": {
                "finding_id": finding_id,
                "kind": finding["kind"],
                "source": finding["source"],
                "item_id": finding["item_id"],
                "codes": finding["rule"]["codes"],
                "comparability": finding["comparability"],
                "comparability_reason": finding["comparability_reason"],
                "cause_status": finding["cause_status"],
                "cause_candidates": finding["cause_candidates"],
                "questions": finding["questions"],
                "evidence_rows": evidence,
                "held_rows": [row["row_id"] for row in finding["evidence_rows"] if row.get("held")],
                "proposals": finding.get("proposals", []),
                "ledger_changed": finding.get("ledger_changed"),
            },
            "facts": facts,
            "refs": [finding_id] + ([finding["item_id"]] if finding["item_id"] else []) + evidence + list(finding.get("proposals", [])),
            "quotes": quotes,
            "must_say": must,
        }

    def _tool_pending_approvals(self) -> dict:
        pending = self.context.report["pending_approvals"]
        ref = self.context.report_ref("pending_approvals")
        quotes = [entry["hold_reason"] for entry in pending if entry["hold_reason"]]
        raw_names = [self.proposals[e["proposal_id"]]["payload"].get("raw_item") for e in pending if e["proposal_id"] in self.proposals]
        return {
            "data": {"pending": [dict(entry, raw_item=self.proposals.get(entry["proposal_id"], {}).get("payload", {}).get("raw_item")) for entry in pending]},
            "facts": [fact("run", "pending_approvals", len(pending), "건", ref, label="승인 대기")],
            "refs": [e["proposal_id"] for e in pending] + [row for e in pending for row in e["row_ids"]],
            "quotes": quotes + [name for name in raw_names if name],
            "must_say": [["담당자"]] if pending else [],
        }

    def _tool_candidate_details(self, proposal_id: str) -> dict:
        proposal = self.proposals.get(proposal_id)
        if proposal is None:
            return self._absent("proposal", proposal_id)
        payload = proposal["payload"]
        ref = self.context.report_ref(f"proposals[{proposal_id}]")
        decisions = [d for d in self.context.audit["decisions"] if d["proposal_id"] == proposal_id]
        state = "awaiting_decision"
        for decision in decisions:
            state = {"approve": "approved", "reject": "rejected", "hold": "on_hold"}[decision["decision"]]
            if decision["decision"] in ("approve", "reject"):
                break
        facts, candidates, refs = [], [], [proposal_id] + list(payload["row_ids"])
        if proposal["kind"] == "mapping":
            for candidate in payload["candidates"]:
                unknown = [name for name, check in candidate["checks"].items() if check["result"] == "unknown"]
                candidates.append({
                    "rank": candidate["rank"],
                    "item_id": candidate["item_id"],
                    "name": candidate["name"],
                    "eligible": candidate["eligible"],
                    "conflicts": candidate["conflicts"],
                    "unknown_checks": unknown,
                    "unknown_text": [CHECK_TEXT.get(name, name) for name in unknown],
                })
                facts.append(fact(candidate["item_id"], "similarity", candidate["similarity"], "", ref,
                                  label="유사도(확률 아님)", min_decimals=4))
                refs.append(candidate["item_id"])
            must = [["확률이 아니", "확률 아님"]]
            if any(c["unknown_checks"] for c in candidates):
                must.append(["미확인"])
        else:
            facts.append(fact(payload["item_id"], "ea_per_box", payload["ea_per_box"], "입", ref, label="입수"))
            refs.append(payload["item_id"])
            must = []
        return {
            "data": {
                "proposal_id": proposal_id,
                "kind": proposal["kind"],
                "raw_item": payload.get("raw_item"),
                "row_ids": payload["row_ids"],
                "context_processes": payload.get("context_processes"),
                "method": payload.get("method"),
                "candidates": candidates,
                "state": state,
                "decisions": [d["decision_id"] for d in decisions],
                "policy": "유사도는 확률이 아니다. 미확인 규격은 일치가 아니며, 근거 문서로 확인한 담당자만 승인한다. 자동 승인하지 않는다.",
            },
            "facts": facts,
            "refs": refs + [d["decision_id"] for d in decisions],
            "quotes": [name for name in [payload.get("raw_item"), payload.get("method")] if name] + [c["name"] for c in candidates],
            "must_say": must,
        }

    def _tool_row_source(self, row_id: str) -> dict:
        raw = self.rows.get(row_id)
        if raw is None:
            return self._absent("row", row_id)
        ref = f"inputs:movements[{row_id}]"
        held = any(row["row_id"] == row_id and (row.get("held") or f["kind"] in ("rule_row_hold", "rule_global"))
                   for f in self.context.report["findings"] for row in f["evidence_rows"])
        evidence_ea = next((row.get("quantity_ea") for f in self.context.report["findings"] for row in f["evidence_rows"]
                            if row["row_id"] == row_id and row.get("quantity_ea") is not None), None)
        mapped_by = []
        for proposal in self.context.report["proposals"]:
            if row_id in proposal["payload"].get("row_ids", []):
                for decision in self.context.audit["decisions"]:
                    if decision["proposal_id"] == proposal["proposal_id"]:
                        mapped_by.append({"decision_id": decision["decision_id"], "decision": decision["decision"],
                                          "proposal_id": proposal["proposal_id"], "candidate_id": decision["candidate_id"]})
        quantity = plain(raw.get("quantity"))
        unit = plain(raw.get("unit")) or ""
        facts = [fact(row_id, "quantity", quantity, unit, ref, label="원천 수량")] if quantity is not None else []
        if evidence_ea is not None:
            facts.append(fact(row_id, "quantity_ea", evidence_ea, "EA", self.context.report_ref("findings.evidence_rows"), label="EA 환산"))
        data = {key: plain(raw.get(key)) for key in ("row_id", "day", "site_id", "machine_id", "movement_type", "raw_item",
                                                      "item_id", "unit", "source_ref", "approval_state")}
        data.update({"held_in_report": held, "decisions": mapped_by})
        refs = [row_id] + [entry for entry in (data["item_id"], data["source_ref"], data["machine_id"], data["site_id"]) if entry]
        refs += [d["decision_id"] for d in mapped_by] + [d["proposal_id"] for d in mapped_by] + [d["candidate_id"] for d in mapped_by if d["candidate_id"]]
        return {
            "data": data,
            "facts": facts,
            "refs": refs,
            "quotes": [name for name in [data["raw_item"]] if name],
        }

    def _tool_decision_details(self, decision_id: str) -> dict:
        decision = self.decisions.get(decision_id)
        if decision is None:
            return self._absent("decision", decision_id)
        scripted = SCRIPTED_ACTOR_MARK in decision["actor"]
        data = {key: decision[key] for key in ("decision_id", "proposal_id", "decision", "candidate_id", "actor", "reason", "time")}
        data["scripted_demo"] = scripted
        data["evidence_note"] = ("데모 스크립트가 대행한 결정이다. 실제 개인 승인이나 증빙 확인이 아니다." if scripted
                                 else "담당자 이름으로 기록된 결정이다. 이름은 입력값이며 인증된 신원은 아니다.")
        return {
            "data": data,
            "facts": [],
            "refs": [decision_id, decision["proposal_id"]] + ([decision["candidate_id"]] if decision["candidate_id"] else []),
            "quotes": [decision["reason"], decision["actor"], data["evidence_note"]],
            "must_say": [["대행"]] if scripted else [["인증"]],
        }

    def _tool_audit_summary(self) -> dict:
        audit = self.context.audit
        events = audit["events"]
        decisions = audit["decisions"]
        ref = "audit:" + self.context.run_id
        counts = {kind: sum(1 for d in decisions if d["decision"] == kind) for kind in ("approve", "reject", "hold")}
        refused = sum(1 for e in events if e["decision"] == "refused")
        current = next(p for p in audit["passes"] if p["pass_no"] == self.context.pass_no)
        facts = [
            fact("audit", "events", len(events), "건", ref, label="이벤트"),
            fact("audit", "decisions", len(decisions), "건", ref, label="결정"),
            fact("audit", "approve", counts["approve"], "건", ref, label="승인"),
            fact("audit", "reject", counts["reject"], "건", ref, label="거절"),
            fact("audit", "hold", counts["hold"], "건", ref, label="보류"),
            fact("audit", "refused", refused, "건", ref, label="거부된 시도"),
            fact("audit", "passes", len(audit["passes"]), "", ref, label="실행 차수"),
        ]
        scripted = any(SCRIPTED_ACTOR_MARK in d["actor"] for d in decisions)
        return {
            "data": {
                "run_id": self.context.run_id,
                "pass_no": self.context.pass_no,
                "report_hash": self.context.report["report_hash"],
                "audit_report_hash": current["report_hash"],
                "report_hash_matches_audit": current["report_hash"] == self.context.report["report_hash"],
                "passes": audit["passes"],
                "decision_ids": [d["decision_id"] for d in decisions],
                "scripted_demo_decisions": scripted,
                "trust_boundary": TRUST_BOUNDARY,
            },
            "facts": facts,
            "refs": [self.context.run_id] + [d["decision_id"] for d in decisions],
            "quotes": [TRUST_BOUNDARY],
            "must_say": [["위변조 방지가 아니"]] + ([["대행"]] if scripted else []),
        }

    def _tool_research_summary(self, topic: str) -> dict:
        manifest = load_research_manifest()
        ref = f"holdout_manifest:{HOLDOUT_FREEZE_TAG}"
        rate = manifest["aggregate"]["by_rate"]["4pct"]["conditions"]
        must = [["합성"]]
        facts = []
        if topic == "row":
            summary = rate["row"]["representative_summary"]
            facts += [
                fact("research:row_4pct_M0", "f1", summary["full_f1"]["mean"], "", ref + "#4pct.row.representative.full_f1", label="F1", min_decimals=3),
                fact("research:row_4pct_M0", "precision", summary["full_precision"]["mean"], "", ref + "#4pct.row.representative.full_precision", label="정밀도", min_decimals=3),
                fact("research:row_4pct_M0", "recall", summary["full_recall"]["mean"], "", ref + "#4pct.row.representative.full_recall", label="재현율", min_decimals=3),
            ]
        elif topic == "month":
            month = rate["month_contaminated"]
            comparison = month["comparisons"]["M5_vs_M0"]
            f1 = comparison["full_f1"]
            alerts = comparison["alerts_per_1000"]
            facts += [
                fact("research:month_4pct_M5", "f1", month["summary"]["M5_contaminated"]["full_f1"]["mean"], "", ref + "#4pct.month_contaminated.M5.full_f1", label="M5 F1", min_decimals=3),
                fact("research:month_4pct_M0", "f1", month["summary"]["M0_contaminated"]["full_f1"]["mean"], "", ref + "#4pct.month_contaminated.M0.full_f1", label="M0 F1", min_decimals=3),
                fact("research:month_4pct_M5_vs_M0", "delta_f1", f1["mean"], "", ref + "#4pct.month_contaminated.M5_vs_M0.full_f1", label="F1 차이", min_decimals=3),
                fact("research:month_4pct_M5_vs_M0", "ci_low", f1["ci95"][0], "", ref + "#4pct.month_contaminated.M5_vs_M0.full_f1.ci95", label="신뢰구간 하한", min_decimals=3),
                fact("research:month_4pct_M5_vs_M0", "ci_high", f1["ci95"][1], "", ref + "#4pct.month_contaminated.M5_vs_M0.full_f1.ci95", label="신뢰구간 상한", min_decimals=3),
                fact("research:month_4pct_M5_vs_M0", "alerts_delta", alerts["mean"], "건", ref + "#4pct.month_contaminated.M5_vs_M0.alerts_per_1000", label="천 행당 추가 경보", min_decimals=1),
            ]
            if f1["ci95"][0] <= 0 <= f1["ci95"][1]:
                must.append(["입증되지 않", "입증 안", "입증하지 못"])
        facts.append(fact("research:holdout", "n_seeds", manifest["aggregate"]["by_rate"]["4pct"]["n_seeds"], "개", ref + "#4pct.n_seeds", label="seed"))
        facts.append(fact("research:holdout", "injection_rate", 4, "%", ref + "#by_rate.4pct", label="주입률"))
        if topic == "month":
            level = manifest["aggregate"]["statistics"].get("ci", "")
            facts.append(fact("research:holdout", "ci_level", 95 if level.startswith("95%") else None, "%", ref + "#statistics.ci", label="신뢰수준"))
        if topic == "limitations":
            must.append(["실제 공장", "실공장"])
        return {
            "data": {
                "topic": topic,
                "freeze_tag": HOLDOUT_FREEZE_TAG,
                "result_commit": HOLDOUT_RESULT_COMMIT,
                "content_hash": manifest["content_hash"],
                "holdout_scored": manifest["holdout_scored"],
                "interpretation": manifest["interpretation"],
                "limitations": list(LIMITATIONS),
                "read_only": True,
            },
            "facts": facts,
            "refs": [HOLDOUT_FREEZE_TAG],
            "quotes": [manifest["interpretation"], *LIMITATIONS],
            "must_say": must,
        }


def load_research_manifest(path: Path = HOLDOUT_MANIFEST) -> dict:
    """봉인된 시험 manifest를 읽기만 한다. 동결 태그의 blob·content hash와 다르면 쓰지 않는다."""
    if blob_hash(path) != HOLDOUT_MANIFEST_BLOB:
        raise ToolCallRejected("시험 manifest가 동결 태그의 파일과 다르다. 연구 집계를 답하지 않는다.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("content_hash") != HOLDOUT_CONTENT_HASH or manifest.get("holdout_scored") != 20:
        raise ToolCallRejected("시험 manifest의 content hash 또는 채점 수가 동결 기록과 다르다.")
    return manifest


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not is_missing(value)
