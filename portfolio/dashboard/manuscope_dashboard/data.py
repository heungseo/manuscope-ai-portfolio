"""화면용 자료 변환(읽기 전용). 수치는 보고서와 읽기 전용 도구(Toolbox) 결과에서만 가져온다."""

from __future__ import annotations

import json

import pandas as pd

from manuscope_agent.qa_context import RunContext
from manuscope_agent.qa_tools import Toolbox

STATUS_BADGE = {
    "BLOCKED": ("차단", "danger"),
    "AWAITING_APPROVAL": ("승인 대기", "warning"),
    "NEEDS_REVIEW": ("검토 필요", "alert"),
    "ERP_MATCH": ("ERP 일치(실사 아님)", "ok"),
}
STATE_LABEL = {
    "INGEST": "수집", "VALIDATE": "검증", "BLOCK": "차단", "REVIEW_MAPPING": "품목 매핑 검토", "INVESTIGATE": "조사",
    "RECONCILE": "수불 대조", "DETECT": "이상 탐지", "REVIEW": "담당자 검토", "REPORT": "보고서",
}
ALL_STATES = ("INGEST", "VALIDATE", "BLOCK", "REVIEW_MAPPING", "INVESTIGATE", "RECONCILE", "DETECT", "REVIEW", "REPORT")
CHECK_LABEL = {"color": "색상", "size": "크기", "pack": "입수", "process": "공정", "part": "몸통/뚜껑", "master": "마스터"}
CHECK_ORDER = ("color", "size", "pack", "process", "part", "master")
RESULT_LABEL = {"match": "일치", "unknown": "미확인", "conflict": "충돌"}
PROPOSAL_STATE = {"awaiting_decision": "승인 대기", "on_hold": "보류"}
MOVEMENT_LABEL = {"production": "생산", "outsourced": "외주 입고", "sale": "판매", "return": "반품"}
REASON_LABEL = {
    "erp_delta": "ERP 차이", "held_rows": "보류 행", "unattributed_hold": "귀속 불명 보류(전역)", "post_approval": "사후 승인",
    "unmapped": "품목 미매핑", "negative_sale": "음수 판매",
}


EA_COLUMNS = ("기초", "생산", "외주", "순판매", "계산 기말", "ERP 기말", "차이", "참고 차이(비교불가)")


def facts_of(result: dict) -> dict:
    return {f["field"]: f["value"] for f in result.get("facts", [])}


def kpis(report: dict) -> list[dict]:
    summary = report["summary"]
    states = [entry["state"] for entry in report["pending_approvals"]]
    return [
        {"label": "품목", "value": summary["items"], "unit": "개", "tone": "neutral", "ref": "summary.items"},
        {"label": "최종 정상", "value": summary["final_normal_items"], "unit": "개", "tone": "ok", "ref": "summary.final_normal_items",
         "hint": "ERP 장부 일치일 뿐 실사가 아니다. 전역 사유가 있으면 0이다."},
        {"label": "규칙 경보", "value": summary["rule_findings"], "unit": "건", "tone": "danger", "ref": "summary.rule_findings"},
        {"label": "ML 검토 후보", "value": summary["ml_candidates"], "unit": "건", "tone": "alert", "ref": "summary.ml_candidates",
         "hint": "추가 검토 요청일 뿐 확정 오류가 아니다."},
        {"label": "승인 대기", "value": states.count("awaiting_decision"), "unit": "건", "tone": "warning", "ref": "pending_approvals[state=awaiting_decision]"},
        {"label": "보류 제안", "value": states.count("on_hold"), "unit": "건", "tone": "warning", "ref": "pending_approvals[state=on_hold]"},
        {"label": "통과 행", "value": summary["accepted_rows"], "unit": "행", "tone": "neutral", "ref": "summary.accepted_rows"},
        {"label": "보류 행", "value": summary["held_rows"], "unit": "행", "tone": "danger", "ref": "summary.held_rows"},
    ]


def balance_frame(context: RunContext) -> pd.DataFrame:
    """품목별 수불. 값은 item_balance 도구의 사실(fact)에서 읽는다."""
    box = Toolbox(context)
    names = dict(zip(context.tables["items"]["item_id"], context.tables["items"]["name"]))
    rows = []
    for item in box.items:
        result = box.call("item_balance", {"item_id": item})
        data, values = result["data"], facts_of(result)
        comparable = bool(data["comparable"])
        rows.append({
            "품목 ID": item,
            "품목명": names.get(item, ""),
            "기초": values.get("opening"),
            "생산": values.get("production"),
            "외주": values.get("outsourced"),
            "순판매": values.get("sales"),
            "계산 기말": values.get("calculated_closing"),
            "ERP 기말": values.get("erp_closing"),
            "차이": values.get("delta") if comparable else None,
            "참고 차이(비교불가)": None if comparable else values.get("partial_delta"),
            "비교": "비교 가능" if comparable else "비교불가",
            "사유": ", ".join(REASON_LABEL.get(r, r) for r in data["reasons"]) or "-",
            "사후 승인": data.get("post_approval_records") or "",
            "조사 ID": data.get("finding_id") or "",
        })
    frame = pd.DataFrame(rows)
    for column in EA_COLUMNS:
        frame[column] = frame[column].astype("Int64")
    return frame


def source_rows(context: RunContext, item_id: str) -> pd.DataFrame:
    moves = context.tables["movements"]
    held = {row for f in context.report["findings"] for row in f.get("held_rows", []) or []}
    held |= {e["row_id"] for f in context.report["findings"] if f["kind"] == "rule_row_hold" for e in f.get("evidence_rows", [])}
    frame = moves[moves["item_id"] == item_id].copy()
    frame["유형"] = frame["movement_type"].map(lambda v: MOVEMENT_LABEL.get(v, v))
    frame["수불 반영"] = frame["row_id"].map(lambda r: "보류(미반영)" if r in held else "반영")
    frame = frame.rename(columns={"row_id": "행 ID", "day": "일자", "raw_item": "원천 품목명", "unit": "단위", "quantity": "수량",
                                  "source_ref": "원천 전표", "approval_state": "승인 상태", "site_id": "사업장"})
    return frame[["행 ID", "일자", "유형", "원천 품목명", "단위", "수량", "원천 전표", "승인 상태", "수불 반영", "사업장"]].reset_index(drop=True)


def finding_lists(report: dict) -> tuple[list[dict], list[dict]]:
    rules = [f for f in report["findings"] if f["source"] == "rule"]
    ml = [f for f in report["findings"] if f["source"] != "rule"]
    return rules, ml


def finding_detail(context: RunContext, finding_id: str) -> dict:
    result = Toolbox(context).call("finding", {"finding_id": finding_id})
    report_finding = next(f for f in context.report["findings"] if f["finding_id"] == finding_id)
    return {"tool": result, "values": facts_of(result), "report": report_finding}


def candidate_frame(proposal: dict) -> pd.DataFrame:
    rows = []
    for candidate in proposal["payload"].get("candidates", []):
        row = {"순위": candidate["rank"], "품목 ID": candidate["item_id"], "품목명": candidate["name"],
               "유사도(확률 아님)": candidate["similarity"]}
        for key in CHECK_ORDER:
            check = candidate["checks"].get(key, {})
            row[CHECK_LABEL[key]] = RESULT_LABEL.get(check.get("result"), "-")
        row["승인 가능"] = "가능" if candidate["eligible"] else "불가(" + ", ".join(CHECK_LABEL.get(c, c) for c in candidate["conflicts"]) + " 충돌)"
        rows.append(row)
    return pd.DataFrame(rows)


def pending_frame(report: dict) -> pd.DataFrame:
    kinds = {"mapping": "품목 매핑", "conversion": "BOX→EA 환산"}
    return pd.DataFrame([{
        "제안 ID": entry["proposal_id"], "종류": kinds.get(entry["kind"], entry["kind"]),
        "상태": PROPOSAL_STATE.get(entry["state"], entry["state"]), "대상 행": ", ".join(entry["row_ids"]),
        "보류 사유": entry.get("hold_reason") or "",
    } for entry in report["pending_approvals"]])


def audit_frame(events: list[dict]) -> pd.DataFrame:
    rows = []
    for event in events:
        refs = event.get("input_refs") or {}
        rows.append({
            "순번": event["seq"], "시각": event["time"], "행위자": event["actor"], "도구": event["tool"],
            "단계": STATE_LABEL.get(event["state"], event["state"] or "-"), "결정": event["decision"] or "-",
            "사유": event["reason"] or "", "제안": refs.get("proposal_id", "") if isinstance(refs, dict) else "",
            "입력 참조": json.dumps(refs, ensure_ascii=False, default=str)[:200],
        })
    return pd.DataFrame(rows)


def decision_frame(decisions: list[dict]) -> pd.DataFrame:
    labels = {"approve": "승인", "reject": "거절", "hold": "보류"}
    return pd.DataFrame([{
        "결정 ID": d["decision_id"], "제안": d["proposal_id"], "결정": labels.get(d["decision"], d["decision"]),
        "후보": d.get("candidate_id") or "", "담당자": d["actor"], "근거": d["reason"], "시각": d.get("time", ""),
        "스크립트 대행": "예" if "스크립트 대행" in (d["actor"] or "") else "아니오",
    } for d in decisions])
