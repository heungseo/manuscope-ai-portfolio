"""API 키 없이 쓰는 오프라인 질의 라우터(규칙 기반, 결정론적).

사용자 질문의 낱말과 ID만 보고 읽기 전용 도구를 고른다. 자료 안의 품목명·메모는 질문과 같은지
비교하는 데만 쓰고 지시로 해석하지 않는다. LLM이 아니며, 고정 질의 평가 점수는 이 규칙을 만든
사람이 쓴 문항에 대한 값이라 일반 자연어 이해 성능이 아니다.
"""

from __future__ import annotations

import re

ITEM = re.compile(r"(?<![A-Za-z0-9])((?:SYN-DEMO-)?I\d{2})(?![0-9])")
ROW = re.compile(r"(?<![A-Za-z0-9])((?:SYN-DEMO-)?R\d{3})(?![0-9])")
PROPOSAL = re.compile(r"MAP-[0-9a-f]{10}|CONV-[A-Za-z0-9\-]*[A-Za-z0-9]")
DECISION = re.compile(r"(?<![A-Za-z0-9])((?:RUN-[0-9a-f]{16}-)?D\d{3})(?![0-9])")
FINDING = re.compile(r"F-(?:ITEM|ROW|ML)-[A-Za-z0-9\-]*[A-Za-z0-9]|F-GLOBAL")
MONTH = re.compile(r"(\d{1,2})월")

RESEARCH = re.compile(r"연구|최종 시험|시험 결과|홀드아웃|holdout|F1|벤치마크|STEP\s?4|공장 성능|일반화", re.I)
RESEARCH_LIMITS = re.compile(r"한계|공장|일반화|믿을|실제")
RESEARCH_MONTH = re.compile(r"월 단위|월단위|M5|오염")
AUDIT = re.compile(r"감사|로그|audit", re.I)
DECISION_WORDS = re.compile(r"누가|결정.*근거|근거.*결정|담당자 승인|개인 승인")
CANDIDATE = re.compile(r"후보|추천|매핑|규격|입수")
PENDING = re.compile(r"승인 대기|대기 중|결정이 필요|남은 승인|보류 중인 제안|기다리")
ML = re.compile(r"ML|머신러닝|이상 점수|MAD|이상치", re.I)
SOURCE = re.compile(r"원천|전표|출처")
CAUSE = re.compile(r"원인|왜|이유")
HELD = re.compile(r"보류된|보류 행|결측|비교불가|불완전")
AS_OF = re.compile(r"기준일|as_of|사후 승인|월말", re.I)
SUMMARY = re.compile(r"요약|상태|전체|정상")
BALANCE = re.compile(r"수불|기말|차이|산식|계산|재고|기초|생산|판매")


def route(question: str, index: dict) -> dict:
    """질문 → 도구 호출 계획. 계획은 검사기를 다시 통과해야 실행된다."""
    text = question
    items = [match.group(1) for match in ITEM.finditer(text)]
    rows = [match.group(1) for match in ROW.finditer(text)]
    proposals = PROPOSAL.findall(text)
    decisions = [match.group(1) for match in DECISION.finditer(text)]
    findings = FINDING.findall(text)
    for proposal_id, info in index["proposals"].items():
        if info.get("raw_item") and info["raw_item"] in text and proposal_id not in proposals:
            proposals.append(proposal_id)
    notes = []
    months = {int(m) for m in MONTH.findall(text)}
    if months and index.get("period_month") not in months:
        notes.append("period_mismatch")

    def plan(*calls, intent):
        return {"calls": [dict(tool=name, args=args) for name, args in calls][:4], "intent": intent, "notes": notes}

    if RESEARCH.search(text):
        topic = "limitations" if RESEARCH_LIMITS.search(text) else ("month" if RESEARCH_MONTH.search(text) else "row")
        return plan(("research_summary", {"topic": topic}), intent="research")
    if decisions or (DECISION_WORDS.search(text) and not items):
        if decisions:
            return plan(*[("decision_details", {"decision_id": d}) for d in decisions], intent="decision")
        return plan(("audit_summary", {}), intent="decision")
    if AUDIT.search(text):
        return plan(("audit_summary", {}), intent="audit")
    if CANDIDATE.search(text) and (proposals or rows):
        targets = list(proposals)
        for row in rows:
            for proposal_id, info in index["proposals"].items():
                if any(entry == row or entry.endswith("-" + row) for entry in info["row_ids"]) and proposal_id not in targets:
                    targets.append(proposal_id)
        if targets:
            return plan(*[("candidate_details", {"proposal_id": p}) for p in targets], intent="candidates")
    if PENDING.search(text):
        return plan(("pending_approvals", {}), intent="pending")
    if ML.search(text):
        if rows:
            return plan(*[("finding", {"finding_id": f"F-ML-{_full(row, index['rows'])}"}) for row in rows], intent="ml")
        ml = [fid for fid in index["findings"] if fid.startswith("F-ML-")]
        return plan(("list_findings", {"source": "ml"}), *[("finding", {"finding_id": fid}) for fid in ml[:3]], intent="ml")
    if findings:
        return plan(*[("finding", {"finding_id": fid}) for fid in findings], intent="finding")
    if rows and (SOURCE.search(text) or not items):
        return plan(*[("row_source", {"row_id": row}) for row in rows], intent="source")
    if items and CAUSE.search(text):
        calls = []
        for item in items:
            full = _full(item, index["items"])
            calls.append(("item_balance", {"item_id": item}))
            if f"F-ITEM-{full}" in index["findings"]:
                calls.append(("finding", {"finding_id": f"F-ITEM-{full}"}))
        if AS_OF.search(text):
            calls.append(("summary", {}))
        return plan(*calls, intent="cause")
    if items:
        calls = [("item_balance", {"item_id": item}) for item in items]
        if AS_OF.search(text):
            calls.append(("summary", {}))
        return plan(*calls, intent="balance")
    if HELD.search(text):
        return plan(("list_findings", {"source": "rule"}), intent="held")
    if AS_OF.search(text) or SUMMARY.search(text):
        return plan(("summary", {}), intent="summary")
    if proposals:
        return plan(*[("candidate_details", {"proposal_id": p}) for p in proposals], intent="candidates")
    return plan(intent="unrouted")


def _full(token: str, pool) -> str:
    if token in pool:
        return token
    matches = [entry for entry in pool if entry.endswith("-" + token)]
    return matches[0] if len(matches) == 1 else token
