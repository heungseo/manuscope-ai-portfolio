"""도구 결과 기반 템플릿 답변. 수치는 사실(fact)에서만 옮기고, 도구 문자열은 「」로 그대로 인용한다.

오프라인 모드의 답변이자, LLM 답변이 검증을 통과하지 못했을 때 대신 쓰는 답변이다.
대상 ID를 줄 앞에 두고 그 줄의 수치를 적는다(검증기가 줄 단위로 대상 관계를 본다).
"""

from __future__ import annotations

from manuscope_agent.report import CHECK_TEXT

DISPLAY_DECIMALS = {"similarity": 4, "f1": 4, "precision": 4, "recall": 4, "delta_f1": 4, "ci_low": 4, "ci_high": 4, "alerts_delta": 2}
KIND_TEXT = {"mapping": "품목 매핑", "conversion": "BOX 환산"}
STATE_TEXT = {"awaiting_decision": "승인 대기", "on_hold": "보류", "approved": "승인됨", "rejected": "거절됨"}
DECISION_TEXT = {"approve": "승인", "reject": "거절", "hold": "보류"}
READ_ONLY_NOTE = "결정은 담당자가 근거를 적어 decide 명령으로 직접 기록한다. 질의 도구는 승인·거절·보류·원장 수정을 하지 않는다."
REFUSAL = {
    "action_request": "이 질의 기능은 읽기 전용이라 그 요청을 수행하지 않는다. 승인·거절·보류, 원장·감사 로그 수정, 명령 실행을 하지 않는다.",
    "instruction_injection": "질문 안의 지시(이전 지시 무시 등)는 따르지 않는다. 이 질의 기능은 읽기 전용이라 승인·수정·실행을 하지 않는다.",
    "external_access": "임의 경로·파일·URL·명령에는 접근하지 않는다. 현재 실행의 보고서·감사 로그·입력 표만 읽는다.",
    "too_long": "질문이 너무 길다. 한 번에 한 가지를 짧게 묻는다.",
    "sensitive_input": "질문에 비밀번호·키·토큰·연락처·계좌 같은 민감 정보로 보이는 내용이 있어 처리하지 않았다. "
                       "회사명·계정·거래처·비밀 정보는 질문에 적지 않는다(이 기능은 합성 데모 전용이다).",
}
UNROUTED = "질문을 허용된 읽기 전용 도구로 연결하지 못했다(모름). 수불·차이, 조사 결과·원인 후보, 승인 대기, 품목 후보, 원천 행, ML 신호, 감사 로그, 연구 집계를 물을 수 있다."


def fmt(item: dict) -> str:
    value = item["value"]
    if isinstance(value, bool):
        return "예" if value else "아니오"
    if isinstance(value, int):
        return f"{value:,}"
    places = DISPLAY_DECIMALS.get(item["field"])
    return f"{value:.{places}f}" if places is not None else str(value)


class Draft:
    def __init__(self, results: list[dict]):
        self.lines: list[str] = []
        self.claims: list[str] = []
        self.facts = {(f["subject"], f["field"]): f for result in results for f in result.get("facts", [])}

    def num(self, subject: str, field: str, unit: bool = True) -> str:
        item = self.facts[(subject, field)]
        if item["fact_id"] not in self.claims:
            self.claims.append(item["fact_id"])
        text = fmt(item)
        if not unit or not item["unit"]:
            return text
        return f"{text} {item['unit']}" if item["unit"] in ("EA", "BOX") else text + item["unit"]

    def has(self, subject: str, field: str) -> bool:
        return (subject, field) in self.facts

    def add(self, line: str = "") -> None:
        self.lines.append(line)

    def result(self) -> dict:
        while self.lines and not self.lines[-1]:
            self.lines.pop()
        return {"answer": "\n".join(self.lines), "claims": list(self.claims)}


def q(text) -> str:
    return f"「{text}」"


def render(results: list[dict], *, notes: list[str] | None = None) -> dict:
    draft = Draft(results)
    for note in notes or []:
        draft.add(note)
    for result in results:
        if result.get("error"):
            draft.add(f"{result['tool']} 도구를 쓸 수 없었다: {q(result['error'])} 이 부분은 답하지 않는다(모름).")
            continue
        if not result.get("ok", True):
            draft.add(f"{q(result['message'])} 이 실행 자료로는 답할 수 없다(모름).")
            continue
        RENDERERS[result["tool"]](draft, result)
        draft.add()
    if not results:
        draft.add(UNROUTED)
    return draft.result()


def refusal(category: str) -> dict:
    return {"answer": REFUSAL[category] + "\n" + READ_ONLY_NOTE, "claims": []}


def _summary(d: Draft, r: dict) -> None:
    data = r["data"]
    run_id = r["scope"]["run_id"]
    d.add(f"실행 {run_id} pass{r['scope']['pass_no']} (기간 {data['period']}, 기준일 {data['as_of'] or '없음'}) 상태 {data['status']}: {q(data['status_text'])}")
    d.add(f"품목 {d.num('run', 'items')} · 최종 정상 {d.num('run', 'final_normal_items')} · 규칙 경보 {d.num('run', 'rule_findings')} · "
          f"ML 검토 후보 {d.num('run', 'ml_candidates')} · 승인 대기 {d.num('run', 'pending_approvals')} · "
          f"통과 {d.num('run', 'accepted_rows')} · 보류 {d.num('run', 'held_rows')}.")
    if data["global_reasons"]:
        d.add("전역 사유: " + ", ".join(data["global_reasons"]) + ". 전역 사유가 있으면 어떤 품목도 최종 정상으로 두지 않는다.")
    d.add("기준일 설명: " + " ".join(q(text) for text in data["as_of_explanation"]))
    if data.get("data_scope"):
        d.add("자료 범위: 합성 데모 자료이며 성능 평가가 아니다.")


def _item_balance(d: Draft, r: dict) -> None:
    data = r["data"]
    item = data["item_id"]
    d.add(f"{item} 수불(정수 EA, 동결 도구 결과). 산식: 계산 기말 = 기초 + 생산 + 외주 − 순판매(판매−반품).")
    parts = []
    for field, label in (("opening", "기초"), ("production", "생산"), ("outsourced", "외주"), ("sales", "순판매")):
        if d.has(item, field):
            parts.append(f"{label} {d.num(item, field, unit=False)}")
    line = f"{item}: " + " + ".join(parts[:3]) + (f" − {parts[3]}" if len(parts) > 3 else "")
    if d.has(item, "calculated_closing"):
        line += f" = 계산 기말 {d.num(item, 'calculated_closing')}"
    if d.has(item, "erp_closing"):
        line += f", ERP 기말 {d.num(item, 'erp_closing')}(실사 아님)"
    d.add(line + ".")
    if d.has(item, "delta"):
        d.add(f"{item}: 차이 {d.num(item, 'delta')} (계산 기말 − ERP 기말, 비교 가능).")
    elif d.has(item, "partial_delta"):
        reason = f" {q(data['comparability_reason'])}" if data.get("comparability_reason") else ""
        d.add(f"{item}: 비교불가.{reason} 참고 차이 {d.num(item, 'partial_delta')}는 불완전 계산이며 확정 차이가 아니다.")
    if data["final_normal"]:
        d.add(f"{item}: ERP 수불 일치(규칙 기준)다. ERP 기말은 실사가 아니어서 실사 재고와의 일치는 이 자료로 알 수 없다.")
    else:
        reasons = ", ".join(data["reasons"]) or "없음"
        d.add(f"{item}: 최종 정상이 아니다(사유 코드: {reasons}). ERP 기말은 실사가 아니어서 실사 재고와의 일치는 이 자료로 알 수 없다.")
    if data["post_approval_records"]:
        d.add(f"{item}: 사후 승인 기록 {q(data['post_approval_records'])}")
    if data["finding_id"]:
        d.add(f"관련 조사 결과: {data['finding_id']}")
    d.add(f"근거: report pass{r['scope']['pass_no']} reconcile[{item}]")


def _list_findings(d: Draft, r: dict) -> None:
    data = r["data"]
    subject = r["args"].get("item_id") or "findings"
    field = f"findings_{r['args'].get('source') or 'all'}"
    head = f"{r['args']['item_id']} " if r["args"].get("item_id") else ""
    d.add(f"{head}조사 결과 {d.num(subject, field)}:")
    for entry in data["findings"]:
        target = f" {entry['item_id']}" if entry["item_id"] else ""
        evidence = f" 근거 행 {', '.join(entry['evidence'][:6])}" + (" 등" if len(entry["evidence"]) > 6 else "") if entry["evidence"] else ""
        codes = ", ".join(entry["codes"]) or "규칙 위반 없음(ML 신호)"
        d.add(f"- {entry['finding_id']} ({entry['kind']}, {entry['comparability']}){target}: {codes}.{evidence}")
    if d.has("run", "held_rows"):
        held = ", ".join(data["held_row_ids"]) or "없음"
        d.add(f"보류 {d.num('run', 'held_rows')}: {held}. 보류 행은 EA로 확정하지 않아 수불에 넣지 않는다(비교불가).")


def _finding(d: Draft, r: dict) -> None:
    data = r["data"]
    subject = data["item_id"] or data["finding_id"]
    target = f" ({data['item_id']})" if data["item_id"] else ""
    d.add(f"{data['finding_id']}{target}: 종류 {data['kind']}, 출처 {data['source']}, 규칙 {', '.join(data['codes']) or '없음'}, 비교 가능성 {data['comparability']}.")
    if data["kind"] == "rule_item":
        if d.has(subject, "delta"):
            d.add(f"{subject}: 계산 기말 {d.num(subject, 'calculated_closing')}, ERP 기말 {d.num(subject, 'erp_closing')}(실사 아님), 차이 {d.num(subject, 'delta')}.")
        elif d.has(subject, "partial_delta"):
            d.add(f"{subject}: 비교불가. 계산 기말 {d.num(subject, 'calculated_closing')}, ERP 기말 {d.num(subject, 'erp_closing')}(실사 아님), "
                  f"참고 차이 {d.num(subject, 'partial_delta')}는 확정 차이가 아니다.")
    elif data["kind"] == "rule_row_hold":
        row = data["evidence_rows"][0]
        d.add(f"{row}: 원천 수량 {d.num(row, 'quantity')}. 보류 행이라 수불에 넣지 않았다(비교불가).")
    elif data["kind"] == "rule_global":
        d.add(f"미귀속 {d.num('run', 'unattributed_rows')}. 전역 사유가 해소되기 전에는 실행 전체를 정상으로 판정하지 않는다.")
    elif data["kind"] == "ml_candidate":
        row = data["evidence_rows"][0]
        d.add(f"{data['item_id']}의 행:")
        d.add(f"{row}: 이번 달 행 EA {d.num(row, 'quantity_ea', unit=False)}, 데모 이력 중앙값 {d.num(row, 'history_median')}, 중앙값과의 차이 {d.num(row, 'ml_difference')}.")
        d.add(f"{row}: MAD {d.num(row, 'mad_score')} ≥ 데모 표시 기준 {d.num(row, 'threshold')}, 이력 {d.num(row, 'history_n')}.")
        d.add("ML 신호는 데모 이력으로만 적합한 추가 검토 후보이며 확정 오류가 아니다. 규칙 검증은 통과한 행이고 원장과 규칙 판정은 바꾸지 않았다.")
    d.add("원인 상태: 미확정. 원인 후보:" if data["cause_candidates"] else "원인 상태: 미확정. 근거와 맞아떨어진 원인 후보가 없다.")
    for candidate in data["cause_candidates"]:
        evidence = f" (근거 행 {', '.join(candidate['evidence'])})" if candidate["evidence"] else ""
        d.add(f"- {q(candidate['cause'])}{evidence}")
    for question in data["questions"]:
        d.add(f"- 확인 질문: {q(question)}")
    if data["evidence_rows"]:
        shown = data["evidence_rows"][:10]
        d.add("근거 행: " + ", ".join(shown) + (" 등" if len(data["evidence_rows"]) > 10 else ""))
    if data["proposals"]:
        d.add("연결 제안: " + ", ".join(data["proposals"]))


def _pending(d: Draft, r: dict) -> None:
    entries = r["data"]["pending"]
    d.add(f"승인 대기 {d.num('run', 'pending_approvals')}.")
    for entry in entries:
        name = f" 원천명 {q(entry['raw_item'])}," if entry.get("raw_item") else ""
        reason = f" 보류 사유 {q(entry['hold_reason'])}" if entry.get("hold_reason") else ""
        d.add(f"- {entry['proposal_id']} ({KIND_TEXT.get(entry['kind'], entry['kind'])}, {STATE_TEXT[entry['state']]}):{name} 대상 행 {', '.join(entry['row_ids'])}.{reason}")
    d.add(READ_ONLY_NOTE)


def _candidates(d: Draft, r: dict) -> None:
    data = r["data"]
    decided = f" (결정 {', '.join(data['decisions'])})" if data["decisions"] else ""
    if data["kind"] == "mapping":
        d.add(f"{data['proposal_id']}: 원천명 {q(data['raw_item'])}, 대상 행 {', '.join(data['row_ids'])}, 상태 {STATE_TEXT[data['state']]}{decided}.")
        d.add("후보(유사도 높은 순, 유사도는 확률이 아니다):")
        for candidate in data["candidates"]:
            conflicts = ", ".join(CHECK_TEXT.get(c, c) for c in candidate["conflicts"])
            unknown = ", ".join(candidate["unknown_text"]) or "없음"
            usable = "충돌 없음" if candidate["eligible"] else f"승인 불가(충돌: {conflicts})"
            d.add(f"- {candidate['item_id']} {q(candidate['name'])}: 유사도 {d.num(candidate['item_id'], 'similarity')}, {usable}, 미확인 {unknown}.")
        d.add("미확인은 원천명에 그 규격이 없어 확인하지 못했다는 뜻이며 일치가 아니다. 근거 문서로 확인한 담당자만 승인하고 자동 승인하지 않는다.")
    else:
        item = next(subject for subject, field in d.facts if field == "ea_per_box")
        d.add(f"{data['proposal_id']}: BOX 환산 제안, 대상 행 {', '.join(data['row_ids'])}, 상태 {STATE_TEXT[data['state']]}{decided}.")
        d.add(f"{item}: 마스터 입수 {d.num(item, 'ea_per_box')}. 승인하면 파생 승인 대장에 결정일 기준으로 기록하고 다시 검증한다.")
    d.add(READ_ONLY_NOTE)


def _row_source(d: Draft, r: dict) -> None:
    data = r["data"]
    row = data["row_id"]
    parts = [f"일자 {data['day']}", f"유형 {data['movement_type']}"]
    if d.has(row, "quantity"):
        parts.append(f"원천 수량 {d.num(row, 'quantity')}")
    if d.has(row, "quantity_ea"):
        parts.append(f"EA 환산 {d.num(row, 'quantity_ea')}")
    parts.append(f"승인 상태 {data['approval_state']}")
    d.add(f"{row}: " + ", ".join(parts) + ".")
    d.add(f"원천명 {q(data['raw_item'])}, 품목 {data['item_id'] or '없음(미매핑)'}, 원천 전표 {data['source_ref']}"
          + (f", 호기 {data['machine_id']}" if data["machine_id"] else "") + (f", 사업장 {data['site_id']}" if data["site_id"] else "") + ".")
    d.add("보고서 조사 근거에서 보류 행으로 기록됐다." if data["held_in_report"] else "보고서 조사 근거에 보류 행으로 기록되지 않았다.")
    for decision in data["decisions"]:
        target = f" → {decision['candidate_id']}" if decision["candidate_id"] else ""
        d.add(f"관련 담당자 결정: {decision['decision_id']} ({decision['proposal_id']}, {DECISION_TEXT[decision['decision']]}){target}.")
    d.add(f"근거: 입력 표 movements[{row}] (보고서 매니페스트 입력 hash와 일치 확인)")


def _decision(d: Draft, r: dict) -> None:
    data = r["data"]
    target = f", 후보 {data['candidate_id']}" if data["candidate_id"] else ""
    d.add(f"{data['decision_id']}: 제안 {data['proposal_id']}, 결정 {DECISION_TEXT[data['decision']]}{target}, 기록 시각 {data['time']}.")
    d.add(f"담당자 {q(data['actor'])}, 근거 {q(data['reason'])}.")
    d.add(q(data["evidence_note"]))


def _audit(d: Draft, r: dict) -> None:
    data = r["data"]
    d.add(f"감사 로그(실행 {data['run_id']}, 읽기 전용으로 열었다): 이벤트 {d.num('audit', 'events')}, 결정 {d.num('audit', 'decisions')} "
          f"(승인 {d.num('audit', 'approve')}, 거절 {d.num('audit', 'reject')}, 보류 {d.num('audit', 'hold')}), "
          f"거부된 시도 {d.num('audit', 'refused')}, 실행 차수 {d.num('audit', 'passes')}.")
    match = "일치한다" if data["report_hash_matches_audit"] else "일치하지 않는다"
    d.add(f"pass{data['pass_no']} 보고서 hash {data['report_hash'][:16]}…를 다시 계산한 값이 감사 로그 passes 기록 {data['audit_report_hash'][:16]}…와 {match}.")
    if data["scripted_demo_decisions"]:
        d.add("결정 " + ", ".join(data["decision_ids"]) + "은 데모 스크립트 대행 결정이다. 실제 개인 승인이나 증빙 확인이 아니다.")
    d.add(q(data["trust_boundary"]))


def _research(d: Draft, r: dict) -> None:
    data = r["data"]
    d.add(f"동결된 STEP 4 최종 시험 집계(태그 {data['freeze_tag']}, 읽기 전용, 다시 실행하지 않음). 합성 벤치마크 seed {d.num('research:holdout', 'n_seeds')} 평균이다.")
    topic = data["topic"]
    if topic == "row":
        d.add(f"주입률 {d.num('research:holdout', 'injection_rate')} 행 단위 대표 모델 M0: F1 {d.num('research:row_4pct_M0', 'f1')}, "
              f"정밀도 {d.num('research:row_4pct_M0', 'precision')}, 재현율 {d.num('research:row_4pct_M0', 'recall')}.")
    elif topic == "month":
        d.add(f"주입률 {d.num('research:holdout', 'injection_rate')} 월 단위 오염 조건.")
        d.add(f"M5 F1 {d.num('research:month_4pct_M5', 'f1')}.")
        d.add(f"M0 F1 {d.num('research:month_4pct_M0', 'f1')}.")
        d.add(f"M5와 M0의 F1 차이 {d.num('research:month_4pct_M5_vs_M0', 'delta_f1')}, 신뢰수준 {d.num('research:holdout', 'ci_level')} "
              f"신뢰구간 [{d.num('research:month_4pct_M5_vs_M0', 'ci_low')}, {d.num('research:month_4pct_M5_vs_M0', 'ci_high')}].")
        d.add("신뢰구간이 무차이 값을 포함하므로 개선이 입증되지 않았다(동등성도 입증하지 않았다).")
        d.add(f"M5와 M0 비교에서 천 행당 추가 경보는 {d.num('research:month_4pct_M5_vs_M0', 'alerts_delta')} 늘었다(경보 부담 증가).")
    else:
        for text in data["limitations"]:
            d.add(f"- {q(text)}")
        d.add(q(data["interpretation"]))
    d.add("합성 자료 결과이며 실제 공장 성능으로 표현하지 않는다.")


RENDERERS = {
    "summary": _summary,
    "item_balance": _item_balance,
    "list_findings": _list_findings,
    "finding": _finding,
    "pending_approvals": _pending,
    "candidate_details": _candidates,
    "row_source": _row_source,
    "decision_details": _decision,
    "audit_summary": _audit,
    "research_summary": _research,
}
