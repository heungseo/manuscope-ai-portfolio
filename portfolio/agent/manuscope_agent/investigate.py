"""근거 중심 조사. 실제 근거 행과 도구가 계산한 정수 EA만 쓰고 수치를 추정하지 않는다.

원인은 항상 미확정이다. 원인 후보는 근거 행과 계산 수치가 맞아떨어진 경우를 먼저 적는다.
비교할 수 없는 품목(기초·ERP 기말 없음, 보류 행 포함)은 차이를 원인 미확정과 구분해 비교불가로 둔다.
"""

from __future__ import annotations

import pandas as pd

from manuscope_agent.tables import is_missing, plain

EVIDENCE_COLUMNS = (
    "row_id", "day", "site_id", "machine_id", "movement_type", "raw_item", "item_id",
    "unit", "quantity", "source_ref", "approval_state",
)
GAP_REASONS = {"missing_opening", "missing_erp_closing", "held_rows"}
GLOBAL_REASONS = {"missing_table", "missing_column", "period_locked", "as_of_mismatch", "unattributed_hold", "unreadable_accepted"}

CODE_GUIDE = {
    "unapproved_mapping": (
        ["원천 품목명이 품목 마스터와 승인된 매핑으로 연결되지 않았다."],
        ["추천 후보 중 근거 문서(전표·사양서)로 확인되는 품목이 있는가?"],
    ),
    "negative_sale": (
        ["반품을 음수 판매로 입력", "판매 정정 전표를 음수로 입력"],
        ["원천 전표가 반품인가 판매 정정인가?", "반품이면 양수 return 행으로 다시 입력할 수 있는가?"],
    ),
    "unconfirmed_conversion": (
        ["현재 입수에 대한 환산 승인 누락", "포장 사양(입수) 변경"],
        ["현재 입수의 근거(포장 사양서·출고 기준)가 있는가?"],
    ),
    "conversion_conflict": (
        ["같은 입수에 승인과 거절이 함께 기록됨"],
        ["어느 결정이 유효한지 승인 대장에서 확인할 수 있는가?"],
    ),
    "unit_mismatch": (
        ["EA·BOX 외 단위 입력(오타 또는 중량 단위)"],
        ["원천 단위와 EA 환산 근거가 있는가?"],
    ),
    "missing_machine": (["생산 행의 호기 누락"], ["생산 일보에서 호기를 확인할 수 있는가?"]),
    "machine_site_conflict": (["호기·사업장·유효기간 불일치"], ["호기 이동 또는 사업장 입력 오류인가?"]),
    "machine_process_conflict": (["품목 공정과 호기 공정 불일치"], ["품목 매핑 또는 호기 입력 중 어느 쪽이 맞는가?"]),
    "duplicate_key": (["같은 row_id가 중복"], ["두 행이 같은 전표의 중복 입력인가?"]),
    "non_integer_quantity": (["수량이 정수가 아님"], ["원천 수량을 정수 EA로 확인할 수 있는가?"]),
    "negative_quantity": (["판매 외 이동의 음수 수량"], ["정정 전표를 음수로 입력했는가?"]),
    "non_positive_return": (["0 이하 반품"], ["반품 수량을 확인할 수 있는가?"]),
    "unknown_item": (["마스터에 없는 item_id"], ["신규 품목 등록이 필요한가?"]),
}


def evidence_row(raw: dict, ea=None) -> dict:
    row = {column: plain(raw.get(column)) for column in EVIDENCE_COLUMNS}
    if ea is not None:
        row["quantity_ea"] = int(ea)
    return row


def build_findings(*, validation, recon: pd.DataFrame | None, movements: pd.DataFrame, items: pd.DataFrame,
                   ml: dict | None, proposals: dict[str, dict]) -> list[dict]:
    findings = []
    findings.extend(_row_findings(validation, items, proposals))
    if recon is not None:
        findings.extend(_global_findings(validation, recon, movements))
        findings.extend(_item_findings(validation, recon, movements, items))
    if ml is not None:
        findings.extend(_ml_findings(ml, validation))
    return findings


def _row_findings(validation, items, proposals):
    issues = validation.issues
    if issues.empty:
        return []
    per_box = _per_box(items)
    held = {str(raw.get("row_id")): raw for raw in validation.held_movements.to_dict(orient="records")}
    out = []
    movement_issues = issues[(issues["table"] == "movements") & issues["row_id"].notna()]
    for row_id, part in movement_issues.groupby("row_id", sort=True):
        raw = held.get(str(row_id))
        if raw is None:
            continue
        codes = list(dict.fromkeys(part["issue_code"].tolist()))
        candidates, questions = [], []
        for code in codes:
            guide = CODE_GUIDE.get(code, (["규칙 위반의 원인 미확인"], ["원천 전표를 확인할 수 있는가?"]))
            candidates.extend({"cause": text, "evidence": [str(row_id)]} for text in guide[0])
            questions.extend(guide[1])
        item_id = None if is_missing(raw.get("item_id")) else str(raw.get("item_id"))
        linked = [pid for pid, proposal in proposals.items() if str(row_id) in proposal["payload"].get("row_ids", [])]
        numbers = {"quantity": plain(raw.get("quantity")), "unit": plain(raw.get("unit"))}
        if item_id and "unconfirmed_conversion" in codes and per_box.get(item_id):
            numbers["ea_per_box_master"] = per_box[item_id]
        out.append({
            "finding_id": f"F-ROW-{row_id}",
            "kind": "rule_row_hold",
            "source": "rule",
            "item_id": item_id,
            "rule": {"codes": codes, "messages": list(dict.fromkeys(part["message"].tolist()))},
            "evidence_rows": [evidence_row(raw)],
            "numbers": numbers,
            "comparability": "not_comparable",
            "comparability_reason": "보류 행은 EA로 확정하지 않아 수불에 넣지 않는다.",
            "cause_status": "unconfirmed",
            "cause_candidates": candidates,
            "questions": list(dict.fromkeys(questions)),
            "proposals": linked,
        })
    return out


def _global_findings(validation, recon, movements):
    reasons = [reason for reason in validation.global_reasons]
    if recon is not None and not recon.empty:
        extra = str(recon.iloc[0]["reasons"] or "").split(";")
        for reason in extra:
            if reason in GLOBAL_REASONS and reason not in reasons:
                reasons.append(reason)
    if not reasons:
        return []
    evidence = []
    if "unattributed_hold" in reasons:
        for raw in validation.held_movements.to_dict(orient="records"):
            if is_missing(raw.get("item_id")):
                evidence.append(evidence_row(raw))
    return [{
        "finding_id": "F-GLOBAL",
        "kind": "rule_global",
        "source": "rule",
        "item_id": None,
        "rule": {"codes": reasons, "messages": ["전역 사유가 있으면 어떤 품목도 최종 정상으로 두지 않는다."]},
        "evidence_rows": evidence,
        "numbers": {"unattributed_rows": len(evidence)},
        "comparability": "run_not_normal",
        "comparability_reason": "전역 사유가 해소되기 전에는 실행 전체를 정상으로 판정하지 않는다.",
        "cause_status": "unconfirmed",
        "cause_candidates": [{"cause": "품목이 정해지지 않은 행이 있어 어느 품목 수불에 속하는지 알 수 없다.", "evidence": [row["row_id"] for row in evidence]}] if evidence else [],
        "questions": ["품목 매핑 승인으로 귀속을 확정할 수 있는가?"] if evidence else [],
        "proposals": [],
    }]


def _item_findings(validation, recon, movements, items):
    per_box = _per_box(items)
    accepted = validation.accepted_movements
    period = validation.period
    unmapped = [raw for raw in validation.held_movements.to_dict(orient="records") if is_missing(raw.get("item_id"))]
    out = []
    for row in recon.to_dict(orient="records"):
        item_id = None if is_missing(row.get("item_id")) else str(row["item_id"])
        if item_id is None:
            continue
        reasons = [reason for reason in str(row.get("reasons") or "").split(";") if reason and reason not in GLOBAL_REASONS]
        if not reasons:
            continue
        numbers = {key: plain(row.get(key)) for key in ("opening", "production", "outsourced", "sales", "calculated_closing", "erp_closing", "delta")}
        gaps = [reason for reason in reasons if reason in GAP_REASONS or reason.startswith("snapshot") or reason in {"unconfirmed_snapshot", "stock_unit_mismatch", "duplicate_key", "ambiguous_item", "unknown_snapshot_item", "non_integer_quantity", "quantity_out_of_range"}]
        comparable = bool(row.get("complete")) and numbers["delta"] is not None and not gaps
        evidence = _item_evidence(item_id, accepted, validation.held_movements, period)
        candidates, questions = [], []
        if comparable and numbers["delta"]:
            candidates, questions = _delta_causes(item_id, numbers["delta"], accepted, unmapped, per_box.get(item_id))
        elif numbers["delta"]:
            candidates, questions = _held_causes(item_id, numbers["delta"], validation.held_movements, per_box.get(item_id))
        if "negative_closing" in reasons:
            candidates.append({"cause": "계산 기말이 음수다. 출고 과다 입력 또는 입고 누락", "evidence": []})
            questions.append("기간 중 입고 전표가 빠지지 않았는가?")
        finding = {
            "finding_id": f"F-ITEM-{item_id}",
            "kind": "rule_item",
            "source": "rule",
            "item_id": item_id,
            "rule": {"codes": reasons, "messages": []},
            "evidence_rows": evidence,
            "numbers": numbers,
            "expected": {"label": "계산 기말(기초+생산+외주-순판매)", "value_ea": numbers["calculated_closing"]},
            "observed": {"label": "ERP 기말(실사 아님)", "value_ea": numbers["erp_closing"]},
            "difference_ea": numbers["delta"] if comparable else None,
            "comparability": "comparable" if comparable else "not_comparable",
            "comparability_reason": "" if comparable else "비교불가: " + ", ".join(gaps or ["계산 기말 또는 ERP 기말 없음"]),
            "cause_status": "unconfirmed",
            "cause_candidates": candidates,
            "questions": list(dict.fromkeys(questions)),
            "post_approval_records": plain(row.get("post_approval_records")) or "",
            "proposals": [],
        }
        if not comparable and numbers["delta"] is not None:
            finding["partial_delta_ea"] = numbers["delta"]
        out.append(finding)
    return out


def _held_causes(item_id, partial, held, per_box):
    """비교불가 품목. 참고 차이와 보류 행의 원천 수량(BOX는 마스터 입수 곱)이 같으면 적는다. 차이를 확정하지 않는다."""
    size = abs(int(partial))
    candidates, questions = [], []
    for raw in held.to_dict(orient="records"):
        if str(raw.get("item_id")) != item_id:
            continue
        quantity = plain(raw.get("quantity"))
        if not isinstance(quantity, int) or isinstance(quantity, bool):
            continue
        unit = raw.get("unit")
        amount = abs(quantity) * per_box if unit == "BOX" and per_box else abs(quantity)
        if amount == size:
            basis = f"{abs(quantity):,} BOX × 입수 {per_box}" if unit == "BOX" and per_box else f"{quantity:,} {unit}"
            candidates.append({
                "cause": f"참고 차이 {size:,} EA가 보류 행 {raw['row_id']}({raw.get('movement_type')} {basis})와 같다. 보류 해소 뒤 다시 비교할 후보",
                "evidence": [str(raw["row_id"])],
            })
            questions.append(f"{raw['row_id']}의 보류 사유를 해소한 뒤 다시 검증했는가?")
    return candidates, questions


def _delta_causes(item_id, delta, accepted, unmapped, per_box):
    size = abs(int(delta))
    direction = "계산 기말이 ERP 기말보다" + (f" {size:,} EA 많다" if delta > 0 else f" {size:,} EA 적다")
    candidates, questions = [], []
    rows = [raw for raw in accepted.to_dict(orient="records") if str(raw.get("item_id")) == item_id]
    for raw in rows:
        ea = raw.get("quantity_ea")
        if not is_missing(ea) and int(ea) == size:
            kind = raw.get("movement_type")
            candidates.append({
                "cause": f"{direction}. 차이가 {raw['row_id']}({kind} {int(ea):,} EA)와 같다. ERP 미반영 또는 원장 중복 입력 후보",
                "evidence": [str(raw["row_id"])],
            })
            questions.append(f"{raw['row_id']}의 원천 전표 {raw.get('source_ref')}가 ERP에 반영되었는가?")
    by_raw = {}
    for raw in unmapped:
        quantity = raw.get("quantity")
        if is_missing(quantity) or not isinstance(plain(quantity), int):
            continue
        by_raw.setdefault(str(raw.get("raw_item")), []).append(raw)
        if int(quantity) == size:
            candidates.append({
                "cause": f"{direction}. 차이가 미매핑 행 {raw['row_id']}({raw.get('movement_type')} {int(quantity):,} {raw.get('unit')}, 원천명 '{raw.get('raw_item')}')와 같다. 매핑 승인 뒤 해소될 수 있는 후보",
                "evidence": [str(raw["row_id"])],
            })
    for name, members in by_raw.items():
        if len(members) < 2:
            continue
        total = sum(int(raw["quantity"]) for raw in members)
        if total == size:
            ids = [str(raw["row_id"]) for raw in members]
            candidates.append({
                "cause": f"{direction}. 차이가 원천명 '{name}' 미매핑 행 {len(ids)}개의 합 {total:,}과 같다. 매핑 승인 뒤 해소될 수 있는 후보",
                "evidence": ids,
            })
    if per_box and size % per_box == 0:
        candidates.append({"cause": f"{direction}. 차이가 입수 {per_box}의 {size // per_box:,}배다. BOX/EA 환산 확인 후보", "evidence": []})
    candidates.append({"cause": f"{direction}. ERP 기말 입력 오류 또는 원장에 없는 이동(미등록 전표) 후보", "evidence": []})
    questions.append("ERP 기말 재고 산출 근거(재고 수불부)를 원장과 대조했는가?")
    return candidates, questions


def _item_evidence(item_id, accepted, held, period):
    rows = []
    for raw in accepted.to_dict(orient="records"):
        if str(raw.get("item_id")) == item_id:
            rows.append(evidence_row(raw, None if is_missing(raw.get("quantity_ea")) else raw.get("quantity_ea")))
    for raw in held.to_dict(orient="records"):
        if str(raw.get("item_id")) == item_id:
            entry = evidence_row(raw)
            entry["held"] = True
            rows.append(entry)
    return sorted(rows, key=lambda row: (str(row.get("day")), str(row.get("row_id"))))


def _ml_findings(ml, validation):
    accepted = {str(raw.get("row_id")): raw for raw in validation.accepted_movements.to_dict(orient="records")}
    out = []
    for candidate in ml.get("candidates", []):
        raw = accepted.get(candidate["row_id"], {})
        ratio = candidate["quantity_ea"] / candidate["history_median_ea"] if candidate["history_median_ea"] else None
        causes = []
        if ratio is not None and 8.0 <= ratio <= 12.0:
            causes.append({"cause": f"이력 중앙값의 약 {ratio:.1f}배. 자릿수 입력 오류(×10) 후보", "evidence": [candidate["row_id"]]})
        elif ratio is not None and 0.08 <= ratio <= 0.125:
            causes.append({"cause": f"이력 중앙값의 약 {ratio:.2f}배. 자릿수 입력 오류(÷10) 후보", "evidence": [candidate["row_id"]]})
        causes.append({"cause": "실제 증산·대량 출고 등 정상 변동 가능성", "evidence": []})
        out.append({
            "finding_id": f"F-ML-{candidate['row_id']}",
            "kind": "ml_candidate",
            "source": "ml_demo",
            "item_id": candidate["item_id"],
            "rule": {"codes": [], "messages": ["규칙 검증을 통과한 행이다. ML 신호는 추가 검토 요청일 뿐이다."]},
            "ml_signal": {key: candidate[key] for key in ("mad_score", "mad_driver", "if_score", "threshold", "history_n")},
            "evidence_rows": [evidence_row(raw, candidate["quantity_ea"])] if raw else [],
            "numbers": {"quantity_ea": candidate["quantity_ea"]},
            "expected": {"label": "데모 이력 중앙값(EA)", "value_ea": candidate["history_median_ea"]},
            "observed": {"label": "이번 달 행 EA", "value_ea": candidate["quantity_ea"]},
            "difference_ea": candidate["difference_ea"],
            "comparability": "comparable",
            "comparability_reason": "",
            "cause_status": "unconfirmed",
            "cause_candidates": causes,
            "questions": [f"{candidate['row_id']}의 원천 전표 {raw.get('source_ref') if raw else ''} 수량이 맞는가?"],
            "ledger_changed": False,
            "proposals": [],
        })
    return out


def _per_box(items: pd.DataFrame) -> dict[str, int]:
    out = {}
    for raw in items.to_dict(orient="records"):
        value = raw.get("ea_per_box")
        if is_missing(value) or is_missing(raw.get("item_id")):
            continue
        try:
            out[str(raw["item_id"])] = int(value)
        except (TypeError, ValueError):
            continue
    return out
