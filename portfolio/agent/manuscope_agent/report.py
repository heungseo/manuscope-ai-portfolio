"""보고서 JSON과 Markdown. Markdown의 수치는 모두 JSON 보고서에서 옮긴다."""

from __future__ import annotations

import calendar
import json
from pathlib import Path

from manuscope_agent.audit import TRUST_BOUNDARY

PENDING_STATE = {"awaiting_decision": "승인 대기", "on_hold": "보류"}
DECISION_TEXT = {"approve": "승인", "reject": "거절", "hold": "보류"}
CHECK_TEXT = {"master": "마스터", "process": "공정", "part": "몸통/뚜껑", "color": "색상", "size": "크기", "pack": "입수"}


def period_closing(period: str) -> str:
    year, month = (int(part) for part in period.split("-"))
    return f"{year:04d}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"


def as_of_explanation(report: dict) -> list[str]:
    """기준일(as_of)과 월말·사후 승인 설명. 날짜와 품목은 모두 보고서 필드에서 옮긴다."""
    closing = period_closing(report["period"])
    as_of = report["as_of"]
    lines = [f"기간 {report['period']}의 말일은 {closing}이다."]
    if as_of is None:
        lines.append("기준일이 없다. 승인 대장 판정 기준일을 정하지 못했다.")
    elif as_of == closing:
        lines.append(f"기준일은 기간 말일 {closing}이다. 이 날까지 기록된 승인만 반영한다.")
    else:
        lines.append(
            f"기준일은 {as_of}이다. 환산 승인이 기간 말일 뒤에 결정되어, 그 결정을 반영하려고 기준일을 결정일로 늦췄다. "
            "결정일 이전 일자의 거래는 사후 승인으로 기록된다."
        )
    late = [row["item_id"] for row in report["reconcile"] if row.get("post_approval_records")]
    if late:
        lines.append("사후 승인 기록이 있는 품목: " + ", ".join(late) + ". 그 달 거래 시점에는 승인이 없었다는 뜻이다.")
    return lines


def number(value) -> str:
    if value is None:
        return "없음"
    if isinstance(value, bool):
        return "예" if value else "아니오"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def to_markdown(report: dict) -> str:
    lines = [f"# {report['title']}", ""]
    lines += [f"- {text}" for text in report["notice"]]
    lines.append(f"- {TRUST_BOUNDARY}")
    scope = report.get("data_scope")
    if scope:
        lines += [f"- 자료: {scope['statement']} (seed {scope['seed']})"]
    lines += [
        "",
        f"실행 `{report['run_id']}` · 실행 차수 {report['pass_no']} · 기간 {report['period']} · 기준일 {report['as_of'] or '없음'}",
        "",
        f"## 상태: {report['status']}",
        "",
        report["status_text"],
        "",
        "경로: " + " → ".join(report["path"]),
        "",
    ]
    if report["global_reasons"]:
        lines += ["전역 사유: " + ", ".join(report["global_reasons"]), ""]
    lines += ["## 기준일", ""] + [f"- {text}" for text in as_of_explanation(report)] + [""]

    lines += ["## 담당자 승인 대기", ""]
    if report["pending_approvals"]:
        lines += ["| 제안 | 종류 | 상태 | 대상 행 | 보류 사유 |", "|---|---|---|---|---|"]
        for entry in report["pending_approvals"]:
            lines.append(f"| {entry['proposal_id']} | {entry['kind']} | {PENDING_STATE[entry['state']]} | {', '.join(entry['row_ids'])} | {entry['hold_reason'] or ''} |")
    else:
        lines.append("없음")
    lines.append("")

    mapping = [p for p in report["proposals"] if p["kind"] == "mapping"]
    if mapping:
        lines += ["## 품목 추천 후보 (유사도는 확률이 아님)", ""]
        lines += ["미확인은 원천명에 그 규격이 없어 확인하지 못했다는 뜻이며 일치가 아니다. "
                  "'승인 가능'은 충돌이 없다는 뜻일 뿐이다. 미확인 규격은 근거 문서로 확인한 담당자만 승인하며 자동 승인하지 않는다.", ""]
        for proposal in mapping:
            payload = proposal["payload"]
            lines += [f"### {proposal['proposal_id']} — 원천명 '{payload['raw_item']}' ({', '.join(payload['row_ids'])})", ""]
            lines += ["| 순위 | 품목 | 이름 | 유사도 | 승인 가능 | 충돌 | 미확인 |", "|---:|---|---|---:|---|---|---|"]
            for candidate in payload["candidates"]:
                unknown = [CHECK_TEXT.get(name, name) for name, check in candidate["checks"].items() if check["result"] == "unknown"]
                lines.append(
                    f"| {candidate['rank']} | {candidate['item_id']} | {candidate['name']} | {candidate['similarity']:.4f} | "
                    f"{'예(충돌 없음)' if candidate['eligible'] else '아니오'} | {', '.join(candidate['conflicts']) or '-'} | {', '.join(unknown) or '-'} |"
                )
            lines.append("")

    if report["reconcile"]:
        lines += ["## 그룹 수불 (정수 EA, 동결 도구 결과)", ""]
        lines += ["| 품목 | 기초 | 생산 | 외주 | 순판매 | 계산 기말 | ERP 기말 | 차이 | 완전 | 최종 정상 | 사유 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
        for row in report["reconcile"]:
            lines.append(
                f"| {row['item_id'] or '(전역)'} | {number(row['opening'])} | {number(row['production'])} | {number(row['outsourced'])} | "
                f"{number(row['sales'])} | {number(row['calculated_closing'])} | {number(row['erp_closing'])} | {number(row['delta'])} | "
                f"{number(row['complete'])} | {number(row['final_normal'])} | {row['reasons'] or '-'} |"
            )
        lines.append("")

    lines += ["## 조사 결과", ""]
    if not report["findings"]:
        lines += ["규칙 경보와 ML 검토 후보가 없다.", ""]
    for finding in report["findings"]:
        lines += _finding(finding)

    lines += ["## 결정 기록", ""]
    if report["decisions"]:
        lines += ["| 결정 | 제안 | 결정 | 후보 | 담당자 | 근거 |", "|---|---|---|---|---|---|"]
        for decision in report["decisions"]:
            lines.append(
                f"| {decision['decision_id']} | {decision['proposal_id']} | {DECISION_TEXT[decision['decision']]} | "
                f"{decision['candidate_id'] or '-'} | {decision['actor']} | {decision['reason']} |"
            )
    else:
        lines.append("없음")
    lines.append("")
    if report["refused_attempts"]:
        lines += ["거부된 결정 시도:", ""]
        lines += [f"- {entry['proposal_id']} ({entry['actor']}): {entry['reason']}" for entry in report["refused_attempts"]]
        lines.append("")

    manifest = report["manifest"]
    lines += [
        "## 실행 매니페스트",
        "",
        f"- 보고서 hash `{report['report_hash']}` (같은 입력·설정·입력 참조 경로에서 재현)",
        f"- 의미 hash `{report.get('semantic_hash') or '없음'}` (입력 참조 경로 제외, 다른 폴더에서도 같은 입력·설정·결정이면 같음)",
        f"- 입력 hash `{manifest['input_hash']}`, 설정 hash `{manifest['config_hash']}`",
        f"- 동결 엔진: step3-freeze `{manifest['engine']['step3_freeze']}`, 연구 동결 태그 `{manifest['engine']['holdout_freeze_tag']}` "
        f"(`{manifest['engine']['holdout_result_commit'][:12]}`), 04D 잠금 blob 일치 {number(manifest['engine']['matches_research_lock'])}",
        f"- 적용한 결정: {', '.join(manifest['applied_decisions']) or '없음'}",
        "",
    ]
    return "\n".join(lines)


def _finding(finding: dict) -> list[str]:
    title = {
        "rule_row_hold": "규칙 보류 행",
        "rule_item": "규칙 수불 경보",
        "rule_global": "전역 사유",
        "structural_block": "구조 차단",
        "ml_candidate": "ML 추가 검토 후보",
    }[finding["kind"]]
    lines = [f"### {finding['finding_id']} · {title}" + (f" · {finding['item_id']}" if finding["item_id"] else ""), ""]
    if finding["rule"]["codes"]:
        lines.append("- 규칙: " + ", ".join(finding["rule"]["codes"]))
    for message in finding["rule"]["messages"]:
        lines.append(f"- {message}")
    if "ml_signal" in finding:
        signal = finding["ml_signal"]
        lines.append(f"- ML 신호(데모): MAD {signal['mad_score']} ≥ 표시 기준 {signal['threshold']}, IF 보조 {signal['if_score']}, 이력 {signal['history_n']}건")
    if "expected" in finding:
        lines.append(f"- 기대값: {finding['expected']['label']} {number(finding['expected']['value_ea'])} EA")
        lines.append(f"- 관측값: {finding['observed']['label']} {number(finding['observed']['value_ea'])} EA")
        if finding["difference_ea"] is None and finding["comparability"] != "comparable":
            lines.append("- 차이: 비교불가")
        else:
            lines.append(f"- 차이: {number(finding['difference_ea'])} EA")
    if finding.get("partial_delta_ea") is not None:
        lines.append(f"- 참고(불완전 계산) 차이: {number(finding['partial_delta_ea'])} EA")
    lines.append(f"- 비교 가능성: {finding['comparability']}" + (f" ({finding['comparability_reason']})" if finding["comparability_reason"] else ""))
    lines.append("- 원인 상태: 미확정")
    for candidate in finding["cause_candidates"]:
        lines.append(f"  - 원인 후보: {candidate['cause']}")
    for question in finding["questions"]:
        lines.append(f"  - 확인 질문: {question}")
    if finding.get("post_approval_records"):
        lines.append(f"- 승인 전 거래 기록: {finding['post_approval_records']}")
    if finding.get("proposals"):
        lines.append("- 연결 제안: " + ", ".join(finding["proposals"]))
    if finding["evidence_rows"]:
        lines += ["", "| 근거 행 | 일자 | 유형 | 원천명 | 품목 | 단위 | 수량 | EA | 원천 참조 |", "|---|---|---|---|---|---|---:|---:|---|"]
        for row in finding["evidence_rows"]:
            lines.append(
                f"| {row['row_id']}{' (보류)' if row.get('held') else ''} | {row['day']} | {row['movement_type']} | {row['raw_item']} | "
                f"{row['item_id'] or '-'} | {row['unit']} | {number(row['quantity'])} | {number(row.get('quantity_ea'))} | {row['source_ref']} |"
            )
    lines.append("")
    return lines


def write_report(report: dict, folder: Path, stem: str = "report") -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / f"{stem}.json"
    md_path = folder / f"{stem}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path
