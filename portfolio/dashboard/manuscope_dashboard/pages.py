"""대시보드 7개 화면. 자료는 service·data·research 모듈에서만 읽고, 쓰기는 Session.decide/resume뿐이다."""

from __future__ import annotations

import json
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from manuscope_agent.demo_data import DEMO_SEED
from manuscope_agent.qa_eval import QUESTIONS
from manuscope_agent.qa_tools import LIMITATIONS
from manuscope_dashboard import data, research, theme
from manuscope_agent.qa import REDACTED_QUESTION, contains_sensitive
from manuscope_dashboard.service import (
    INPUT_CHANGED,
    SENSITIVE_DECISION,
    SENSITIVE_NOTICE,
    DashboardRefused,
    Session,
    new_nonce,
)

PAGES = (
    "종합현황",
    "재고 수불 분석",
    "이상탐지 및 조사",
    "품목 추천과 담당자 승인",
    "AI 자연어 질의",
    "머신러닝 연구 성과",
    "감사 기록 및 보고서",
)
EXAMPLE_IDS = ("Q01", "Q03", "Q04", "Q08", "Q09", "Q11", "Q14", "Q16")
CHART_FONT = "Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif"
NUMBER = st.column_config.NumberColumn


def header(title: str, subtitle: str, session: Session | None, context=None) -> None:
    meta = ""
    badge = ""
    if session is not None and context is not None:
        report = context.report
        text, tone = data.STATUS_BADGE.get(report["status"], (report["status"], "neutral"))
        badge = theme.badge(text, tone)
        meta = (f"세션 {escape(session.session_id)} · {escape(session.meta['label'])}<br>"
                f"실행 {escape(context.run_id)} · 실행 차수 {context.pass_no}<br>"
                f"기간 {escape(report['period'])} · 기준일(as_of) {escape(str(report['as_of']))}")
    st.markdown(
        f'<div class="ms-header"><div><h1>{escape(title)}</h1><div class="sub">{escape(subtitle)}</div></div>'
        f'<div class="meta">{badge}<div style="margin-top:0.35rem">{meta}</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="ms-flags" aria-label="데모 범위">'
        f'<span class="ms-flag teal">합성 데모 자료(seed {DEMO_SEED})</span>'
        '<span class="ms-flag teal">오프라인 · 외부 LLM 미사용</span>'
        '<span class="ms-flag orange">실데이터 성능 미측정</span>'
        '<span class="ms-flag">로컬 데모 · 인증 미구현 · 감사 로그는 앱 수준 기록</span></div>',
        unsafe_allow_html=True,
    )
    if session is not None and not session.inputs_unchanged():
        st.markdown(theme.callout(INPUT_CHANGED, "danger"), unsafe_allow_html=True)


def card(title: str, body_html: str) -> None:
    st.markdown(f'<div class="ms-card"><h3>{escape(title)}</h3>{body_html}</div>', unsafe_allow_html=True)


def styled(chart: alt.Chart) -> alt.Chart:
    return chart.configure(font=CHART_FONT).configure_axis(labelColor=theme.INK, titleColor=theme.MUTED, gridColor="#E5EAF1") \
        .configure_view(strokeWidth=0).configure_legend(labelColor=theme.INK, titleColor=theme.MUTED)


# ---------------------------------------------------------------- 1. 종합현황
def page_overview(session: Session, context) -> None:
    report = context.report
    header("종합현황", "선택한 실행 차수의 상태·핵심 지표·처리 경로", session, context)
    st.markdown(theme.kpi_grid(data.kpis(report)), unsafe_allow_html=True)
    st.markdown(theme.callout(f"출처: pass{context.pass_no}.json (보고서 hash {report['report_hash'][:16]}…, 감사 로그 기록과 대조 완료). "
                              "화면 수치는 보고서 summary·pending_approvals 값을 그대로 읽는다.", "info"), unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        text, tone = data.STATUS_BADGE.get(report["status"], (report["status"], "neutral"))
        card("상태 전환 경로", theme.path_html(report["path"], data.STATE_LABEL, data.ALL_STATES)
             + f'<p class="ms-note" style="margin-top:0.7rem">이번 차수 경로: {" → ".join(escape(data.STATE_LABEL.get(s, s)) for s in report["path"])}</p>'
             + f'<p style="margin:0.3rem 0 0 0">{theme.badge(text, tone)} <span class="ms-note">{escape(report["status_text"])}</span></p>')
        reasons = report.get("global_reasons") or []
        if reasons:
            st.markdown(theme.callout("전역 사유: " + ", ".join(data.REASON_LABEL.get(r, r) for r in reasons)
                                      + ". 전역 사유가 있으면 어떤 품목도 최종 정상으로 두지 않으므로 최종 정상이 0일 수 있다.", "warn"), unsafe_allow_html=True)
        rules, ml = data.finding_lists(report)
        split = pd.DataFrame([{"구분": "규칙 경보", "건수": len(rules)}, {"구분": "ML 검토 후보", "건수": len(ml)}])
        chart = alt.Chart(split).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("건수:Q", title="건수", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("구분:N", title=None, sort=None, scale=alt.Scale(paddingInner=0.35)),
            color=alt.Color("구분:N", scale=alt.Scale(domain=["규칙 경보", "ML 검토 후보"], range=[theme.RED, "#C2410C"]), legend=None),
            tooltip=["구분", "건수"],
        ).properties(height=130, title="조사 결과 구분(규칙 판정과 ML 신호는 별개)")
        st.altair_chart(styled(chart), width="stretch")
    with right:
        passes = pd.DataFrame([{"차수": p["pass_no"], "상태": data.STATUS_BADGE.get(p["status"], (p["status"],))[0],
                                "시각": p["time"], "보고서 hash": p["report_hash"][:16] + "…"} for p in session.passes()])
        st.markdown("##### 실행 차수 기록")
        st.dataframe(passes, hide_index=True, width="stretch")
        st.markdown("##### 승인 대기·보류 제안")
        pending = data.pending_frame(report)
        if pending.empty:
            st.markdown(theme.callout("승인 대기 제안이 없다.", "ok"), unsafe_allow_html=True)
        else:
            st.dataframe(pending, hide_index=True, width="stretch")
    st.caption(" · ".join(report["notice"]))


# ---------------------------------------------------------------- 2. 재고 수불
def page_balance(session: Session, context) -> None:
    report = context.report
    header("재고 수불 분석", "품목별 기초 + 생산 + 외주 − 순판매 = 계산 기말, ERP 기말과의 차이", session, context)
    frame = data.balance_frame(context)
    st.markdown(theme.callout(
        f"산식: 계산 기말 = 기초 + 생산 + 외주 − 순판매(판매 − 반품), 단위 EA(정수). 차이 = 계산 기말 − ERP 기말 "
        f"(양수면 원장 계산이 ERP보다 많음). 기간 {report['period']} 한 달, 분모는 품목 {len(frame)}개. "
        "보류 행이 있어 수불이 불완전한 품목은 '비교불가'로 두고 참고 차이만 보인다. ERP 기말은 실사 재고가 아니다.", "info"),
        unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    with c1:
        only_delta = st.toggle("차이·비교불가 품목만", value=False, key="bal_only_delta")
    with c2:
        status = st.multiselect("비교 상태", ["비교 가능", "비교불가"], default=["비교 가능", "비교불가"], key="bal_status")
    with c3:
        order = st.selectbox("정렬", ["품목 ID", "차이 큰 순(절댓값)", "계산 기말 큰 순"], key="bal_sort")
    view = frame[frame["비교"].isin(status)].copy()
    if only_delta:
        view = view[(view["차이"].fillna(0) != 0) | (view["비교"] == "비교불가")]
    if order == "차이 큰 순(절댓값)":
        view = view.assign(_k=view["차이"].fillna(view["참고 차이(비교불가)"]).abs()).sort_values("_k", ascending=False).drop(columns="_k")
    elif order == "계산 기말 큰 순":
        view = view.sort_values("계산 기말", ascending=False)
    ea = {name: NUMBER(f"{name} (EA)", format="localized") for name in ("기초", "생산", "외주", "순판매", "계산 기말", "ERP 기말")}
    shown = view.copy()
    for column in ("차이", "참고 차이(비교불가)"):
        shown[column] = shown[column].map(lambda v: "—" if pd.isna(v) else f"{int(v):+,}" if v else "0")
        ea[column] = st.column_config.TextColumn(f"{column} (EA)", help="부호: 계산 기말 − ERP 기말. '—'는 해당 없음.")
    st.dataframe(shown, hide_index=True, width="stretch", column_config=ea, key="bal_table")

    chart_frame = frame.assign(값=frame["차이"].fillna(frame["참고 차이(비교불가)"]))
    chart = alt.Chart(chart_frame).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("품목 ID:N", title=None, sort=None, axis=alt.Axis(labelAngle=0, labelExpr="replace(datum.value, 'SYN-DEMO-', '')")),
        y=alt.Y("값:Q", title="차이 (EA, 계산 − ERP)"),
        color=alt.Color("비교:N", scale=alt.Scale(domain=["비교 가능", "비교불가"], range=[theme.NAVY_2, "#9CA3AF"]), title="비교 상태"),
        tooltip=["품목 ID", "품목명", alt.Tooltip("계산 기말:Q", format=","), alt.Tooltip("ERP 기말:Q", format=","),
                 alt.Tooltip("값:Q", title="차이(비교불가는 참고)", format=","), "사유"],
    ).properties(height=260, title="품목별 ERP 차이(회색은 비교불가 참고값)")
    rule = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=theme.MUTED).encode(y="y:Q")
    st.altair_chart(styled(chart + rule), width="stretch")

    st.markdown("##### 품목 상세와 원천 참조")
    item = st.selectbox("품목 선택", list(frame["품목 ID"]), key="bal_item",
                        format_func=lambda i: f"{i} · {frame.set_index('품목 ID').loc[i, '품목명']}")
    row = frame.set_index("품목 ID").loc[item]
    parts = [("기초", row["기초"]), ("+ 생산", row["생산"]), ("+ 외주", row["외주"]), ("− 순판매", row["순판매"]),
             ("= 계산 기말", row["계산 기말"]), ("ERP 기말", row["ERP 기말"])]
    cols = st.columns(len(parts) + 1)
    for col, (label, value) in zip(cols, parts):
        col.metric(f"{label} (EA)", "-" if pd.isna(value) else f"{int(value):,}")
    if row["비교"] == "비교 가능":
        cols[-1].metric("차이 (EA)", f"{int(row['차이']):+,}")
    else:
        cols[-1].metric("참고 차이 (EA)", f"{int(row['참고 차이(비교불가)']):+,}", help="비교불가: 확정 차이가 아니다.")
    st.markdown(f'<p class="ms-note">사유: {escape(row["사유"])} · 관련 조사: {escape(row["조사 ID"] or "없음")}'
                f'{" · 사후 승인 기록: " + escape(row["사후 승인"]) if row["사후 승인"] else ""} · '
                f'출처: item_balance 도구(report:{escape(context.run_id)}/pass{context.pass_no}#reconcile)</p>', unsafe_allow_html=True)
    st.dataframe(data.source_rows(context, item), hide_index=True, width="stretch",
                 column_config={"수량": NUMBER("수량(원천 단위)", format="localized")})


# ---------------------------------------------------------------- 3. 이상 검토
def page_findings(session: Session, context) -> None:
    report = context.report
    header("이상탐지 및 조사", "규칙 경보와 ML 검토 후보를 분리해 근거·원인 후보·확인 질문을 본다", session, context)
    rules, ml = data.finding_lists(report)
    st.markdown(theme.callout("원인 후보는 미확정이다. ML 신호는 데모 이력으로 적합한 추가 검토 요청일 뿐 확정 오류가 아니며 원장과 규칙 판정을 바꾸지 않는다.", "warn"),
                unsafe_allow_html=True)
    tab_rule, tab_ml = st.tabs([f"규칙 경보 {len(rules)}건", f"ML 검토 후보 {len(ml)}건"])
    with tab_rule:
        _finding_table(rules)
        if rules:
            default = next((i for i, f in enumerate(rules) if f["finding_id"].endswith("I03")), 0)
            chosen = st.selectbox("규칙 경보 선택", [f["finding_id"] for f in rules], index=default, key="find_rule")
            _finding_detail(context, chosen)
    with tab_ml:
        _finding_table(ml)
        if ml:
            chosen = st.selectbox("ML 후보 선택", [f["finding_id"] for f in ml], key="find_ml")
            _finding_detail(context, chosen)


def _finding_table(findings: list[dict]) -> None:
    kinds = {"rule_row_hold": "행 보류", "rule_item": "품목 차이", "rule_global": "전역", "ml_candidate": "ML 후보"}
    st.dataframe(pd.DataFrame([{
        "조사 ID": f["finding_id"], "유형": kinds.get(f["kind"], f["kind"]), "품목": f.get("item_id") or "-",
        "규칙 코드": ", ".join((f.get("rule") or {}).get("codes", [])) or "-",
        "비교": "비교불가" if f.get("comparability") == "not_comparable" else ("비교 가능" if f.get("comparability") else "-"),
        "원인": "미확정" if f.get("cause_status") == "unconfirmed" else (f.get("cause_status") or "-"),
    } for f in findings]), hide_index=True, width="stretch")


def _finding_detail(context, finding_id: str) -> None:
    detail = data.finding_detail(context, finding_id)
    tool, values, raw = detail["tool"]["data"], detail["values"], detail["report"]
    item = raw.get("item_id") or "-"
    left, right = st.columns([3, 2])
    with left:
        if raw["source"] != "rule" and "quantity_ea" in values:
            signal = raw.get("ml_signal") or {}
            m = st.columns(4)
            m[0].metric("이번 달 행 (EA)", f"{values['quantity_ea']:,}")
            m[1].metric("데모 이력 중앙값 (EA)", f"{values['history_median']:,}")
            m[2].metric("MAD 점수", f"{values['mad_score']:.3f}", help=f"임계값 {values['threshold']} 초과 시 검토 후보")
            m[3].metric("이력 표본 수", f"{values['history_n']:,}")
            compare = pd.DataFrame([{"구분": "데모 이력 중앙값", "EA": values["history_median"]}, {"구분": "이번 달 행", "EA": values["quantity_ea"]}])
            chart = alt.Chart(compare).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("EA:Q", title="수량 (EA)"), y=alt.Y("구분:N", title=None, sort=None, scale=alt.Scale(paddingInner=0.35)),
                color=alt.Color("구분:N", scale=alt.Scale(range=[theme.TEAL, "#C2410C"]), legend=None),
                tooltip=["구분", alt.Tooltip("EA:Q", format=",")]).properties(height=150, title=f"{finding_id} 관측값과 이력 비교")
            st.altair_chart(styled(chart), width="stretch")
            st.markdown(f'<p class="ms-note">ML 상태: 검토 후보(확정 오류 아님) · 임계값 {values["threshold"]} · '
                        f'IF 점수 {signal.get("if_score", "-")} · 원장 변경 없음</p>', unsafe_allow_html=True)
        elif "delta" in values or "partial_delta" in values:
            m = st.columns(3)
            m[0].metric("계산 기말 (EA)", f"{values['calculated_closing']:,}")
            m[1].metric("ERP 기말 (EA)", f"{values['erp_closing']:,}")
            if "delta" in values:
                m[2].metric("차이 (EA)", f"{values['delta']:+,}")
            else:
                m[2].metric("참고 차이 (EA, 비교불가)", f"{values['partial_delta']:+,}")
        st.markdown("**원인 후보(미확정)**")
        for cause in tool.get("cause_candidates", []):
            refs = ", ".join(cause.get("evidence", [])) or "근거 행 없음"
            st.markdown(f"- {cause['cause']}  \n  <span class='ms-note'>근거: {escape(refs)}</span>", unsafe_allow_html=True)
        if tool.get("questions"):
            st.markdown("**확인 질문**")
            for question in tool["questions"]:
                st.markdown(f"- {question}")
    with right:
        st.markdown(f"**{finding_id}**  \n품목 {item} · 비교 {'비교불가' if tool.get('comparability') == 'not_comparable' else '비교 가능'}"
                    f" · 원인 상태 {'미확정' if tool.get('cause_status') == 'unconfirmed' else tool.get('cause_status')}")
        messages = (raw.get("rule") or {}).get("messages") or []
        for message in messages:
            st.markdown(theme.callout(message, "info"), unsafe_allow_html=True)
        st.markdown(f'<p class="ms-mono">출처: finding 도구 · report:{escape(context.run_id)}/pass{context.pass_no}#findings/{escape(finding_id)}</p>',
                    unsafe_allow_html=True)
    evidence = pd.DataFrame(raw.get("evidence_rows") or [])
    if not evidence.empty:
        keep = [c for c in ("row_id", "day", "movement_type", "raw_item", "unit", "quantity", "quantity_ea", "source_ref", "approval_state") if c in evidence]
        st.markdown("**근거 행**")
        st.dataframe(evidence[keep].rename(columns={"row_id": "행 ID", "day": "일자", "movement_type": "유형", "raw_item": "원천 품목명", "unit": "단위",
                                                     "quantity": "수량", "quantity_ea": "EA 환산", "source_ref": "원천 전표", "approval_state": "승인 상태"}),
                     hide_index=True, width="stretch")


# ---------------------------------------------------------------- 4. 품목 승인
def page_approval(session: Session, context, latest_pass: int) -> None:
    report = context.report
    header("품목 추천과 담당자 승인", "추천 후보를 검토하고 담당자 이름과 근거로 직접 결정한다", session, context)
    if session.meta["kind"] == "scripted":
        st.markdown(theme.callout("이 세션은 예시 실행이다. 1차 결정(D001~D003)은 데모 스크립트가 대행했으며 실제 개인 승인이나 증빙 확인이 아니다.", "warn"),
                    unsafe_allow_html=True)
    else:
        st.markdown(theme.callout("새 데모 세션의 결정은 화면 사용자가 직접 입력한다. 자동 승인하지 않는다. 로컬 데모라 사용자 인증은 구현하지 않았다.", "info"),
                    unsafe_allow_html=True)
    st.markdown(theme.callout(SENSITIVE_NOTICE, "warn"), unsafe_allow_html=True)
    if context.pass_no != latest_pass:
        st.markdown(theme.callout(f"지난 차수(pass{context.pass_no})를 보고 있다. 결정은 최신 차수(pass{latest_pass})에서만 기록한다.", "warn"),
                    unsafe_allow_html=True)
        return
    flash = st.session_state.pop("flash", None)
    if flash:
        (st.success if flash[0] == "ok" else st.error)(flash[1])
    pending = report["pending_approvals"]
    if not pending:
        st.markdown(theme.callout("승인 대기 제안이 없다.", "ok"), unsafe_allow_html=True)
    else:
        pending_table = data.pending_frame(report)
        table_key = f"ap_pending_{session.session_id}_{context.pass_no}"

        def select_proposal_from_table() -> None:
            rows = st.session_state[table_key].selection.rows
            if rows and 0 <= rows[0] < len(pending_table):
                st.session_state["ap_proposal"] = pending_table.iloc[rows[0]]["제안 ID"]

        st.caption("표에서 제안을 클릭하면 아래 검토할 제안이 바뀝니다.")
        st.dataframe(pending_table, hide_index=True, width="stretch", key=table_key,
                     selection_mode="single-row", on_select=select_proposal_from_table)
        proposals = {p["proposal_id"]: p for p in report["proposals"]}
        pid = st.selectbox("검토할 제안", [p["proposal_id"] for p in pending], key="ap_proposal",
                           format_func=lambda i: f"{i} · {data.PROPOSAL_STATE.get(next(p['state'] for p in pending if p['proposal_id'] == i))}")
        proposal = proposals[pid]
        _proposal_view(proposal)
        _decision_form(session, proposal)
    _resume_panel(session, report)


def _proposal_view(proposal: dict) -> None:
    payload = proposal["payload"]
    if proposal["kind"] == "mapping":
        st.markdown(f"**원천 품목명** 「{escape(payload.get('raw_item', ''))}」 · 대상 행 {', '.join(payload['row_ids'])}")
        st.dataframe(data.candidate_frame(proposal), hide_index=True, width="stretch",
                     column_config={"유사도(확률 아님)": st.column_config.ProgressColumn("유사도(확률 아님)", min_value=0.0, max_value=1.0, format="%.4f")})
        chips = []
        for candidate in payload["candidates"]:
            row = "".join(theme.chip(f"{data.CHECK_LABEL[k]} {data.RESULT_LABEL.get(candidate['checks'].get(k, {}).get('result'), '-')}",
                                     candidate["checks"].get(k, {}).get("result", "unknown")) for k in data.CHECK_ORDER)
            chips.append(f"<div><b>{escape(candidate['item_id'])}</b> {escape(candidate['name'])}<br>{row}</div>")
        card("규격 검사(초록 일치 · 주황 미확인 · 빨강 충돌)", "".join(chips)
             + '<p class="ms-note">미확인은 원천명에 정보가 없어 확인하지 못한 항목이며 일치가 아니다. 충돌 후보는 승인할 수 없다. 유사도는 문자 n-gram 유사도이며 확률이 아니다.</p>')
    else:
        st.markdown(f"**BOX→EA 환산 제안** 품목 {payload['item_id']} · 1 BOX = {payload['ea_per_box']} EA · 대상 행 {', '.join(payload['row_ids'])}")
        st.markdown(theme.callout(payload.get("note", ""), "info"), unsafe_allow_html=True)


def _decision_form(session: Session, proposal: dict) -> None:
    staged = st.session_state.get("staged")
    if staged and staged["proposal_id"] == proposal["proposal_id"]:
        _confirm(session, proposal, staged)
        return
    with st.form("decision_form", clear_on_submit=True):
        candidate = None
        if proposal["kind"] == "mapping":
            options = [c["item_id"] for c in proposal["payload"]["candidates"]]
            labels = {c["item_id"]: f"{c['rank']}위 {c['item_id']} {c['name']} · {'승인 가능' if c['eligible'] else '충돌'}" for c in proposal["payload"]["candidates"]}
            candidate = st.radio("승인할 후보(승인일 때만 사용)", options, format_func=labels.get, key="ap_candidate")
        actor = st.text_input("담당자 이름(필수, 합성 표기)", key="ap_actor", placeholder="예: 생산관리 검토자A", max_chars=40,
                              help="실명·연락처·비밀 정보는 적지 않는다.")
        reason = st.text_area("결정 근거(필수)", key="ap_reason", placeholder="예: 합성 생산 일보 대조 결과 규격 일치", max_chars=300,
                              help="회사명·거래처·원장·개인정보는 적지 않는다.")
        cols = st.columns(3)
        approve = cols[0].form_submit_button("승인", type="primary", width="stretch", key="ap_approve")
        reject = cols[1].form_submit_button("거절", width="stretch", key="ap_reject")
        hold = cols[2].form_submit_button("보류", width="stretch", key="ap_hold")
    decision = "approve" if approve else "reject" if reject else "hold" if hold else None
    if decision:
        if not str(actor).strip() or not str(reason).strip():
            st.error("담당자 이름과 결정 근거를 모두 적어야 한다.")
            return
        if contains_sensitive(actor) or contains_sensitive(reason):
            st.error(SENSITIVE_DECISION)
            return
        st.session_state["staged"] = {"proposal_id": proposal["proposal_id"], "decision": decision, "actor": actor.strip(), "reason": reason.strip(),
                                      "candidate_id": candidate if decision == "approve" and proposal["kind"] == "mapping" else None,
                                      "nonce": new_nonce()}
        st.rerun()


def _confirm(session: Session, proposal: dict, staged: dict) -> None:
    label = {"approve": "승인", "reject": "거절", "hold": "보류"}[staged["decision"]]
    lines = [f"제안 {staged['proposal_id']} → {label}", f"담당자: {staged['actor']}", f"근거: {staged['reason']}"]
    tone = "warn"
    if staged["candidate_id"]:
        chosen = next(c for c in proposal["payload"]["candidates"] if c["item_id"] == staged["candidate_id"])
        unknown = [data.CHECK_LABEL[k] for k in data.CHECK_ORDER if chosen["checks"].get(k, {}).get("result") == "unknown"]
        lines.append(f"후보: {chosen['item_id']} {chosen['name']} (유사도 {chosen['similarity']:.4f}, 확률 아님)")
        if unknown:
            lines.append("미확인 규격: " + ", ".join(unknown) + " — 담당자가 원천 증빙으로 확인했는지 다시 본다.")
        if not chosen["eligible"]:
            tone = "danger"
            lines.append("이 후보는 규격 충돌이 있어 기록이 거부된다(거부 시도도 감사 로그에 남는다).")
    st.markdown(f'<div class="ms-callout {tone}"><b>사전 확인</b><br>' + "<br>".join(escape(x) for x in lines) + "</div>", unsafe_allow_html=True)
    cols = st.columns([1, 1, 3])
    if cols[0].button("확정 기록", type="primary", key="ap_confirm"):
        try:
            decision_id = session.decide(staged["proposal_id"], staged["decision"], actor=staged["actor"], reason=staged["reason"],
                                         candidate_id=staged["candidate_id"], nonce=staged["nonce"])
            st.session_state["flash"] = ("ok", f"기록 완료: {decision_id}. 재검증을 실행하면 다음 차수에 반영된다.")
        except DashboardRefused as error:
            st.session_state["flash"] = ("error", str(error))
        st.session_state.pop("staged", None)
        st.rerun()
    if cols[1].button("취소", key="ap_cancel"):
        st.session_state.pop("staged", None)
        st.rerun()


def _resume_panel(session: Session, report: dict) -> None:
    store_decisions = session.context().audit["decisions"]
    known = {d["decision_id"] for d in report["decisions"]}
    fresh = [d for d in store_decisions if d["decision_id"] not in known]
    st.markdown("##### 재검증(다음 실행 차수)")
    if fresh:
        st.dataframe(data.decision_frame(fresh), hide_index=True, width="stretch")
    else:
        st.markdown('<p class="ms-note">마지막 차수 뒤 새 결정이 없다. 결정을 기록해야 재검증할 수 있다.</p>', unsafe_allow_html=True)
    nonce = f"resume-p{report['pass_no']}-d{len(store_decisions)}"
    if st.button("재검증 실행", key="ap_resume", disabled=not fresh, type="primary" if fresh else "secondary",
                 help="기존 ReviewAgent.resume을 호출해 결정을 반영한 새 차수를 만든다. 입력 원본은 바꾸지 않는다."):
        try:
            result = session.resume(nonce=nonce)
            st.session_state["flash"] = ("ok", f"재검증 완료: pass{result['pass_no']} 상태 {result['status']} — {result['status_text']}")
        except DashboardRefused as error:
            st.session_state["flash"] = ("error", str(error))
        st.rerun()


# ---------------------------------------------------------------- 5. AI 질의
def page_query(session: Session, context) -> None:
    header("AI 자연어 질의", "읽기 전용 도구로 근거를 찾아 검증된 템플릿으로 답한다", session, context)
    st.markdown(theme.callout("현재 모드: 오프라인 규칙 라우터(LLM 미사용). 외부 LLM 호출은 꺼져 있고 실제 LLM 성능은 미측정이다. "
                              "답변은 도구 결과로 만든 템플릿만 표시한다. 질의로는 승인·원장 변경을 할 수 없다.", "info"), unsafe_allow_html=True)
    st.markdown(theme.callout(SENSITIVE_NOTICE, "warn"), unsafe_allow_html=True)
    examples = [q for q in QUESTIONS if q["id"] in EXAMPLE_IDS]
    st.markdown("**예시 질문**")
    cols = st.columns(4)
    for index, entry in enumerate(examples):
        if cols[index % 4].button(entry["question"], key=f"qa_ex_{entry['id']}", width="stretch"):
            st.session_state["qa_record"] = session.ask(entry["question"], context.pass_no)
    with st.form("qa_form", clear_on_submit=True):
        question = st.text_input("질문", key="qa_input", max_chars=500, placeholder="예: SYN-DEMO-I03 수불 산식과 차이를 알려줘")
        asked = st.form_submit_button("질의", type="primary", key="qa_submit")
    if asked and question.strip():
        st.session_state["qa_record"] = session.ask(question, context.pass_no)
    record = st.session_state.get("qa_record")
    if record and record["run_id"] == context.run_id and record["pass_no"] == context.pass_no:
        _qa_result(record)
    history = session.query_log()
    if history:
        with st.expander(f"이 세션 질의 기록 {len(history)}건(추가 전용 질의 로그)"):
            st.dataframe(pd.DataFrame([{"질의 ID": h["query_id"], "시각": h["time"], "질문": h["question"], "답변 출처": h["answer_source"],
                                        "도구": ", ".join(c["tool"] for c in h["calls"]) or "-", "실제 LLM 호출": h["real_llm_calls"]} for h in history]),
                         hide_index=True, width="stretch")


def _qa_result(record: dict) -> None:
    source = {"template": "도구 결과 템플릿", "refusal": "거부(읽기 전용)", "unrouted": "모름(연결 도구 없음)"}.get(record["answer_source"], record["answer_source"])
    verified = record["verification"]["passed"]
    shown_question = record["question"] if record["question"] != REDACTED_QUESTION else REDACTED_QUESTION
    st.markdown(f"**질문** {escape(shown_question)}")
    st.markdown(f"{theme.badge(source, 'ok' if record['answer_source'] == 'template' else 'warning')} "
                f"{theme.badge('수치 검증 통과' if verified else '수치 검증 실패', 'ok' if verified else 'danger')} "
                f"{theme.badge('실제 LLM 호출 ' + str(record['real_llm_calls']) + '회', 'neutral')}", unsafe_allow_html=True)
    if record["guard"].get("category") == "sensitive_input":
        st.markdown(theme.callout("민감 정보로 보이는 입력은 원문을 저장·표시하지 않는다. 거부 시각·유형·사유만 남겼다.", "warn"),
                    unsafe_allow_html=True)
    st.markdown(f'<div class="ms-answer" role="region" aria-label="답변">{escape(record["answer"])}</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**도구 경로**")
        if record["calls"]:
            for call in record["calls"]:
                args = ", ".join(f"{k}={v}" for k, v in call["args"].items())
                st.markdown(f"- `{call['tool']}({args})`" + (" — 없음(모름)" if call.get("absent") else ""))
        else:
            st.markdown("- 호출 없음")
        for item in record["rejected_calls"]:
            st.markdown(f"- 거부된 호출: {item['reason']}")
        if record["guard"]["refused"]:
            st.markdown(f"- 입력 검사: 거부({record['guard']['category']})")
    with right:
        st.markdown("**근거 참조**")
        st.markdown(", ".join(f"`{ref}`" for ref in record["refs"]) or "없음")
        st.markdown(f"**사용한 사실** {len(record['used_facts'])}개 · 정책 `{record.get('answer_policy', '-')}`")
    with st.expander("한계"):
        for text in LIMITATIONS:
            st.markdown(f"- {text}")


# ---------------------------------------------------------------- 6. 연구 성과
def page_research() -> None:
    header("머신러닝 연구 성과", "동결된 검증·최종 시험 manifest를 검증한 뒤 원래 수치를 읽기 전용으로 표시", None)
    try:
        manifests = research.load_manifests()
    except Exception as error:  # noqa: BLE001 - 검증 실패는 화면에 사유만 보인다
        st.markdown(theme.callout(f"동결 manifest 검증 실패로 연구 화면을 표시하지 않는다: {error}", "danger"), unsafe_allow_html=True)
        return
    integrity = manifests["integrity"]
    st.markdown(theme.callout(
        f"검증 통과: 태그 {integrity['freeze_tag']} · 결과 커밋 {integrity['result_commit'][:12]} · 검증 manifest blob {integrity['validation_blob'][:12]} "
        f"· 시험 manifest blob {integrity['holdout_blob'][:12]} · 시험 content hash {integrity['holdout_content_hash'][:16]}… · 시험 채점 {integrity['holdout_scored']}회 · "
        f"검증 실행 {integrity['validation_runs']}", "ok"), unsafe_allow_html=True)
    for text in research.NOTICES:
        st.markdown(f"- {text}")
    c1, c2, c3 = st.columns(3)
    stage = c1.radio("단계", list(research.STAGES), format_func=research.STAGES.get, horizontal=True, key="rs_stage")
    rate = c2.radio("주입률", list(research.RATES), index=1, format_func=research.RATES.get, horizontal=True, key="rs_rate")
    condition = c3.selectbox("조건", list(research.CONDITIONS), index=2, format_func=research.CONDITIONS.get, key="rs_cond")
    table = research.model_table(manifests[stage], rate, condition)
    base = alt.Chart(table).encode(y=alt.Y("모델:N", sort=list(research.MODELS), title=None, scale=alt.Scale(paddingInner=0.3)))
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("평균 F1:Q", scale=alt.Scale(domain=[0, 1]), title="평균 F1 (seed 10개)"),
        color=alt.condition(alt.datum["대표 모델"], alt.value(theme.TEAL), alt.value("#94A3B8")),
        tooltip=["모델", "설명", alt.Tooltip("평균 F1:Q", format=".3f"), alt.Tooltip("CI 하한:Q", format=".3f"), alt.Tooltip("CI 상한:Q", format=".3f"),
                 alt.Tooltip("경보/1000건:Q", format=".1f")])
    errors = base.mark_errorbar(color=theme.NAVY, ticks=True).encode(x=alt.X("CI 하한:Q", title=""), x2="CI 상한:Q")
    alerts = alt.Chart(table).mark_bar(cornerRadiusEnd=3, color="#C2410C").encode(
        y=alt.Y("모델:N", sort=list(research.MODELS), title=None, scale=alt.Scale(paddingInner=0.3)), x=alt.X("경보/1000건:Q", title="경보 부담(1000건당)"),
        tooltip=["모델", alt.Tooltip("경보/1000건:Q", format=".1f")])
    left, right = st.columns([3, 2])
    left.altair_chart(styled((bars + errors).properties(height=260, title=f"{research.STAGES[stage]} · {research.RATES[rate]} · {research.CONDITIONS[condition]} (청록=대표 모델, 선=95% CI)")),
                      width="stretch")
    right.altair_chart(styled(alerts.properties(height=260, title="경보 부담")), width="stretch")
    fmt = {name: NUMBER(name, format="%.3f") for name in ("평균 F1", "F1 표준편차", "CI 하한", "CI 상한", "정밀도", "재현율")}
    fmt["경보/1000건"] = NUMBER("경보/1000건", format="%.1f")
    st.dataframe(table, hide_index=True, width="stretch", column_config=fmt)
    st.markdown("##### 모델 간 차이(같은 seed끼리 짝지은 차이, 95% CI)")
    comp = research.comparison_table(manifests[stage], rate, condition)
    st.dataframe(comp, hide_index=True, width="stretch",
                 column_config={"F1 차이 평균": NUMBER(format="%+.3f"), "CI 하한": NUMBER(format="%+.3f"), "CI 상한": NUMBER(format="%+.3f"),
                                "경보 차이/1000건": NUMBER(format="%+.1f")})
    st.markdown("##### 검증과 최종 시험 나란히 보기")
    both = research.stage_frame(manifests, rate, condition)
    st.dataframe(both[["단계", "모델", "평균 F1", "CI 하한", "CI 상한", "경보/1000건", "대표 모델"]], hide_index=True, width="stretch", column_config=fmt)
    st.caption("모델: " + " · ".join(f"{k} {v}" for k, v in research.MODELS.items()))


# ---------------------------------------------------------------- 7. 감사·내보내기
def page_audit(session: Session, context) -> None:
    header("감사 기록 및 보고서", "승인·거부·상태 전환·원천 근거 기록과 합성 데모 보고서 내려받기", session, context)
    st.markdown(theme.callout("감사 로그는 SQLite 앱 수준의 추가 전용 기록이며 위변조 방지나 사용자 인증이 아니다. 내려받기는 이 세션의 합성 데모 보고서만 제공한다.", "info"),
                unsafe_allow_html=True)
    events = context.audit["events"]
    frame = data.audit_frame(events)
    c1, c2, c3 = st.columns(3)
    tools = c1.multiselect("도구", sorted(frame["도구"].unique()), key="au_tool", placeholder="전체")
    decisions = c2.multiselect("결정", sorted(frame["결정"].unique()), key="au_decision", placeholder="전체")
    actors = c3.multiselect("행위자", sorted(frame["행위자"].unique()), key="au_actor", placeholder="전체")
    view = frame
    for column, chosen in (("도구", tools), ("결정", decisions), ("행위자", actors)):
        if chosen:
            view = view[view[column].isin(chosen)]
    st.markdown(f"**감사 이벤트** {len(view)} / {len(frame)}건")
    st.dataframe(view, hide_index=True, width="stretch", height=320)
    st.markdown("**담당자 결정**")
    decided = data.decision_frame(context.audit["decisions"])
    if decided.empty:
        st.markdown('<p class="ms-note">기록된 결정이 없다.</p>', unsafe_allow_html=True)
    else:
        st.dataframe(decided, hide_index=True, width="stretch")
    refused = frame[frame["결정"] == "refused"]
    st.markdown(f"**거부된 시도** {len(refused)}건")
    if not refused.empty:
        st.dataframe(refused[["순번", "시각", "행위자", "도구", "사유", "제안"]], hide_index=True, width="stretch")
    st.markdown("##### 내려받기(합성 데모)")
    report = context.report
    folder = session.folder
    stem = f"pass{context.pass_no}"
    export = {
        "notice": "ManuScope AI 합성 데모 감사 기록. 앱 수준 기록이며 위변조 방지가 아니다.",
        "session": session.session_id, "run": context.audit["run"], "passes": context.audit["passes"],
        "events": events, "decisions": context.audit["decisions"], "report_hash": report["report_hash"],
    }
    cols = st.columns(4)
    cols[0].download_button("보고서 JSON", (folder / f"{stem}.json").read_bytes(), file_name=f"manuscope_{session.session_id}_{stem}.json",
                            mime="application/json", key="dl_json", width="stretch")
    cols[1].download_button("보고서 Markdown", (folder / f"{stem}.md").read_bytes(), file_name=f"manuscope_{session.session_id}_{stem}.md",
                            mime="text/markdown", key="dl_md", width="stretch")
    cols[2].download_button("감사 기록 JSON", json.dumps(export, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                            file_name=f"manuscope_{session.session_id}_audit.json", mime="application/json", key="dl_audit", width="stretch")
    cols[3].download_button("질의 기록 JSON", json.dumps(session.query_log(), ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                            file_name=f"manuscope_{session.session_id}_qa.json", mime="application/json", key="dl_qa", width="stretch")
    st.markdown(f'<p class="ms-mono">보고서 hash {report["report_hash"]} · 의미 hash {report.get("semantic_hash", "-")} · 입력 원본 '
                f'{"변경 없음" if session.inputs_unchanged() else "변경됨"}</p>', unsafe_allow_html=True)
