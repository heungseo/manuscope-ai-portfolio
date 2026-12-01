"""ManuScope AI 로컬 시연 대시보드.

실행(portfolio 폴더에서): streamlit run dashboard/app.py --server.address localhost
합성 데모 전용이다. 외부 API·실제 회사 자료·사용자 인증은 쓰지 않는다.
"""

from __future__ import annotations

import sys
from pathlib import Path

PORTFOLIO = Path(__file__).resolve().parents[1]
for folder in (PORTFOLIO / "src", PORTFOLIO / "agent", PORTFOLIO / "dashboard"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import streamlit as st  # noqa: E402

from manuscope_agent.demo_data import DEMO_SEED  # noqa: E402
from manuscope_dashboard import SLOGAN, TITLE, pages, theme  # noqa: E402
from manuscope_agent.qa_context import ContextError  # noqa: E402
from manuscope_dashboard.service import (  # noqa: E402
    KINDS,
    SENSITIVE_NOTICE,
    DashboardRefused,
    Session,
    create_session,
    explain_load_error,
    list_sessions,
)

st.set_page_config(page_title=f"{TITLE} · 제조 경영관리 대시보드", page_icon="🏭", layout="wide", initial_sidebar_state="expanded")
st.markdown(theme.CSS, unsafe_allow_html=True)


def sidebar() -> tuple[str, Session | None, int | None]:
    with st.sidebar:
        st.markdown(f'<div class="ms-brand"><div class="name">Manu<span>Scope</span> AI</div><div class="slogan">{SLOGAN}</div></div>',
                    unsafe_allow_html=True)
        page = st.radio("화면", pages.PAGES, key="nav")
        st.divider()
        sessions = list_sessions()
        st.markdown("**데모 세션**")
        session = None
        if sessions:
            ids = [s["session_id"] for s in sessions]
            wanted = st.session_state.pop("select_session", None)
            if wanted in ids:
                st.session_state["session_pick"] = wanted
            labels = {s["session_id"]: f"{s['session_id']} · {'예시(대행)' if s['kind'] == 'scripted' else '직접 결정'}" for s in sessions}
            chosen = st.selectbox("세션 선택", ids, format_func=labels.get, key="session_pick")
            session = Session(next(s["folder"] for s in sessions if s["session_id"] == chosen))
        busy = st.session_state.get("creating", False)
        for kind, key in (("interactive", "create_interactive"), ("scripted", "create_scripted")):
            if st.button(KINDS[kind], key=key, disabled=busy, width="stretch"):
                st.session_state["creating"] = True
                try:
                    made = create_session(kind)
                    st.session_state["select_session"] = made.session_id
                    st.session_state.pop("staged", None)
                    st.session_state.pop("qa_record", None)
                except DashboardRefused as error:
                    st.session_state["sidebar_error"] = str(error)
                finally:
                    st.session_state["creating"] = False
                st.rerun()
        if st.session_state.get("sidebar_error"):
            st.error(st.session_state.pop("sidebar_error"))
        pass_no = None
        if session is not None:
            passes = [p["pass_no"] for p in session.passes()]
            latest = passes[-1]
            pass_no = st.selectbox("실행 차수", list(reversed(passes)), format_func=lambda n: f"pass{n}" + (" (최신)" if n == latest else ""),
                                   key=f"pass_pick_{session.session_id}_{latest}")
        st.divider()
        st.caption(f"합성 데모 seed {DEMO_SEED} · 연구 seed·최종 시험 자료에 접근하지 않음 · 외부 LLM 꺼짐 · localhost 전용 · 인증 미구현")
        st.caption(SENSITIVE_NOTICE)
    return page, session, pass_no


def main() -> None:
    page, session, pass_no = sidebar()
    if page == "머신러닝 연구 성과":
        pages.page_research()
        return
    if session is None:
        pages.header(TITLE, SLOGAN, None)
        st.markdown(theme.callout("데모 세션이 없다. 왼쪽에서 '새 데모 세션'(담당자가 직접 결정) 또는 '예시 실행'(스크립트 대행 완료본)을 만든다. "
                                  f"세션마다 독립 폴더·감사 DB를 쓰고, 입력은 합성 seed {DEMO_SEED}로 새로 만든다.", "info"), unsafe_allow_html=True)
        st.markdown(theme.callout(SENSITIVE_NOTICE, "warn"), unsafe_allow_html=True)
        return
    latest = session.passes()[-1]["pass_no"]
    try:
        context = session.context(pass_no)
    except (ContextError, FileNotFoundError, OSError, ValueError, KeyError) as error:
        pages.header(TITLE, "실행 자료를 열 수 없다", session)
        st.markdown(theme.callout(explain_load_error(error), "danger"), unsafe_allow_html=True)
        return
    if page == "종합현황":
        pages.page_overview(session, context)
    elif page == "재고 수불 분석":
        pages.page_balance(session, context)
    elif page == "이상탐지 및 조사":
        pages.page_findings(session, context)
    elif page == "품목 추천과 담당자 승인":
        pages.page_approval(session, context, latest)
    elif page == "AI 자연어 질의":
        pages.page_query(session, context)
    else:
        pages.page_audit(session, context)


main()
