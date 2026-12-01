"""제조 관제 화면 스타일. 짙은 네이비·밝은 배경·teal 강조·주황/적색 경보. 글자색은 흰 배경 대비 4.5:1 이상을 쓴다."""

from __future__ import annotations

from html import escape

NAVY = "#0B1F3A"
NAVY_2 = "#16325C"
TEAL = "#0E7C7B"
TEAL_LIGHT = "#E6F4F3"
ORANGE = "#B45309"
RED = "#B91C1C"
INK = "#1F2937"
MUTED = "#4B5563"
LINE = "#D7DEE8"
BG = "#F4F6FA"
TONES = {
    "ok": (TEAL, TEAL_LIGHT),
    "warning": (ORANGE, "#FEF3E2"),
    "alert": ("#C2410C", "#FFEDD5"),
    "danger": (RED, "#FDECEC"),
    "neutral": (NAVY_2, "#EEF2F8"),
}

CSS = f"""
<style>
:root {{ --navy:{NAVY}; --teal:{TEAL}; --ink:{INK}; --muted:{MUTED}; --line:{LINE}; }}
.stApp {{ background:{BG}; color:{INK}; }}
.block-container {{ padding-top:1.4rem; padding-bottom:3rem; max-width:1320px; }}
section[data-testid="stSidebar"] {{ background:{NAVY}; }}
section[data-testid="stSidebar"] * {{ color:#E8EEF7; }}
section[data-testid="stSidebar"] .stRadio label p {{ font-size:0.98rem; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] {{ background:#FFFFFF !important; border-color:#9FB3CF !important; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input {{ color:{INK} !important; -webkit-text-fill-color:{INK} !important; font-weight:600; }}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] button,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {{ color:{NAVY} !important; fill:{NAVY} !important; background:transparent !important; }}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ color:#E8EEF7 !important; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button p {{ color:{NAVY}; font-weight:600; }}
section[data-testid="stSidebar"] [data-testid="stButton"] button {{ background:#FFFFFF; }}
.ms-brand {{ padding:0.2rem 0 0.9rem 0; border-bottom:1px solid rgba(255,255,255,0.18); margin-bottom:0.8rem; }}
.ms-brand .name {{ font-size:1.45rem; font-weight:800; letter-spacing:0.02em; color:#FFFFFF; }}
.ms-brand .name span {{ color:#5EEAD4; }}
.ms-brand .slogan {{ font-size:0.86rem; color:#BFD0E6; margin-top:0.15rem; }}
.ms-header {{ background:linear-gradient(90deg,{NAVY} 0%,{NAVY_2} 100%); color:#FFFFFF; border-radius:14px;
  padding:1.1rem 1.4rem; margin-bottom:0.9rem; display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap; }}
.ms-header h1 {{ font-size:1.5rem; margin:0; color:#FFFFFF; font-weight:750; }}
.ms-header .sub {{ color:#C9D6EA; font-size:0.92rem; margin-top:0.2rem; }}
.ms-header .meta {{ text-align:right; font-size:0.86rem; color:#DCE6F4; line-height:1.55; }}
.ms-flags {{ display:flex; gap:0.45rem; flex-wrap:wrap; margin:0 0 1rem 0; }}
.ms-flag {{ font-size:0.8rem; font-weight:600; padding:0.22rem 0.65rem; border-radius:999px; border:1px solid {LINE}; background:#FFFFFF; color:{NAVY_2}; }}
.ms-flag.teal {{ border-color:{TEAL}; color:{TEAL}; background:{TEAL_LIGHT}; }}
.ms-flag.orange {{ border-color:{ORANGE}; color:{ORANGE}; background:#FEF3E2; }}
.ms-badge {{ display:inline-block; font-weight:700; font-size:0.86rem; padding:0.25rem 0.75rem; border-radius:6px; border:1px solid; }}
.ms-kpis {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:0.75rem; margin-bottom:1rem; }}
.ms-kpi {{ background:#FFFFFF; border:1px solid {LINE}; border-left:5px solid; border-radius:10px; padding:0.75rem 0.95rem; }}
.ms-kpi .label {{ font-size:0.84rem; color:{MUTED}; font-weight:600; }}
.ms-kpi .value {{ font-size:1.9rem; font-weight:800; color:{INK}; line-height:1.15; font-variant-numeric:tabular-nums; }}
.ms-kpi .value small {{ font-size:0.9rem; font-weight:600; color:{MUTED}; margin-left:0.2rem; }}
.ms-kpi .hint {{ font-size:0.76rem; color:{MUTED}; margin-top:0.2rem; }}
.ms-kpi .ref {{ font-size:0.7rem; color:#6B7280; font-family:Consolas,monospace; margin-top:0.25rem; }}
.ms-card {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:12px; padding:1rem 1.15rem; margin-bottom:0.9rem; }}
.ms-card h3 {{ font-size:1.05rem; margin:0 0 0.55rem 0; color:{NAVY}; }}
.ms-path {{ display:flex; flex-wrap:wrap; align-items:center; gap:0.35rem; }}
.ms-step {{ padding:0.35rem 0.7rem; border-radius:8px; font-size:0.85rem; font-weight:600; border:1px solid {LINE}; color:#6B7280; background:#F8FAFC; }}
.ms-step.on {{ background:{NAVY}; color:#FFFFFF; border-color:{NAVY}; }}
.ms-step.last {{ background:{TEAL}; border-color:{TEAL}; color:#FFFFFF; }}
.ms-arrow {{ color:#94A3B8; font-weight:700; }}
.ms-note {{ font-size:0.86rem; color:{MUTED}; }}
.ms-callout {{ border-radius:10px; padding:0.75rem 0.95rem; margin:0.4rem 0 0.9rem 0; border:1px solid; font-size:0.92rem; }}
.ms-callout.info {{ background:#EEF2F8; border-color:#C7D2E3; color:{NAVY_2}; }}
.ms-callout.warn {{ background:#FEF3E2; border-color:#F5C88B; color:#7C3A06; }}
.ms-callout.danger {{ background:#FDECEC; border-color:#F3B4B4; color:#7F1D1D; }}
.ms-callout.ok {{ background:{TEAL_LIGHT}; border-color:#A7D8D5; color:#0B4F4E; }}
.ms-chip {{ display:inline-block; font-size:0.78rem; font-weight:700; padding:0.12rem 0.5rem; border-radius:6px; margin:0 0.25rem 0.25rem 0; }}
.ms-chip.match {{ background:{TEAL_LIGHT}; color:#0B4F4E; }}
.ms-chip.unknown {{ background:#FEF3E2; color:#7C3A06; }}
.ms-chip.conflict {{ background:#FDECEC; color:#7F1D1D; }}
.ms-answer {{ background:#FFFFFF; border:1px solid {LINE}; border-left:5px solid {TEAL}; border-radius:10px; padding:0.9rem 1.1rem;
  white-space:pre-wrap; font-size:0.95rem; line-height:1.6; color:{INK}; }}
.ms-mono {{ font-family:Consolas,monospace; font-size:0.8rem; color:{MUTED}; word-break:break-all; }}
div[data-testid="stMetricValue"] {{ font-variant-numeric:tabular-nums; }}
.stButton button:focus-visible, .stDownloadButton button:focus-visible {{ outline:3px solid #F59E0B; outline-offset:2px; }}
@media (max-width: 900px) {{ .ms-kpis {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
</style>
"""


def badge(text: str, tone: str) -> str:
    color, background = TONES.get(tone, TONES["neutral"])
    return f'<span class="ms-badge" style="color:{color};background:{background};border-color:{color}">{escape(text)}</span>'


def kpi_grid(cards: list[dict]) -> str:
    parts = []
    for card in cards:
        color, _ = TONES.get(card.get("tone", "neutral"), TONES["neutral"])
        value = card["value"]
        shown = f"{value:,}" if isinstance(value, int) else escape(str(value))
        hint = f'<div class="hint">{escape(card["hint"])}</div>' if card.get("hint") else ""
        ref = f'<div class="ref">출처 {escape(card["ref"])}</div>' if card.get("ref") else ""
        parts.append(f'<div class="ms-kpi" style="border-left-color:{color}" role="group" aria-label="{escape(card["label"])}">'
                     f'<div class="label">{escape(card["label"])}</div><div class="value">{shown}<small>{escape(card.get("unit", ""))}</small></div>'
                     f"{hint}{ref}</div>")
    return '<div class="ms-kpis">' + "".join(parts) + "</div>"


def callout(text: str, tone: str = "info") -> str:
    return f'<div class="ms-callout {tone}">{escape(text)}</div>'


def chip(text: str, kind: str) -> str:
    return f'<span class="ms-chip {kind}">{escape(text)}</span>'


def path_html(states: list[str], labels: dict, all_states=None) -> str:
    sequence = list(all_states or states)
    visited = set(states)
    parts = []
    for position, state in enumerate(sequence):
        cls = "ms-step"
        if state in visited:
            cls += " on"
        if state == states[-1]:
            cls += " last"
        parts.append(f'<span class="{cls}">{escape(labels.get(state, state))}</span>')
        if position < len(sequence) - 1:
            parts.append('<span class="ms-arrow" aria-hidden="true">›</span>')
    return '<div class="ms-path">' + "".join(parts) + "</div>"
