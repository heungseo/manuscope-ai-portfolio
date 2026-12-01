"""공개 가능한 합성 데모 자료.

연구 벤치마크(BENCH_FULL)와 시험 구간 자료, 그 seed와 생성기를 쓰지 않는다. 데모 seed가
연구 seed와 겹치면 만들지 않는다. 데모는 에이전트 흐름을 보이는 예시이고 성능 평가가 아니다.
design 항목은 사람이 읽는 설명이며 에이전트는 읽지 않는다.
"""

from __future__ import annotations

import math
import random
from datetime import date

import pandas as pd

from manuscope.schema import (
    APPROVAL_COLUMNS,
    ITEM_COLUMNS,
    MOVEMENT_COLUMNS,
    SITE_COLUMNS,
    STOCK_COLUMNS,
    Period,
)
from manuscope.synth.benchmark_config import BENCH_SEEDS

from manuscope_agent.tables import HISTORY_COLUMNS, HISTORY_TABLE, digest, input_hashes

DEMO_SEED = 20261205
DEMO_VERSION = 1
DEMO_PERIOD = Period(2026, 9)
HISTORY_PERIODS = tuple(Period(2026, month) for month in range(3, 9))
# 04A 소규모 생성기 기본값 42와 04D·시험 벤치마크 seed는 데모에 쓰지 않는다.
RESEARCH_SEEDS = frozenset(BENCH_SEEDS) | {42}
PREFIX = "SYN-DEMO-"
PRODUCTION_DAYS = (3, 9, 15, 22)
SALE_DAYS = (6, 14, 25)
STATEMENT = (
    "STEP 5A 에이전트 시연용 합성 자료다. 연구 학습·검증·시험 자료와 seed가 다르고 "
    "회사 원장·품목코드·수치를 쓰지 않는다. 데모 결과는 성능 평가가 아니다."
)

ITEMS = (
    ("I01", "데모컵 500 투명", "사출", "투명", "500", "몸통", 50, 600),
    ("I02", "데모컵 500 백색", "사출", "백색", "500", "몸통", 50, 450),
    ("I03", "데모뚜껑 500 투명", "사출", "투명", "500", "뚜껑", 100, 900),
    ("I04", "데모컵 700 투명", "사출", "투명", "700", "몸통", 40, 500),
    ("I05", "데모뚜껑 700 투명", "사출", "투명", "700", "뚜껑", 80, 700),
    ("I06", "데모볼 750 백색", "성형", "백색", "750", "몸통", 24, 300),
    ("I07", "데모용기 1000 흑색", "성형", "흑색", "1000", "몸통", 20, 400),
    ("I08", "데모볼 750 흑색", "성형", "흑색", "750", "몸통", 24, 350),
)
MACHINES = {"사출": ("SITE-A", ("M-A1", "M-A2")), "성형": ("SITE-B", ("M-B1",))}

DESIGN = (
    "I01: BOX 생산 행이 있고 입수 50 승인이 있다. 수불 일치.",
    "I02: 외주 입고와 반품이 있는 정상 품목.",
    "I03: ERP 기말이 생산 한 행만큼 적다(ERP 미반영 설계).",
    "I04: 생산 두 행의 원천 품목명이 매핑되지 않았다(item_id 없음).",
    "I05: 반품을 음수 판매로 입력한 행이 있다.",
    "I06: 입수 24 승인 없는 BOX 생산 행이 있다.",
    "I07: 생산 한 행이 평소의 10배다. ERP도 같은 값을 담아 규칙 수불은 일치한다.",
    "I08: 판매 한 행의 원천 품목명에 색상이 없어 매핑되지 않았다.",
)


def item_id(code: str) -> str:
    return f"{PREFIX}{code}"


def build_demo(seed: int = DEMO_SEED) -> tuple[dict[str, pd.DataFrame], dict]:
    if int(seed) in RESEARCH_SEEDS:
        raise ValueError("연구 벤치마크·시험에 쓴 seed로 데모 자료를 만들지 않는다.")
    rng = random.Random(int(seed))
    items = _items()
    sites = _sites()
    approvals = _approvals()
    history = _history(rng)
    movements, true_flows = _movements(rng, seed)
    stocks = _stocks(true_flows, seed)
    tables = {
        "items": items,
        "site_machines": sites,
        "movements": movements,
        "stocks": stocks,
        "approvals": approvals,
        HISTORY_TABLE: history,
    }
    manifest = {
        "kind": "synthetic_demo",
        "demo_version": DEMO_VERSION,
        "seed": int(seed),
        "period": f"{DEMO_PERIOD.year}-{DEMO_PERIOD.month:02d}",
        "history_periods": [f"{p.year}-{p.month:02d}" for p in HISTORY_PERIODS],
        "statement": STATEMENT,
        "research_seed_overlap": False,
        "uses_research_test_data": False,
        "performance_evaluation": False,
        "table_hashes": input_hashes(tables),
        "design": list(DESIGN),
    }
    manifest["manifest_hash"] = digest({key: value for key, value in manifest.items() if key != "manifest_hash"})
    return tables, manifest


def _items() -> pd.DataFrame:
    rows = [[item_id(code), name, process, color, size, part, per_box, "EA"] for code, name, process, color, size, part, per_box, _ in ITEMS]
    frame = pd.DataFrame(rows, columns=ITEM_COLUMNS)
    frame["ea_per_box"] = frame["ea_per_box"].astype("Int64")
    return frame


def _sites() -> pd.DataFrame:
    rows = []
    for process, (site, machines) in MACHINES.items():
        for machine in machines:
            rows.append([f"{PREFIX}{site}", process, f"{PREFIX}{machine}", date(2026, 1, 1), date(2026, 12, 31)])
    return pd.DataFrame(rows, columns=SITE_COLUMNS)


def _approvals() -> pd.DataFrame:
    rows = [
        [f"{PREFIX}APR-I01", "SYN-DEMO-REVIEWER", "approve", "합성 포장 사양 50입", date(2026, 8, 20), f"CONV-{item_id('I01')}-50"],
        [f"{PREFIX}APR-I03", "SYN-DEMO-REVIEWER", "approve", "합성 포장 사양 100입", date(2026, 8, 20), f"CONV-{item_id('I03')}-100"],
    ]
    return pd.DataFrame(rows, columns=APPROVAL_COLUMNS)


def _quantity(rng: random.Random, base: float) -> int:
    return max(1, int(round(base * math.exp(rng.gauss(0.0, 0.10)))))


def _history(rng: random.Random) -> pd.DataFrame:
    rows = []
    for period in HISTORY_PERIODS:
        stamp = f"{period.year}{period.month:02d}"
        for code, *_rest, scale in ITEMS:
            for index, day in enumerate(PRODUCTION_DAYS):
                ea = _quantity(rng, scale)
                rows.append([f"{PREFIX}H{stamp}-{code}-P{index}", date(period.year, period.month, day), item_id(code), "production", "EA", ea, ea])
            for index, day in enumerate(SALE_DAYS):
                ea = _quantity(rng, scale * 0.8)
                rows.append([f"{PREFIX}H{stamp}-{code}-S{index}", date(period.year, period.month, day), item_id(code), "sale", "EA", ea, ea])
    frame = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    frame["quantity"] = frame["quantity"].astype("Int64")
    frame["ea"] = frame["ea"].astype("Int64")
    return frame


def _movements(rng: random.Random, seed: int):
    rows = []
    flows = {item_id(code): {"in": 0, "out": 0} for code, *_ in ITEMS}
    counter = [0]

    def add(day, code, kind, unit, quantity, *, true_ea, raw=None, mapped=True, machine=None, site=None):
        counter[0] += 1
        number = f"{counter[0]:03d}"
        process = next(item[2] for item in ITEMS if item[0] == code)
        default_site, machines = MACHINES[process]
        if kind == "production" and machine is None:
            machine = machines[(counter[0]) % len(machines)]
        name = next(item[1] for item in ITEMS if item[0] == code)
        rows.append([
            f"{PREFIX}R{number}",
            date(DEMO_PERIOD.year, DEMO_PERIOD.month, day),
            f"{PREFIX}{site or default_site}",
            None if machine is None else f"{PREFIX}{machine}",
            kind,
            raw or name.replace(" ", ""),
            item_id(code) if mapped else None,
            unit,
            quantity,
            f"{PREFIX}SRC-{seed}-{number}",
            "approved" if mapped else "pending",
        ])
        if kind in ("production", "outsourced", "return"):
            flows[item_id(code)]["in"] += true_ea
        else:
            flows[item_id(code)]["out"] += true_ea

    for code, _name, _process, _color, _size, _part, per_box, scale in ITEMS:
        for index, day in enumerate(PRODUCTION_DAYS):
            ea = _quantity(rng, scale)
            if code == "I01" and index == 1:
                boxes = max(1, ea // per_box)
                add(day, code, "production", "BOX", boxes, true_ea=boxes * per_box)
            elif code == "I04" and index in (1, 2):
                add(day, code, "production", "EA", ea, true_ea=ea, raw="데모 컵 700ml 투명 몸통", mapped=False)
            elif code == "I06" and index == 2:
                add(day, code, "production", "BOX", 10, true_ea=10 * per_box)
            elif code == "I07" and index == 3:
                add(day, code, "production", "EA", ea * 10, true_ea=ea * 10)
            else:
                add(day, code, "production", "EA", ea, true_ea=ea)
        for index, day in enumerate(SALE_DAYS):
            ea = _quantity(rng, scale * 0.8)
            if code == "I08" and index == 1:
                add(day, code, "sale", "EA", ea, true_ea=ea, raw="데모볼 750", mapped=False)
            else:
                add(day, code, "sale", "EA", ea, true_ea=ea)
        if code == "I02":
            add(11, code, "outsourced", "EA", 100, true_ea=100)
            add(18, code, "return", "EA", 6, true_ea=6)
        if code == "I05":
            # 실제로는 반품 30 EA. ERP 잔고는 반품으로 반영했고 원장은 음수 판매로 적었다.
            counter[0] += 1
            number = f"{counter[0]:03d}"
            rows.append([
                f"{PREFIX}R{number}", date(DEMO_PERIOD.year, DEMO_PERIOD.month, 19), f"{PREFIX}SITE-A", None,
                "sale", "데모뚜껑700투명", item_id(code), "EA", -30, f"{PREFIX}SRC-{seed}-{number}", "approved",
            ])
            flows[item_id(code)]["in"] += 30
    frame = pd.DataFrame(rows, columns=MOVEMENT_COLUMNS)
    frame["quantity"] = frame["quantity"].astype("Int64")
    true_flows = {key: value["in"] - value["out"] for key, value in flows.items()}
    erp_missing = {item_id("I03"): _first_production_ea(frame, item_id("I03"))}
    return frame, {key: value - erp_missing.get(key, 0) for key, value in true_flows.items()}


def _first_production_ea(frame: pd.DataFrame, target: str) -> int:
    rows = frame[(frame["item_id"] == target) & (frame["movement_type"] == "production") & (frame["unit"] == "EA")]
    return int(rows.iloc[0]["quantity"])


def _stocks(net_flows: dict[str, int], seed: int) -> pd.DataFrame:
    rows = []
    for code, *_rest, scale in ITEMS:
        opening = int(scale * 3)
        closing = opening + net_flows[item_id(code)]
        rows.append([DEMO_PERIOD.opening, item_id(code), "GROUP", "EA", opening, f"{PREFIX}OPEN-{seed}"])
        rows.append([DEMO_PERIOD.closing, item_id(code), "GROUP", "EA", closing, f"{PREFIX}CLOSE-{seed}"])
    frame = pd.DataFrame(rows, columns=STOCK_COLUMNS)
    frame["quantity"] = frame["quantity"].astype("Int64")
    return frame
