"""본 실험용 확률 벤치마크 가정. 04A 고정 스모크 설정과는 별도다."""

from __future__ import annotations

from dataclasses import dataclass

STEP3_SHA = "8ebccefb5b0728599abd6ecf9529b4ebde1569ef"
CARRY_POLICY = "continuous_through_final_closing"
ROW_RATE_FORMULA = (
    "injected_rows = sum over splits of eligible_rows(split) * numerator // denominator"
)
RATE_MEANING = "design_rate_not_operational_error_rate"
BENCH_SEEDS = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
PACK_SIZES = (10, 12, 20, 24, 30, 48)
# 반열린 구간. 정상 증산 1.55~2.80과 중간·강 구간이 겹친다.
INTENSITY_BANDS = {
    "weak": (1.08, 1.35),
    "medium": (1.25, 2.20),
    "strong": (1.90, 5.50),
}
SURGE_BAND = (1.55, 2.80)
PROCESS_LOGNORMAL = {
    "사출": (3.0, 0.35),
    "성형": (3.6, 0.40),
}
CONTROL_ASSUMPTION = (
    "대조 교체는 정상적으로 쓰인 A/B 호기 중 다른 쪽으로 바꾸는 표지 없는 교체다. "
    "같은 사업장·공정이라 구조 검증은 통과한다. "
    "생산량 패턴까지 관측상 완전히 구분 불가능하다고 보장하지는 않는다."
)
ASSUMPTIONS = (
    "품목 규모는 공정별 로그정규분포에서 뽑은 뒤 정수로 반올림한 합성 가정이며 회사 자료에 맞춘 값이 아니다.",
    "일별 충격은 로그정규(0, 0.10), 월별 배율은 0.85~1.15, 품목마다 정상 증산 월이 하나 있고 배율은 1.55~2.80이다.",
    "생산일과 거래 건수는 월마다 달라진다. 월말 생산은 26~28일 중 하루이고, BOX 날짜는 EA와 겹칠 수 있으며, 같은 날 여러 호기의 생산도 정상이다.",
    "번호가 11로 나눈 나머지가 10인 품목은 4번째 월(2026-04)에 시작하고, 그 기초는 명시적 0이다.",
    "짝수 품목은 10·12·20·24·30·48 중 하나의 승인 입수로 BOX를 쓰고, 홀수 품목은 EA만 쓴다.",
    "생산 호기는 같은 사업장의 A/B를 반반에 가깝게 쓴다. 한 호기가 빠지면 생산 한 행을 그 호기로 돌린다.",
    "활동월마다 양수 반품과 수량 0 판매를 두고, 양수 판매는 당시 재고를 넘지 않게 줄인다.",
    "1%와 4%는 구간별 설계 주입률이며 실무 오류율이 아니다. 수량형 결함은 부호 있는 EA 차이가 0이 아닐 때만 양성이고, 환산량이 같은 단위 전환은 그 유형 풀에서 빼 다시 고른다. 자릿수 오류는 ×10과 ÷10이며 약·중·강 배율과 분리한다. 이것은 기술 설계이며 새 ADR 승인이 아니다.",
    "ml_candidate는 관측 가능한 수량·패턴 후보지 탐지 성공이 아니다.",
    CONTROL_ASSUMPTION,
    "합법 수량 오류만 기말부터 2026-11-30까지 연속 이월하고 구간 경계에서 잔고를 되돌리지 않는다.",
    "같은 스냅숏 날짜는 한 행이므로 이월 차이는 한 번만 더한다.",
    "누락은 관측 행 양성이 아니라 품목월에서만 세고, 대조군은 통상 오류 양성에 넣지 않는다.",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    n_items: int
    n_sites: int
    n_seeds: int


BENCH_SMALL = BenchmarkConfig("bench-small", n_items=16, n_sites=2, n_seeds=1)
BENCH_FULL = BenchmarkConfig("bench-full", n_items=300, n_sites=4, n_seeds=10)
