"""대규모 합성 실험. 동결된 소규모 생성기와 검증 엔진과는 별도다."""

from manuscope.synth.book import build_book
from manuscope.synth.config import FULL, SMOKE, STEP3_SHA
from manuscope.synth.experiment import inject_one, inject_rate, inject_stress, run_smoke

__all__ = [
    "FULL",
    "SMOKE",
    "STEP3_SHA",
    "build_book",
    "inject_one",
    "inject_rate",
    "inject_stress",
    "run_smoke",
]
