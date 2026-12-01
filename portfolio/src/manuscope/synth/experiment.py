"""정상 ERP와 오염 ERP를 같은 주입 원장으로 비교한다. 정답은 탐지 입력에 넣지 않는다."""

from __future__ import annotations

import hashlib
import platform
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from manuscope.synth.book import SynthBook, build_book, movement_frame, stock_frame
from manuscope.synth.config import (
    CARRY_POLICY,
    FULL,
    ITEM_MONTH_FORMULA,
    RATE_MEANING,
    ROW_RATE_FORMULA,
    SMOKE,
    STEP3_SHA,
    eligible_periods,
)
from manuscope.synth.inject import apply_targets, first_target, select_rate_targets, stress_targets

DETECTION_KEYS = ("items", "site_machines", "movements", "stocks", "approvals")
EXPERIMENT_TRUTH_COLUMNS = [
    "experiment_id", "seed", "split", "rate_numerator", "rate_denominator",
    "anomaly_type", "subtype", "label", "ml_contribution", "propagates_to_erp",
    "stress", "row_id", "item_id", "month", "original_value", "new_value",
    "deletion_key", "erp_delta",
]


@dataclass
class Experiment:
    book: SynthBook
    movements: pd.DataFrame
    stocks_clean: pd.DataFrame
    stocks_contaminated: pd.DataFrame
    truth: pd.DataFrame
    manifest: dict

    def view(self, erp: str) -> dict[str, pd.DataFrame]:
        if erp == "clean":
            stocks = self.stocks_clean
        elif erp == "contaminated":
            stocks = self.stocks_contaminated
        else:
            raise KeyError(erp)
        view = {
            "items": self.book.items,
            "site_machines": self.book.site_machines,
            "movements": self.movements,
            "stocks": stocks,
            "approvals": self.book.approvals,
        }
        return {key: view[key] for key in DETECTION_KEYS}


def inject_rate(
    book: SynthBook,
    split: str,
    numerator: int,
    denominator: int,
    *,
    code_sha: str = "",
) -> Experiment:
    targets = select_rate_targets(book, split, numerator, denominator, book.seed)
    return _experiment(book, targets, split=split, numerator=numerator, denominator=denominator, stress=False, code_sha=code_sha)


def inject_one(book: SynthBook, subtype: str, split: str = "train", *, code_sha: str = "") -> Experiment:
    target = first_target(book, subtype, split)
    return _experiment(
        book,
        [(target, subtype)],
        split=split,
        numerator=0,
        denominator=1,
        stress=False,
        code_sha=code_sha,
    )


def inject_stress(book: SynthBook, split: str = "train", *, code_sha: str = "") -> Experiment:
    return _experiment(
        book,
        stress_targets(book, split),
        split=split,
        numerator=0,
        denominator=1,
        stress=True,
        code_sha=code_sha,
    )


def run_smoke(seed: int = 42, *, code_sha: str = "") -> tuple[SynthBook, Experiment]:
    """스모크 원장과 학습 구간 4% 주입만 만든다. 본 실험 규모는 만들지 않는다."""
    started = time.perf_counter()
    book = build_book(SMOKE, seed)
    experiment = inject_rate(book, "train", 4, 100, code_sha=code_sha)
    experiment.manifest["elapsed_seconds"] = time.perf_counter() - started
    experiment.manifest["clean_movement_rows"] = int(len(book.movements))
    experiment.manifest["clean_stock_rows"] = int(len(book.stocks))
    return book, experiment


def planned_full_movements() -> int:
    return FULL.planned_movements


def book_hash(book: SynthBook) -> str:
    return sha256_frames({
        "items": book.items,
        "site_machines": book.site_machines,
        "movements": book.movements,
        "stocks": book.stocks,
        "approvals": book.approvals,
    })


def _experiment(book, targets, *, split, numerator, denominator, stress, code_sha) -> Experiment:
    started = time.perf_counter()
    movements, contaminated, truth_rows = apply_targets(
        book,
        targets,
        split=split,
        numerator=numerator,
        denominator=denominator,
        stress=stress,
    )
    movement_frame_ = movement_frame(movements)
    clean_stocks = book.stocks
    contaminated_stocks = stock_frame(contaminated)
    truth = pd.DataFrame(truth_rows, columns=EXPERIMENT_TRUTH_COLUMNS)
    payload = {
        "movements": movement_frame_,
        "stocks_clean": clean_stocks,
        "stocks_contaminated": contaminated_stocks,
        "truth": truth,
    }
    manifest = _manifest(
        book,
        truth,
        split=split,
        numerator=numerator,
        denominator=denominator,
        stress=stress,
        data_hash=sha256_frames(payload),
        code_sha=code_sha,
        elapsed=time.perf_counter() - started,
    )
    return Experiment(book, movement_frame_, clean_stocks, contaminated_stocks, truth, manifest)


def _manifest(book: SynthBook, truth: pd.DataFrame, *, split, numerator, denominator, stress, data_hash, code_sha, elapsed) -> dict:
    eligible = eligible_periods(split)
    eligible_rows = sum(
        1
        for row in book.movement_rows
        if (row["day"].year, row["day"].month) in {(period.year, period.month) for period in eligible}
    )
    positive = {(row.item_id, row.month) for row in truth.itertuples(index=False)}
    counts = {}
    for anomaly in truth["anomaly_type"].tolist():
        counts[anomaly] = counts.get(anomaly, 0) + 1
    subtypes = {}
    for name in truth["subtype"].tolist():
        subtypes[name] = subtypes.get(name, 0) + 1
    return {
        "config_name": book.config.name,
        "seed": book.seed,
        "split": split,
        "step3_sha": STEP3_SHA,
        "code_sha": code_sha,
        "data_hash": data_hash,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "numpy_fingerprint": numpy_fingerprint(book.seed),
        "carry_policy": CARRY_POLICY,
        "rate_meaning": RATE_MEANING,
        "row_rate_formula": ROW_RATE_FORMULA,
        "item_month_formula": ITEM_MONTH_FORMULA,
        "rate_numerator": numerator,
        "rate_denominator": denominator,
        "stress": stress,
        "eligible_rows": eligible_rows,
        "injected_rows": int(len(truth)),
        "eligible_item_months": book.config.n_items * len(eligible),
        "positive_item_months": len(positive),
        "counts_by_type": counts,
        "counts_by_subtype": subtypes,
        "elapsed_seconds": elapsed,
        "full_config_planned_movements": planned_full_movements(),
        "full_config_seeds": FULL.n_seeds,
    }


def numpy_fingerprint(seed: int) -> int:
    """NumPy 생성기를 seed로 고정해 지문만 남긴다. 행 선택에는 쓰지 않는다."""
    return int(np.random.default_rng(seed).integers(0, 2**31 - 1))


def sha256_frames(frames: dict[str, pd.DataFrame]) -> str:
    digest = hashlib.sha256()
    for name in sorted(frames):
        frame = frames[name]
        digest.update(name.encode("utf-8"))
        digest.update(b"\n")
        digest.update(",".join(str(column) for column in frame.columns).encode("utf-8"))
        digest.update(b"\n")
        for values in frame.itertuples(index=False, name=None):
            digest.update("|".join(_cell(value) for value in values).encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()


def _cell(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat) and not isinstance(value, str):
        return isoformat()
    if isinstance(value, int):
        return str(value)
    return str(value)
