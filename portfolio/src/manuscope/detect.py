"""MAD와 Isolation Forest. 적합은 학습 구간만, 점수가 클수록 이상이다.

빈 입력은 거절한다. 시험 구간을 넣고 임계값을 고르는 일은 이 클래스가 하지 않는다.
"""

from __future__ import annotations

from abc import ABC

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

MAD_Z = 0.6745
MAD_FLOOR = 1e-3
MAD_CONSTANT = 1e-9
MAD_MIN_N = 15
IF_TREES = 300
IF_SAMPLE_CAP = 256


class Detector(ABC):
    name = "detector"

    def fit(self, features):
        raise NotImplementedError

    def score(self, features):
        raise NotImplementedError

    def predict(self, features, threshold: float):
        """호출자가 이미 확정한 임계값으로만 나눈다. 임계값을 찾지 않는다."""
        return self.score(features) >= threshold


class MadDetector(Detector):
    """그룹별 학습 중앙값·MAD의 최대 절대 robust z.

    그룹 표본이 MAD_MIN_N보다 적으면 전체 기준을 쓴다. 학습 MAD가 MAD_CONSTANT 이하인
    특징은 상수로 보고 그 그룹에서 채점하지 않는다. 바닥값으로 작은 차이를 증폭하지 않는다.
    채점할 특징이 하나도 없으면 점수는 NaN이고 경보가 아니다.
    """

    name = "mad"

    def __init__(self, group_column: str | None = None):
        self.group_column = group_column

    def fit(self, features):
        frame = _frame(features)
        self.columns_ = [column for column in frame.columns if column != self.group_column]
        self.global_ = {column: _baseline(frame[column]) for column in self.columns_}
        self.groups_ = {}
        self.fallback_groups_ = []
        if self.group_column is not None:
            for key, part in frame.groupby(self.group_column, sort=True):
                if len(part) < MAD_MIN_N:
                    self.fallback_groups_.append(str(key))
                    continue
                self.groups_[key] = {column: _baseline(part[column]) for column in self.columns_}
        self.constant_ = sorted(
            f"{key}:{column}"
            for key, stats in [("*", self.global_), *self.groups_.items()]
            for column, baseline in stats.items()
            if baseline is not None and baseline[1] <= MAD_CONSTANT
        )
        self.fitted_ = True
        return self

    def score(self, features):
        frame = _frame(features)
        self._require_fit(frame)
        scores = np.full(len(frame), np.nan, dtype=float)
        drivers = []
        values = {column: pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float) for column in self.columns_}
        keys = frame[self.group_column].tolist() if self.group_column is not None else [None] * len(frame)
        for index in range(len(frame)):
            stats = self.groups_.get(keys[index], self.global_)
            best = None
            driver = ""
            for column in self.columns_:
                value = values[column][index]
                baseline = stats[column]
                if not np.isfinite(value) or baseline is None:
                    continue
                median, mad = baseline
                if mad <= MAD_CONSTANT:
                    continue
                denominator = max(mad, 0.01 * abs(median), MAD_FLOOR)
                robust = abs(MAD_Z * (float(value) - median) / denominator)
                if best is None or robust > best:
                    best = robust
                    driver = column
            if best is not None:
                scores[index] = best
            drivers.append(driver)
        self.last_drivers_ = drivers
        return scores

    def _require_fit(self, frame: pd.DataFrame) -> None:
        if not getattr(self, "fitted_", False):
            raise RuntimeError("학습 전에 MAD 점수를 계산하지 않는다.")
        expected = self.columns_ + ([self.group_column] if self.group_column is not None else [])
        if list(frame.columns) != expected:
            raise RuntimeError("MAD 점수 열이 학습 때와 다르다.")


class IsolationForestDetector(Detector):
    name = "isolation_forest"

    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    def fit(self, features):
        frame = _frame(features)
        self.columns_ = [column for column in frame.columns if pd.to_numeric(frame[column], errors="coerce").notna().any()]
        if not self.columns_ or len(frame) < 2:
            raise RuntimeError("Isolation Forest를 학습할 수치 표본이 부족하다.")
        matrix = frame.loc[:, self.columns_].apply(pd.to_numeric, errors="coerce")
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        filled = self.imputer_.fit_transform(matrix)
        scaled = self.scaler_.fit_transform(filled)
        sample = min(IF_SAMPLE_CAP, len(frame))
        self.model_ = IsolationForest(
            n_estimators=IF_TREES,
            max_samples=sample,
            contamination="auto",
            random_state=self.seed,
            n_jobs=1,
            bootstrap=False,
        )
        self.model_.fit(scaled)
        self.fitted_ = True
        self.sklearn_version_ = _sklearn_version()
        return self

    def score(self, features):
        """decision_function은 정상일수록 크다. 부호를 뒤집어 이상이 더 큰 점수가 되게 한다."""
        frame = _frame(features)
        if not getattr(self, "fitted_", False):
            raise RuntimeError("학습 전에 Isolation Forest 점수를 계산하지 않는다.")
        if list(frame.columns) != list(self.columns_) and set(frame.columns) != set(self.columns_):
            missing = [column for column in self.columns_ if column not in frame.columns]
            if missing:
                raise RuntimeError("Isolation Forest 점수 열이 학습 때와 다르다.")
        matrix = frame.loc[:, self.columns_].apply(pd.to_numeric, errors="coerce")
        scaled = self.scaler_.transform(self.imputer_.transform(matrix))
        return -self.model_.decision_function(scaled)


def _frame(features) -> pd.DataFrame:
    if features is None:
        raise RuntimeError("특징 표가 없으면 학습하거나 점수를 계산하지 않는다.")
    if isinstance(features, pd.DataFrame):
        if features.empty:
            raise RuntimeError("빈 특징 표는 학습하거나 점수를 계산하지 않는다.")
        return features
    raise RuntimeError("특징은 표여야 한다.")


def _finite(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _baseline(series: pd.Series):
    usable = _finite(series)
    if len(usable) == 0:
        return None
    median = float(np.median(usable))
    return median, float(np.median(np.abs(usable - median)))


def _sklearn_version() -> str:
    import sklearn

    return sklearn.__version__
