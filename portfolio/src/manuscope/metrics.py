"""채점 순수 함수. 데이터를 맞추거나 임계값을 고르지 않는다.

조건부 지표는 채점 마스크가 참인 행만 본다.
전체 모수 지표는 미채점을 경보 미발생으로 센다. 미채점 음성을 정상으로 확정한 것이 아니다.
F1은 2TP/(2TP+FP+FN)이다. 분모가 0일 때만 정의하지 않고, 분모가 양수이면 TP가 0이어도 0이다.
"""

from __future__ import annotations


def confusion_matrix(y_true, y_pred, scored) -> dict:
    """조건부 혼동행렬과 전체 모수 경보 지표를 함께 돌려준다."""
    if not (len(y_true) == len(y_pred) == len(scored)):
        raise ValueError("정답, 예측, 채점 마스크의 길이가 같아야 한다.")
    conditional_pairs = []
    full_pairs = []
    unscored_positives = 0
    unscored_negatives = 0
    for actual, guess, keep in zip(y_true, y_pred, scored):
        actual_bit = _bit(actual)
        guess_bit = _bit(guess)
        if keep:
            conditional_pairs.append((actual_bit, guess_bit))
            full_pairs.append((actual_bit, guess_bit))
        else:
            if actual_bit == 1:
                unscored_positives += 1
            else:
                unscored_negatives += 1
            full_pairs.append((actual_bit, 0))
    conditional = _counts(conditional_pairs)
    full = _counts(full_pairs)
    total = len(scored)
    unscored = unscored_positives + unscored_negatives
    return {
        "tp": conditional["tp"],
        "fp": conditional["fp"],
        "fn": conditional["fn"],
        "tn": conditional["tn"],
        "scored_rows": len(conditional_pairs),
        "unscored_rows": unscored,
        "unscored_positives": unscored_positives,
        "unscored_negatives": unscored_negatives,
        "unscored_rate": None if total == 0 else unscored / total,
        "conditional_denominator": len(conditional_pairs),
        "full_denominator": total,
        "precision": conditional["precision"],
        "recall": conditional["recall"],
        "f1": conditional["f1"],
        "full_tp": full["tp"],
        "full_fp": full["fp"],
        "full_fn": full["fn"],
        "full_tn": full["tn"],
        "full_precision": full["precision"],
        "full_recall": full["recall"],
        "full_f1": full["f1"],
    }


def precision_recall_f1(y_true, y_pred, scored) -> dict:
    matrix = confusion_matrix(y_true, y_pred, scored)
    keys = (
        "precision", "recall", "f1", "unscored_rate",
        "full_precision", "full_recall", "full_f1",
        "unscored_positives", "unscored_negatives",
    )
    return {key: matrix[key] for key in keys}


def _counts(pairs: list[tuple[int, int]]) -> dict:
    tp = fp = fn = tn = 0
    for actual, guess in pairs:
        if actual == 1 and guess == 1:
            tp += 1
        elif actual == 0 and guess == 1:
            fp += 1
        elif actual == 1 and guess == 0:
            fn += 1
        else:
            tn += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _f1(tp, fp, fn),
    }


def _bit(value) -> int:
    if isinstance(value, bool) or value in (0, 1):
        return int(value)
    raise ValueError("분류 값은 0 또는 1이어야 한다.")


def _ratio(numerator: int, denominator: int):
    if denominator == 0:
        return None
    return numerator / denominator


def _f1(tp: int, fp: int, fn: int):
    """2TP/(2TP+FP+FN). 분모가 0일 때만 None이다."""
    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return None
    return (2 * tp) / denominator
