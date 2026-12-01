"""원천 품목명과 품목 마스터의 문자 n-gram TF-IDF cosine 유사도 추천.

유사도는 확률이 아니다. 상위 후보마다 색상·크기·입수·몸통/뚜껑·공정·마스터 유효성을 따로
검사하고, 충돌이 있는 후보는 승인할 수 없게 표시한다. 추천은 매핑을 만들거나 승인하지 않는다.
"""

from __future__ import annotations

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from manuscope.schema import ITEM_PROCESSES

from manuscope_agent.tables import is_missing

COLORS = ("투명", "백색", "흑색", "적색", "청색", "회색", "황색", "녹색")
LID_WORDS = ("뚜껑", "리드", "캡")
BODY_WORDS = ("몸통", "컵", "볼", "용기")
SIZE_PATTERN = re.compile(r"(?<!\d)(\d{3,4})(?!\d)\s*(?:ml|mL|ML|cc)?")
PACK_PATTERN = re.compile(r"(?:(\d+)\s*입)|(?:[xX×]\s*(\d+))")
CHECKS = ("master", "process", "part", "color", "size", "pack")


def attributes(text: str) -> dict:
    """품목명에서 명시된 규격만 읽는다. 적혀 있지 않은 값은 추정하지 않고 None으로 둔다."""
    text = "" if text is None else str(text)
    color = next((word for word in COLORS if word in text), None)
    part = "뚜껑" if any(word in text for word in LID_WORDS) else ("몸통" if any(word in text for word in BODY_WORDS) else None)
    sizes = SIZE_PATTERN.findall(text)
    pack_match = PACK_PATTERN.search(text)
    pack = None
    if pack_match:
        pack = int(pack_match.group(1) or pack_match.group(2))
    return {"color": color, "size": sizes[0] if sizes else None, "part": part, "pack": pack}


def master_document(item: dict) -> str:
    parts = [item.get("name"), item.get("color"), item.get("size"), item.get("part"), item.get("process")]
    return " ".join(str(part) for part in parts if not is_missing(part))


class ItemRecommender:
    def __init__(self, items: pd.DataFrame, *, top_k: int = 3, ngram: tuple[int, int] = (2, 3)):
        self.top_k = int(top_k)
        self.ngram = tuple(ngram)
        self.items = [_item_record(raw) for raw in items.to_dict(orient="records")]
        ids = [item["item_id"] for item in self.items]
        self.duplicated = {value for value in ids if value is not None and ids.count(value) > 1}
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=self.ngram, lowercase=True)
        self.matrix = self.vectorizer.fit_transform([master_document(item) for item in self.items]) if self.items else None

    def recommend(self, raw_text: str, *, context_processes: set[str] | None = None) -> list[dict]:
        if not self.items:
            return []
        query = self.vectorizer.transform([str(raw_text)])
        scores = linear_kernel(query, self.matrix).ravel()
        order = sorted(range(len(self.items)), key=lambda index: (-round(float(scores[index]), 12), str(self.items[index]["item_id"])))
        wanted = attributes(raw_text)
        out = []
        for rank, index in enumerate(order[: self.top_k], start=1):
            item = self.items[index]
            checks = self.check(item, wanted, context_processes or set())
            conflicts = [name for name in CHECKS if checks[name]["result"] == "conflict"]
            out.append({
                "rank": rank,
                "item_id": item["item_id"],
                "name": item["name"],
                "similarity": round(float(scores[index]), 4),
                "similarity_is_probability": False,
                "checks": checks,
                "conflicts": conflicts,
                "eligible": not conflicts,
            })
        return out

    def check(self, item: dict, wanted: dict, context_processes: set[str]) -> dict:
        checks = {}
        valid = (
            item["item_id"] is not None
            and item["item_id"] not in self.duplicated
            and item["process"] in ITEM_PROCESSES
            and item["base_unit"] == "EA"
        )
        checks["master"] = {"result": "match" if valid else "conflict", "expected": "유효한 단일 마스터", "found": item["item_id"]}
        if context_processes:
            result = "match" if item["process"] in context_processes else "conflict"
            checks["process"] = {"result": result, "expected": sorted(context_processes), "found": item["process"]}
        else:
            checks["process"] = {"result": "unknown", "expected": None, "found": item["process"]}
        for name in ("part", "color", "size"):
            checks[name] = _compare(wanted[name], item[name])
        checks["pack"] = _compare(wanted["pack"], item["ea_per_box"])
        return checks


def _compare(expected, found) -> dict:
    if expected is None:
        return {"result": "unknown", "expected": None, "found": found}
    if found is None:
        return {"result": "unknown", "expected": expected, "found": None}
    return {"result": "match" if str(expected) == str(found) else "conflict", "expected": expected, "found": found}


def _item_record(raw: dict) -> dict:
    def text(value):
        return None if is_missing(value) else str(value).strip() or None

    per_box = raw.get("ea_per_box")
    try:
        per_box = None if is_missing(per_box) else int(per_box)
    except (TypeError, ValueError):
        per_box = None
    return {
        "item_id": text(raw.get("item_id")),
        "name": text(raw.get("name")),
        "process": text(raw.get("process")),
        "color": text(raw.get("color")),
        "size": text(raw.get("size")),
        "part": text(raw.get("part")),
        "ea_per_box": per_box,
        "base_unit": text(raw.get("base_unit")),
    }
