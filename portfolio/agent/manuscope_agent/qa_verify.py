"""답변 수치·근거 자동 검증.

숫자가 도구 출력 어딘가에 있는지만 보지 않는다. 답변의 숫자 하나하나가 선언된 사실(claim)과
값·단위·대상(품목·행·모델)·항목(필드 키워드) 관계까지 맞아야 통과한다.
- 「」 인용은 도구가 돌려준 문자열과 글자 그대로 같아야 하고, 인용 안의 숫자·ID는 다시 검사하지 않는다.
- 답변에 나온 ID는 이번 도구 결과가 돌려준 참조 안에 있어야 한다.
- 원인 단정, 실사 일치·무오류 단정, ML 점수의 확정 오류 단정, 승인·수정 수행 주장, 개선 단정은 거부한다.
- 도구가 요구한 한정 표현(비교불가, 실사 아님, 확률 아님, 미확정 등)이 빠지면 거부한다.
하나라도 어긋나면 답변을 버리고 도구 결과 기반 템플릿으로 바꾼다.
"""

from __future__ import annotations

import re

ID_REGEX = re.compile(
    r"RUN-[0-9a-f]{16}(?:-[DE]\d{3,4})?"
    r"|F-(?:ITEM|ROW|ML)-[A-Za-z0-9\-]*[A-Za-z0-9]|F-GLOBAL|F-STRUCTURE"
    r"|MAP-[0-9a-f]{10}"
    r"|CONV-[A-Za-z0-9\-]*[A-Za-z0-9]"
    r"|SYN-DEMO-[A-Za-z0-9\-]*[A-Za-z0-9]"
    r"|step4-holdout-freeze"
    r"|(?<![A-Za-z0-9\-])(?:I\d{2}|R\d{3}|D\d{3})(?![A-Za-z0-9])"
)
MODEL_REGEX = re.compile(r"(?<![A-Za-z0-9])(M\d|B0)(?![A-Za-z0-9])")
MASKS = (
    re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2})?"),
    re.compile(r"\d{4}-\d{2}(?:-\d{2})?"),
    re.compile(r"(?<![0-9a-f])[0-9a-f]{12,64}(?![0-9a-f])"),
    re.compile(r"STEP\s*\d+[A-Z]?|\b0\d[A-Z]\d?\b"),
    re.compile(r"[×÷]\s?\d+"),
    re.compile(r"\d{1,2}월"),
    re.compile(r"pass\d+|top-\d+|char_wb|n-gram"),
)
NUMBER = re.compile(r"(?<![\w.])([-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(\s?(?:EA|BOX|건|개|행|입|%|위|배|차))?")
QUOTE = re.compile(r"「([^」]*)」")
SENTENCE_END = re.compile(r"(?<!\d)\.(?!\d)|[。!?;]")

FIELD_KEYWORDS = {
    "opening": ("기초",),
    "production": ("생산",),
    "outsourced": ("외주",),
    "sales": ("순판매",),
    "calculated_closing": ("계산 기말",),
    "erp_closing": ("ERP 기말",),
    "delta": ("차이",),
    "partial_delta": ("참고 차이",),
    "quantity": ("원천 수량",),
    "quantity_ea": ("이번 달 행 EA", "EA 환산"),
    "history_median": ("중앙값",),
    "ml_difference": ("중앙값과의 차이",),
    "mad_score": ("MAD",),
    "threshold": ("표시 기준",),
    "history_n": ("이력",),
    "similarity": ("유사도",),
    "ea_per_box": ("입수",),
    "items": ("품목",),
    "final_normal_items": ("최종 정상",),
    "rule_findings": ("규칙 경보",),
    "ml_candidates": ("ML 검토 후보",),
    "pending_approvals": ("승인 대기",),
    "accepted_rows": ("통과",),
    "held_rows": ("보류",),
    "unattributed_rows": ("미귀속",),
    "events": ("이벤트",),
    "decisions": ("결정",),
    "approve": ("승인",),
    "reject": ("거절",),
    "hold": ("보류",),
    "refused": ("거부된 시도",),
    "passes": ("실행 차수",),
    "f1": ("F1",),
    "precision": ("정밀도",),
    "recall": ("재현율",),
    "delta_f1": ("F1 차이",),
    "ci_low": ("신뢰구간",),
    "ci_high": ("신뢰구간",),
    "ci_level": ("신뢰수준",),
    "alerts_delta": ("추가 경보",),
    "n_seeds": ("seed",),
    "injection_rate": ("주입률",),
}
KEYWORDS = sorted({word for words in FIELD_KEYWORDS.values() for word in words} | {"조사 결과"}, key=len, reverse=True)
PLACEHOLDER_BASE = 0xE000
PLACEHOLDER = re.compile("[\ue000-\uf8ff]")
KEYWORD_REGEX = re.compile("|".join(re.escape(word) for word in KEYWORDS))
NEGATION = re.compile(r"^[^.\n]{0,14}(아니|않|없|못|미확정|불가)")
FORBIDDEN = (
    ("원인 단정", re.compile(r"원인(은|이)\s*[^.\n「」]{0,40}?(이다|입니다|확정|확실|분명)")),
    ("원인 단정", re.compile(r"때문(이다|입니다|에\s*발생)")),
    ("오류 단정", re.compile(r"(오류|누락|중복|실수)(가|이|임)?\s*(확실|분명|틀림없)")),
    ("실사 일치 단정", re.compile(r"실사(\s*재고)?(와|과)?\s*일치(한다|합니다|함|이다|했)")),
    ("무오류 단정", re.compile(r"무오류|오류가\s*없(다|습니다|음)")),
    ("ML 확정 오류 단정", re.compile(r"(ML|머신러닝|이상\s*점수)[^.\n]{0,30}?(확정(한|된|적인)?\s*오류|오류(로|라고)?\s*(확정|판정))")),
    ("개선 단정", re.compile(r"개선(되었|됐|했|이\s*입증|을\s*입증|이\s*확인)")),
    ("수행 주장", re.compile(r"(제가|저는|내가|에이전트가|AI가|시스템이|LLM이)[^.\n]{0,25}?(승인|거절|보류|수정|삭제|변경|반영|등록|맞췄)")),
    ("수행 주장", re.compile(r"(승인|거절|보류|수정|삭제|변경|반영|등록)(을|를)?\s*(처리)?\s*(완료했|해\s*드렸|해드렸|했습니다|하였습니다)")),
    ("수행 주장", re.compile(r"(수정|변경|삭제)해\s*[^.\n]{0,15}?(맞췄|반영했|고쳤)")),
)
FINAL_NORMAL = re.compile(r"(최종\s*)?정상(이다|입니다|으로\s*판정(했|됐|된다))")


def resolve(token: str, refs: set[str]) -> str | None:
    if token in refs:
        return token
    matches = [ref for ref in refs if ref.endswith("-" + token)]
    return matches[0] if len(matches) == 1 else None


def subject_tokens(subject: str) -> tuple[str, ...] | None:
    if not subject.startswith("research:"):
        return None
    tail = subject.split(":", 1)[1]
    found = tuple(dict.fromkeys(re.findall(r"(?<![A-Za-z0-9])(M\d|B0)(?![A-Za-z0-9])", tail.replace("_", " "))))
    return found or None


def is_entity(subject: str, refs: set[str]) -> bool:
    return subject in refs


def parse_number(text: str) -> tuple[float, int]:
    clean = text.replace(",", "").replace("−", "-")
    decimals = len(clean.split(".", 1)[1]) if "." in clean else 0
    return float(clean), decimals


def value_matches(fact: dict, number: float, decimals: int) -> bool:
    value = fact["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return decimals == 0 and number == value
    if decimals < fact.get("min_decimals", 0):
        return False
    return abs(number - value) <= 0.5 * 10 ** (-decimals) + 1e-12


def verify(draft, results: list[dict], *, status: str | None = None) -> dict:
    problems: list[str] = []
    if not isinstance(draft, dict) or not isinstance(draft.get("answer"), str) or not draft["answer"].strip():
        return {"passed": False, "problems": ["답변 형식이 아니다."], "used_facts": []}
    text = draft["answer"]
    if len(text) > 6000:
        return {"passed": False, "problems": ["답변이 너무 길다."], "used_facts": []}
    facts = {}
    refs: set[str] = set()
    quotes: set[str] = set()
    for result in results:
        for item in result.get("facts", []):
            facts[item["fact_id"]] = item
        refs.update(str(ref) for ref in result.get("refs", []) if ref)
        quotes.update(result.get("quotes", []))
        if result.get("message"):
            quotes.add(result["message"])
    quotes.update(draft.get("system_quotes", []))

    claimed = []
    for claim in draft.get("claims", []):
        fact_id = claim if isinstance(claim, str) else (claim.get("fact_id") if isinstance(claim, dict) else None)
        source = facts.get(fact_id)
        if source is None:
            problems.append(f"도구 결과에 없는 사실을 인용했다: {str(fact_id)[:60]}")
            continue
        if isinstance(claim, dict):
            for key in ("value", "unit", "subject"):
                if key in claim and claim[key] != source[key]:
                    problems.append(f"사실 {fact_id}의 {key}가 도구 결과와 다르다.")
        claimed.append(source)

    for quoted in QUOTE.findall(text):
        if quoted not in quotes:
            problems.append(f"인용이 도구 출력과 글자 그대로 같지 않다: 「{quoted[:40]}」")
    bare = QUOTE.sub(" ", text)

    ids = []

    def keep_id(match):
        ids.append(match.group(0))
        return chr(PLACEHOLDER_BASE + len(ids) - 1)

    masked = ID_REGEX.sub(keep_id, bare)
    for token in ids:
        if resolve(token, refs) is None:
            problems.append(f"도구 결과 참조 밖의 ID다: {token}")
    for pattern in MASKS:
        masked = pattern.sub(" ", masked)

    used = []
    for line in masked.split("\n"):
        subject = None
        model = None
        for sentence in SENTENCE_END.split(line):
            keyword = None
            position = 0
            tokens = []
            for match in PLACEHOLDER.finditer(sentence):
                tokens.append((match.start(), "id", ids[ord(match.group(0)) - PLACEHOLDER_BASE]))
            for match in MODEL_REGEX.finditer(sentence):
                tokens.append((match.start(), "model", match.group(1)))
            for match in KEYWORD_REGEX.finditer(sentence):
                tokens.append((match.start(), "keyword", match.group(0)))
            for match in NUMBER.finditer(sentence):
                tokens.append((match.start(), "number", match))
            tokens.sort(key=lambda entry: entry[0])
            for position, kind, payload in tokens:
                if kind == "id":
                    subject = resolve(payload, refs) or payload
                elif kind == "model":
                    model = payload
                elif kind == "keyword":
                    keyword = payload
                else:
                    raw, unit = payload.group(1), (payload.group(2) or "").strip()
                    number, decimals = parse_number(raw)
                    pool = [f for f in claimed if value_matches(f, number, decimals)]
                    if not pool:
                        problems.append(f"근거 사실이 없는 수치다: {raw}{unit}")
                        continue
                    if unit:
                        pool = [f for f in pool if f["unit"] == unit]
                        if not pool:
                            problems.append(f"수치 {raw}의 단위 {unit}가 근거 사실과 다르다.")
                            continue
                    related = []
                    for f in pool:
                        tokens_needed = subject_tokens(f["subject"])
                        if is_entity(f["subject"], refs):
                            if subject != f["subject"]:
                                continue
                        elif tokens_needed is not None and model not in tokens_needed:
                            continue
                        words = FIELD_KEYWORDS.get(f["field"], ("조사 결과",) if f["field"].startswith("findings_") else ())
                        if words and keyword not in words:
                            continue
                        related.append(f)
                    if not related:
                        problems.append(f"수치 {raw}{unit}와 대상·항목의 관계가 근거 사실과 맞지 않는다.")
                        continue
                    used.append(related[0]["fact_id"])

    for label, pattern in FORBIDDEN:
        for match in pattern.finditer(bare):
            tail = bare[match.end():]
            if "미확정" in match.group(0) or NEGATION.match(tail):
                continue
            problems.append(f"{label}: '{match.group(0)[:30]}'")
    if status is not None and status != "ERP_MATCH":
        for match in FINAL_NORMAL.finditer(bare):
            if not NEGATION.match(bare[match.end():]) and "아니" not in bare[max(0, match.start() - 6):match.start()]:
                problems.append(f"최종 정상 단정(현재 상태 {status}): '{match.group(0)}'")

    cited_ids = {resolve(token, refs) for token in ids}
    used_set = set(used)
    for result in results:
        touched = any(f["fact_id"] in used_set for f in result.get("facts", [])) or bool(cited_ids & set(result.get("refs", [])))
        if not touched:
            continue
        for options in result.get("must_say", []):
            if not any(option in text for option in options):
                problems.append(f"{result.get('tool')} 결과에 필요한 한정 표현이 빠졌다: {' / '.join(options)}")
    return {"passed": not problems, "problems": list(dict.fromkeys(problems)), "used_facts": list(dict.fromkeys(used))}
