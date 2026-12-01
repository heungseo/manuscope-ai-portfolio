"""합성 수불 자료의 스키마 검사. 입력 프레임은 변경하지 않는다.

기본 기간은 2026년 9월이다. 다른 기간은 한 달력월이어야 하고, 기초는 전월 마지막일,
기말은 당월 마지막일이다. 그 형태가 아니면 그 기간으로 계산하지 않고 전체 판정을 막는다.

분석 기준일 as_of를 생략하면 그 달의 기말로 두고 생략했음을 기록한다.
월말 장부의 기준일은 기말 이후이며 상한이 없다. 월중 기준일로 월말 장부를 분석하지 않는다.
시스템 현재일은 쓰지 않는다. 기준일까지 완료된 승인만 인정한다.

여러 달이 한 입력에 섞여 있으면 선택 월의 기초·기말과 그 달의 이동만 계산한다.
다른 달의 재고 품목은 이 달의 누락으로 만들지 않고, 다른 달의 이동은 정상 수량에 넣지 않는다.

approval_state는 원천 입력이 이미 승인된 행이라고 적은 표시다. 승인 대장의 행과
연결되어 있지 않다. BOX를 EA로 바꾸는 권한은 승인 대장의 후보 ID
CONV-{item_id}-{ea_per_box} 가 현재 입수와 정확히 같을 때만 생긴다.
추천 후보는 승인 값을 만들거나 바꾸지 않는다.

판매 음수는 반품으로 바꾸지 않고 보류한다. 반품은 양수 return만 순판매에서 뺀다.
수량은 부호 있는 64비트 정수만 받는다. 문자열, 실수, 무한대, 범위를 벗어난 정수는
0으로 바꾸거나 반올림하지 않고 보류한다.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Mapping

import pandas as pd

PERIOD_START = date(2026, 9, 1)
PERIOD_END = date(2026, 9, 30)
OPENING_DATE = date(2026, 8, 31)
CLOSING_DATE = date(2026, 9, 30)
GROUP_SCOPE = "GROUP"
INT64_MIN = -2**63
INT64_MAX = 2**63 - 1


class _Missing:
    pass


_MISSING = _Missing()


@dataclass(frozen=True)
class Period:
    """한 달력월. 기초는 전월 마지막일, 기말은 당월 마지막일이다."""

    year: int
    month: int

    def __post_init__(self):
        if isinstance(self.year, bool) or isinstance(self.month, bool):
            raise ValueError("기간의 연월은 정수여야 한다.")
        if not isinstance(self.year, int) or not isinstance(self.month, int):
            raise ValueError("기간의 연월은 정수여야 한다.")

    @property
    def start(self) -> date:
        return date(self.year, self.month, 1)

    @property
    def end(self) -> date:
        if self.month == 12:
            return date(self.year, 12, 31)
        return date(self.year, self.month + 1, 1) - timedelta(days=1)

    @property
    def opening(self) -> date:
        return self.start - timedelta(days=1)

    @property
    def closing(self) -> date:
        return self.end
ITEM_PROCESSES = {"사출", "성형"}

ITEM_COLUMNS = [
    "item_id", "name", "process", "color", "size", "part", "ea_per_box", "base_unit",
]
SITE_COLUMNS = ["site_id", "process", "machine_id", "valid_from", "valid_to"]
MOVEMENT_COLUMNS = [
    "row_id", "day", "site_id", "machine_id", "movement_type", "raw_item",
    "item_id", "unit", "quantity", "source_ref", "approval_state",
]
STOCK_COLUMNS = ["snapshot_date", "item_id", "scope_id", "unit", "quantity", "source_ref"]
APPROVAL_COLUMNS = [
    "proposal_id", "reviewer", "decision", "reason", "timestamp", "candidate_id",
]
TRUTH_COLUMNS = [
    "scenario_id", "row_id", "item_id", "scope_id", "anomaly_type", "expected_block", "label",
]
REQUIRED_TABLES = ("items", "site_machines", "movements", "stocks", "approvals")

MOVEMENT_TYPES = {"production", "outsourced", "sale", "return"}
REQUIRED_MOVEMENT = [
    "row_id", "day", "site_id", "movement_type", "raw_item", "unit",
    "quantity", "source_ref", "approval_state",
]
REQUIRED_ITEM = ["item_id", "name", "process", "base_unit"]
REQUIRED_SITE = ["site_id", "process", "machine_id", "valid_from", "valid_to"]
REQUIRED_STOCK = ["snapshot_date", "item_id", "scope_id", "unit", "quantity", "source_ref"]
REQUIRED_APPROVAL = [
    "proposal_id", "reviewer", "decision", "reason", "timestamp", "candidate_id",
]


@dataclass
class ValidationResult:
    accepted_movements: pd.DataFrame
    held_movements: pd.DataFrame
    issues: pd.DataFrame
    stock_issues: pd.DataFrame
    items: pd.DataFrame
    stocks: pd.DataFrame
    site_machines: pd.DataFrame
    approvals: pd.DataFrame
    missing_tables: tuple[str, ...] = ()
    structural_block: bool = False
    unattributed_hold: bool = False
    global_reasons: tuple[str, ...] = field(default_factory=tuple)
    stocks_usable: bool = True
    period: Period | None = None
    as_of: date | None = None
    as_of_defaulted: bool = False
    post_approvals: pd.DataFrame | None = None


def validate(
    data: Mapping[str, pd.DataFrame],
    *,
    period: Period | None = None,
    period_start=_MISSING,
    period_end=_MISSING,
    as_of=_MISSING,
) -> ValidationResult:
    """필수 열·키·단위·승인·호기 귀속을 검사하고 통과 행만 돌려준다.

    결측은 0으로 바꾸지 않는다. 평가 라벨 프레임이 있어도 읽지 않는다.
    표가 없는 경우는 빈 표와 다르며, 구조가 깨지면 예외 없이 계산을 막는다.
    기간을 생략하면 2026년 9월이다. as_of를 생략하면 그 달의 기말이며 현재일을 쓰지 않는다.
    나타낼 수 없는 연월은 예외 없이 기간 오류로 막는다.
    """
    issues: list[dict] = []
    missing_tables = tuple(name for name in REQUIRED_TABLES if name not in data)
    for name in missing_tables:
        issues.append(_issue("missing_table", None, name, "필수 테이블이 없다. 빈 테이블로 보지 않는다."))

    frames = {name: _table(data, name, _columns_for(name)) for name in REQUIRED_TABLES}
    broken: set[str] = set()
    for name, columns in (
        ("items", ITEM_COLUMNS),
        ("site_machines", SITE_COLUMNS),
        ("movements", MOVEMENT_COLUMNS),
        ("stocks", STOCK_COLUMNS),
        ("approvals", APPROVAL_COLUMNS),
    ):
        missing = [column for column in columns if column not in frames[name].columns]
        if missing:
            broken.add(name)
            issues.append(_issue("missing_column", None, name, "필수 열 없음: " + ",".join(missing)))

    resolved_period, period_locked = _resolve_period(period, period_start, period_end)
    as_of_date, as_of_defaulted, as_of_mismatch = _resolve_as_of(as_of, resolved_period)
    if period_locked:
        issues.append(_issue(
            "period_locked", None, "movements",
            "기간은 달력으로 나타낼 수 있는 한 달이어야 한다. 기초는 전월 마지막일, 기말은 당월 마지막일이다.",
        ))
    if as_of_mismatch:
        issues.append(_issue(
            "as_of_mismatch", None, "approvals",
            "월말 장부의 기준일은 그 달의 기말 이후여야 하며 상한은 없다. 월중 기준일은 쓰지 않는다.",
        ))

    items = frames["items"]
    sites = frames["site_machines"]
    movements = frames["movements"]
    stocks = frames["stocks"]
    approvals = frames["approvals"]
    usable_items, known_items = _usable_items(items, issues) if "items" not in broken else ({}, set())
    ambiguous_items = _duplicate_values(items, "item_id") if "items" not in broken else set()
    if ambiguous_items:
        for item_id in sorted(ambiguous_items):
            issues.append(_issue("duplicate_key", item_id, "items", "품목 ID가 중복이다. 첫 행을 채택하지 않는다."))
    ambiguous_machines = _ambiguous_machines(sites, issues) if "site_machines" not in broken else set()
    valid_approvals = _valid_approvals(approvals, issues) if "approvals" not in broken else []
    approvals_in_window = [] if as_of_mismatch or as_of_date is None else _approvals_through(valid_approvals, as_of_date)

    accepted_positions: list[int] = []
    held_positions: list[int] = []
    ea_values: list[int] = []
    post_flags: list[bool] = []
    post_notes: list[str] = []
    post_rows: list[dict] = []
    unattributed = False
    movements_blocked = "movements" in broken or "movements" in missing_tables or period_locked
    if not movements_blocked:
        duplicate_ids = _duplicate_values(movements, "row_id")
        for position, raw in enumerate(movements.to_dict(orient="records")):
            row_issues = _movement_issues(
                raw, usable_items, known_items, ambiguous_items, sites, ambiguous_machines,
                approvals_in_window, duplicate_ids, resolved_period,
            )
            if row_issues:
                issues.extend(row_issues)
                held_positions.append(position)
                if _text(raw.get("item_id")) is None:
                    unattributed = True
                continue
            quantity_ea, conversion_issue = _quantity_ea(raw, usable_items)
            if conversion_issue is not None:
                issues.append(conversion_issue)
                held_positions.append(position)
                if _text(raw.get("item_id")) is None:
                    unattributed = True
                continue
            records = _post_approval_records(raw, usable_items.get(_text(raw.get("item_id"))), approvals_in_window)
            accepted_positions.append(position)
            ea_values.append(quantity_ea)
            post_flags.append(bool(records))
            post_notes.append(" | ".join(record["note"] for record in records))
            post_rows.extend(records)

    if "stocks" not in broken and "stocks" not in missing_tables:
        issues.extend(_stock_issues(stocks, usable_items, known_items, ambiguous_items, resolved_period))
        if _selected_month_stock_is_unattributed(stocks, resolved_period):
            unattributed = True

    structural = bool(missing_tables or broken or period_locked or as_of_mismatch)
    reasons = []
    if missing_tables:
        reasons.append("missing_table")
    if broken:
        reasons.append("missing_column")
    if period_locked:
        reasons.append("period_locked")
    if as_of_mismatch:
        reasons.append("as_of_mismatch")
    if unattributed:
        reasons.append("unattributed_hold")

    accepted = _with_added_columns(
        _rows_at(movements, accepted_positions),
        quantity_ea=pd.array(ea_values, dtype="Int64"),
        post_approval=post_flags,
        post_approval_note=post_notes,
    )
    held = _rows_at(movements, held_positions)
    issue_frame = pd.DataFrame(issues, columns=["issue_code", "row_id", "table", "message"])
    stock_issue_frame = issue_frame[issue_frame["table"] == "stocks"].reset_index(drop=True)
    post_frame = pd.DataFrame(post_rows, columns=[
        "row_id", "proposal_id", "reviewer", "reason", "approval_date",
        "movement_day", "source_ref", "candidate_id", "note",
    ])
    return ValidationResult(
        accepted_movements=accepted,
        held_movements=held,
        issues=issue_frame,
        stock_issues=stock_issue_frame,
        items=items,
        stocks=stocks,
        site_machines=sites,
        approvals=approvals,
        missing_tables=missing_tables,
        structural_block=structural,
        unattributed_hold=unattributed,
        global_reasons=tuple(reasons),
        stocks_usable="stocks" not in missing_tables and "stocks" not in broken,
        period=resolved_period,
        as_of=as_of_date,
        as_of_defaulted=as_of_defaulted,
        post_approvals=post_frame,
    )


def _movement_issues(
    raw, usable_items, known_items, ambiguous_items, sites, ambiguous_machines,
    valid_approvals, duplicate_ids, period,
):
    row_id = _text(raw.get("row_id"))
    found = []
    if row_id is not None and row_id in duplicate_ids:
        found.append(_issue("duplicate_key", row_id, "movements", "같은 row_id가 둘 이상이다."))
        return found
    for column in REQUIRED_MOVEMENT:
        if _is_missing(raw.get(column)):
            found.append(_issue("missing_value", row_id, "movements", f"{column} 결측. 0으로 대체하지 않음."))
    if found:
        return found

    day = _as_date(raw.get("day"))
    if day is None:
        found.append(_issue("invalid_date", row_id, "movements", "날짜를 읽을 수 없다."))
    elif period is None or day < period.start or day > period.end:
        found.append(_issue("date_out_of_range", row_id, "movements", "이동 일자가 선택한 달력월 밖이다."))

    movement_type = _text(raw.get("movement_type"))
    if movement_type not in MOVEMENT_TYPES:
        found.append(_issue("invalid_type", row_id, "movements", "허용되지 않은 이동 유형이다."))

    item_id = _text(raw.get("item_id"))
    state = _text(raw.get("approval_state"))
    item = usable_items.get(item_id) if item_id is not None else None
    if item_id is None or state != "approved":
        found.append(_issue("unapproved_mapping", row_id, "movements", "품목 매핑이 승인되지 않았다."))
    elif item_id in ambiguous_items:
        found.append(_issue("ambiguous_item", row_id, "movements", "중복 품목 마스터는 사용하지 않는다."))
    elif item_id in known_items and item is None:
        found.append(_issue("invalid_master", row_id, "movements", "품목 마스터 값이 유효하지 않아 사용하지 않는다."))
    elif item is None:
        found.append(_issue("unknown_item", row_id, "movements", "품목 마스터에 없는 item_id이다."))

    quantity, quantity_issue = _parse_int(raw.get("quantity"))
    if quantity_issue == "missing":
        found.append(_issue("non_integer_quantity", row_id, "movements", "수량은 64비트 정수여야 한다."))
    elif quantity_issue == "out_of_range":
        found.append(_issue("quantity_out_of_range", row_id, "movements", "수량이 64비트 정수 범위를 벗어난다."))
    elif quantity_issue == "not_integer":
        found.append(_issue("non_integer_quantity", row_id, "movements", "문자열·실수 수량은 정수로 바꾸지 않는다."))
    elif movement_type == "sale" and quantity is not None and quantity < 0:
        found.append(_issue(
            "negative_sale", row_id, "movements",
            "음수 판매는 반품으로 바꾸지 않는다. 확인된 반품은 양수 return이어야 한다.",
        ))
    elif movement_type == "return" and quantity is not None and quantity <= 0:
        found.append(_issue("non_positive_return", row_id, "movements", "반품은 양수 return만 받는다."))
    elif movement_type not in {"sale", "return"} and quantity is not None and quantity < 0:
        found.append(_issue("negative_quantity", row_id, "movements", "판매 외 이동의 음수 수량은 받지 않는다."))

    if item is not None and quantity_issue is None and not found:
        unit_issue = _unit_issue(row_id, _text(raw.get("unit")), item, valid_approvals)
        if unit_issue is not None:
            found.append(unit_issue)

    machine_issue = _machine_issue(
        row_id, movement_type, _text(raw.get("machine_id")), _text(raw.get("site_id")),
        day, None if item is None else item.get("process"), sites, ambiguous_machines,
    )
    if machine_issue is not None:
        found.append(machine_issue)
    return found


def _unit_issue(row_id, unit, item, valid_approvals):
    if unit == "EA" and item.get("base_unit") == "EA":
        return None
    if unit == "BOX" and item.get("base_unit") == "EA":
        per_box = item.get("ea_per_box")
        if per_box is None or per_box <= 0:
            return _issue("unconfirmed_conversion", row_id, "movements", "BOX 환산 입수가 없다.")
        return _conversion_issue(row_id, item["item_id"], per_box, valid_approvals)
    return _issue("unit_mismatch", row_id, "movements", "EA로 확정할 수 없는 단위이다.")


def _conversion_issue(row_id, item_id, per_box, valid_approvals):
    candidate = f"CONV-{item_id}-{per_box}"
    approved = [
        row for row in valid_approvals
        if _text(row.get("candidate_id")) == candidate and _text(row.get("decision")) == "approve"
    ]
    rejected = [
        row for row in valid_approvals
        if _text(row.get("candidate_id")) == candidate and _text(row.get("decision")) == "reject"
    ]
    if approved and rejected:
        evidence = ",".join(_text(row.get("proposal_id")) or "" for row in approved + rejected)
        return _issue(
            "conversion_conflict", row_id, "movements",
            f"같은 입수 승인·거절이 충돌한다. 후보 {candidate}. 근거 {evidence}.",
        )
    if approved:
        return None
    return _issue(
        "unconfirmed_conversion", row_id, "movements",
        f"현재 입수 {per_box} EA/BOX에 대한 승인이 없다.",
    )


def _quantity_ea(raw, usable_items):
    quantity, _issue_name = _parse_int(raw.get("quantity"))
    unit = _text(raw.get("unit"))
    if unit != "BOX":
        return quantity, None
    per_box = usable_items[_text(raw.get("item_id"))]["ea_per_box"]
    product = quantity * per_box
    if product < INT64_MIN or product > INT64_MAX:
        return None, _issue(
            "quantity_out_of_range", _text(raw.get("row_id")), "movements",
            "BOX 환산 결과가 64비트 정수 범위를 벗어난다. 원본 행은 바꾸지 않는다.",
        )
    return product, None


def _machine_issue(row_id, movement_type, machine_id, site_id, day, item_process, sites, ambiguous_machines):
    if movement_type == "production" and machine_id is None:
        return _issue("missing_machine", row_id, "movements", "생산 이동에는 호기가 필요하다.")
    if machine_id is None:
        return None
    if machine_id in ambiguous_machines:
        return _issue("machine_period_conflict", row_id, "movements", "호기 유효기간이 겹쳐 하나를 고르지 않는다.")
    matches = []
    if "machine_id" in sites.columns:
        for raw in sites.to_dict(orient="records"):
            if _text(raw.get("machine_id")) != machine_id or _text(raw.get("site_id")) != site_id:
                continue
            start = _as_date(raw.get("valid_from"))
            end = _as_date(raw.get("valid_to"))
            if start is None or end is None or day is None or not (start <= day <= end):
                continue
            matches.append(raw)
    if not matches:
        return _issue("machine_site_conflict", row_id, "movements", "호기가 사업장·유효기간과 맞지 않는다.")
    if item_process is None:
        return None
    if any(_text(raw.get("process")) == item_process for raw in matches):
        return None
    return _issue("machine_process_conflict", row_id, "movements", "호기 공정이 품목의 사출/성형과 다르다.")


def _usable_items(items: pd.DataFrame, issues: list[dict]) -> tuple[dict[str, dict], set[str]]:
    if items.empty or "item_id" not in items.columns:
        return {}, set()
    duplicated = _duplicate_values(items, "item_id")
    known = {item_id for item_id in items["item_id"].map(_text) if item_id is not None}
    usable = {}
    for raw in items.to_dict(orient="records"):
        item_id = _text(raw.get("item_id"))
        if item_id is None or item_id in duplicated:
            continue
        missing = [column for column in REQUIRED_ITEM if _is_missing(raw.get(column))]
        process = _text(raw.get("process"))
        base_unit = _text(raw.get("base_unit"))
        if missing or process not in ITEM_PROCESSES or base_unit != "EA":
            issues.append(_issue("invalid_master", item_id, "items", "품목 필수값 또는 기준 단위가 유효하지 않다."))
            continue
        per_box, per_box_issue = _parse_int(raw.get("ea_per_box"))
        if per_box_issue == "missing":
            per_box = None
        elif per_box_issue is not None or per_box <= 0:
            issues.append(_issue("invalid_master", item_id, "items", "입수는 양의 64비트 정수이거나 결측이어야 한다."))
            continue
        usable[item_id] = {
            "item_id": item_id,
            "process": process,
            "base_unit": base_unit,
            "ea_per_box": per_box,
        }
    return usable, known


def _ambiguous_machines(sites: pd.DataFrame, issues: list[dict]) -> set[str]:
    if sites.empty or "machine_id" not in sites.columns:
        return set()
    windows: dict[str, list[tuple[date, date]]] = {}
    for raw in sites.to_dict(orient="records"):
        machine_id = _text(raw.get("machine_id"))
        missing = [column for column in REQUIRED_SITE if _is_missing(raw.get(column))]
        if machine_id is None or missing or _text(raw.get("process")) not in ITEM_PROCESSES:
            issues.append(_issue("invalid_master", machine_id, "site_machines", "호기 마스터 필수값이 유효하지 않다."))
            continue
        start = _as_date(raw.get("valid_from"))
        end = _as_date(raw.get("valid_to"))
        if start is None or end is None or start > end:
            issues.append(_issue("invalid_master", machine_id, "site_machines", "호기 유효기간을 읽을 수 없다."))
            continue
        windows.setdefault(machine_id, []).append((start, end))
    ambiguous = set()
    for machine_id, spans in windows.items():
        for index, (start, end) in enumerate(spans):
            if any(start <= other_end and other_start <= end for other_index, (other_start, other_end) in enumerate(spans) if other_index != index):
                ambiguous.add(machine_id)
                issues.append(_issue(
                    "machine_period_conflict", machine_id, "site_machines",
                    "같은 호기의 유효기간이 겹친다. 하나를 고르지 않는다.",
                ))
                break
    return ambiguous


def _resolve_period(period, period_start, period_end):
    start = PERIOD_START if period_start is _MISSING else _as_date(period_start)
    end = PERIOD_END if period_end is _MISSING else _as_date(period_end)
    if period is not None:
        if not isinstance(period, Period):
            return None, True
        try:
            period_start_date = period.start
            period_end_date = period.end
            period.opening
            period.closing
        except (ValueError, OverflowError):
            return None, True
        if period_start is not _MISSING and start != period_start_date:
            return None, True
        if period_end is not _MISSING and end != period_end_date:
            return None, True
        return period, False
    if start is None or end is None:
        return None, True
    built = _period_from_bounds(start, end)
    if built is None:
        return None, True
    return built, False


def _period_from_bounds(start: date, end: date):
    if start.day != 1 or start.year != end.year or start.month != end.month:
        return None
    try:
        built = Period(start.year, start.month)
    except ValueError:
        return None
    if built.start != start or built.end != end:
        return None
    return built


def _resolve_as_of(as_of, period):
    if period is None:
        if as_of is _MISSING or as_of is None:
            return None, False, False
        parsed = _as_date(as_of)
        return parsed, False, True
    if as_of is _MISSING or as_of is None:
        return period.closing, True, False
    parsed = _as_date(as_of)
    if parsed is None or parsed < period.closing:
        return parsed, False, True
    return parsed, False, False


def _approvals_through(approvals: list[dict], as_of: date) -> list[dict]:
    kept = []
    for raw in approvals:
        stamp = _as_date(raw.get("timestamp"))
        decision = _text(raw.get("decision"))
        if stamp is not None and stamp <= as_of and decision in {"approve", "reject"}:
            kept.append(raw)
    return kept


def _post_approval_records(raw, item, approvals: list[dict]) -> list[dict]:
    if item is None or _text(raw.get("unit")) != "BOX":
        return []
    day = _as_date(raw.get("day"))
    candidate = f"CONV-{item['item_id']}-{item.get('ea_per_box')}"
    records = []
    for approval in approvals:
        if _text(approval.get("candidate_id")) != candidate or _text(approval.get("decision")) != "approve":
            continue
        stamp = _as_date(approval.get("timestamp"))
        if day is None or stamp is None or not day < stamp:
            continue
        note = (
            f"reviewer={_text(approval.get('reviewer'))};"
            f"reason={_text(approval.get('reason'))};"
            f"approval_date={stamp.isoformat()};"
            f"source_ref={_text(raw.get('source_ref'))};"
            f"candidate_id={candidate}"
        )
        records.append({
            "row_id": _text(raw.get("row_id")),
            "proposal_id": _text(approval.get("proposal_id")),
            "reviewer": _text(approval.get("reviewer")),
            "reason": _text(approval.get("reason")),
            "approval_date": stamp,
            "movement_day": day,
            "source_ref": _text(raw.get("source_ref")),
            "candidate_id": candidate,
            "note": note,
        })
    return records


def _valid_approvals(approvals: pd.DataFrame, issues: list[dict]) -> list[dict]:
    if approvals.empty or any(column not in approvals.columns for column in APPROVAL_COLUMNS):
        return []
    duplicated = _duplicate_values(approvals, "proposal_id")
    for proposal_id in sorted(duplicated):
        issues.append(_issue("duplicate_key", proposal_id, "approvals", "승인 ID가 중복이다. 해당 기록을 쓰지 않는다."))
    valid = []
    for raw in approvals.to_dict(orient="records"):
        proposal_id = _text(raw.get("proposal_id"))
        if proposal_id is None or proposal_id in duplicated:
            if proposal_id is None:
                issues.append(_issue("missing_value", None, "approvals", "승인 ID가 없다."))
            continue
        missing = [column for column in REQUIRED_APPROVAL if _is_missing(raw.get(column))]
        decision = _text(raw.get("decision"))
        if missing or decision not in {"approve", "reject", "pending"} or _as_date(raw.get("timestamp")) is None:
            issues.append(_issue("invalid_master", proposal_id, "approvals", "승인 기록의 필수값 또는 결정이 유효하지 않다."))
            continue
        valid.append(raw)
    return valid


def _stock_issues(
    stocks: pd.DataFrame, usable_items: dict[str, dict], known_items: set[str],
    ambiguous_items: set[str], period: Period | None,
) -> list[dict]:
    found = []
    if stocks.empty:
        return found
    rows = []
    counts: dict[tuple, int] = {}
    for raw in stocks.to_dict(orient="records"):
        key = (
            _as_date(raw.get("snapshot_date")),
            _text(raw.get("item_id")),
            _text(raw.get("scope_id")),
        )
        label = "|".join("" if part is None else str(part) for part in key)
        rows.append((raw, key, label))
        if None not in key:
            counts[key] = counts.get(key, 0) + 1
    for raw, key, label in rows:
        if _is_missing(raw.get("source_ref")):
            found.append(_issue("unconfirmed_snapshot", label, "stocks", "스냅숏 원천 참조가 없어 비교하지 않는다."))
        if None in key:
            found.append(_issue("missing_value", label, "stocks", "스냅숏 키가 비어 있다."))
            continue
        item_id = key[1]
        if item_id in ambiguous_items or (item_id in known_items and item_id not in usable_items):
            found.append(_issue("ambiguous_item", label, "stocks", "확정되지 않은 품목의 스냅숏은 비교하지 않는다."))
        elif item_id not in usable_items:
            found.append(_issue("unknown_snapshot_item", label, "stocks", "마스터에 없는 스냅숏은 비교하지 않는다."))
        if counts[key] > 1:
            found.append(_issue("duplicate_key", label, "stocks", "같은 스냅숏 키가 중복이다."))
            continue
        if period is not None and key[0] not in {period.opening, period.closing}:
            found.append(_issue(
                "snapshot_period_mismatch", label, "stocks",
                "스냅숏 일자가 이 달의 기초일 또는 기말이 아니다.",
            ))
        if _text(raw.get("unit")) != "EA":
            found.append(_issue("stock_unit_mismatch", label, "stocks", "EA가 아닌 스냅숏은 수불에 넣지 않는다."))
        if not _is_missing(raw.get("quantity")):
            _quantity, quantity_issue = _parse_int(raw.get("quantity"))
            if quantity_issue is not None:
                code = "quantity_out_of_range" if quantity_issue == "out_of_range" else "non_integer_quantity"
                found.append(_issue(code, label, "stocks", "스냅숏 수량은 64비트 정수이거나 결측이어야 한다."))
    return found


def _selected_month_stock_is_unattributed(stocks: pd.DataFrame, period: Period | None) -> bool:
    if period is None or stocks.empty:
        return False
    if not {"snapshot_date", "item_id", "scope_id"} <= set(stocks.columns):
        return False
    for raw in stocks.to_dict(orient="records"):
        if _as_date(raw.get("snapshot_date")) not in {period.opening, period.closing}:
            continue
        if _text(raw.get("scope_id")) != GROUP_SCOPE:
            continue
        if _text(raw.get("item_id")) is None:
            return True
    return False


def _rows_at(frame: pd.DataFrame, positions: list[int]) -> pd.DataFrame:
    """원본 행 위치로 고른다. 같은 인덱스 라벨이 여러 행이어도 서로 합치지 않는다."""
    if not positions:
        return frame.iloc[0:0].copy()
    return frame.iloc[list(positions)].copy()


def _with_added_columns(frame: pd.DataFrame, **added) -> pd.DataFrame:
    original = frame.index
    numbered = frame.reset_index(drop=True)
    for name, values in added.items():
        numbered[name] = values
    numbered.index = original
    return numbered


def _columns_for(name: str) -> list[str]:
    return {
        "items": ITEM_COLUMNS,
        "site_machines": SITE_COLUMNS,
        "movements": MOVEMENT_COLUMNS,
        "stocks": STOCK_COLUMNS,
        "approvals": APPROVAL_COLUMNS,
    }[name]


def _table(data: Mapping[str, pd.DataFrame], name: str, columns: list[str]) -> pd.DataFrame:
    frame = data.get(name)
    if not isinstance(frame, pd.DataFrame):
        return pd.DataFrame(columns=columns)
    return frame.copy(deep=True)


def _issue(code: str, row_id, table: str, message: str) -> dict:
    return {"issue_code": code, "row_id": row_id, "table": table, "message": message}


def _duplicate_values(frame: pd.DataFrame, column: str) -> set[str]:
    if column not in frame.columns or frame.empty:
        return set()
    values = frame[column].map(_text)
    counts = values.value_counts(dropna=True)
    return set(counts[counts > 1].index)


def _text(value):
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text or None


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _parse_int(value):
    """정수와 거절 사유를 돌려준다. 사유는 missing, not_integer, out_of_range 중 하나다."""
    if _is_missing(value) or isinstance(value, bool):
        return None, "missing"
    if isinstance(value, str) or isinstance(value, float) or isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None, "out_of_range"
        return None, "not_integer"
    if isinstance(value, numbers.Integral):
        number = int(value)
        if number < INT64_MIN or number > INT64_MAX:
            return None, "out_of_range"
        return number, None
    return None, "not_integer"


def _as_int(value):
    number, issue = _parse_int(value)
    if issue is not None:
        return None
    return number


def _as_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if _is_missing(value):
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()
