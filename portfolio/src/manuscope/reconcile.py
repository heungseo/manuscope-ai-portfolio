"""승인된 정수 EA만으로 그룹 수불을 계산한다. ERP 기말은 실사가 아니다."""

from __future__ import annotations

import pandas as pd

from manuscope.schema import (
    GROUP_SCOPE,
    INT64_MAX,
    INT64_MIN,
    ValidationResult,
    _as_date,
    _as_int,
    _text,
)

FLOW = ("production", "outsourced", "sales")


def reconcile(
    validation: ValidationResult,
    *,
    opening_date=None,
    closing_date=None,
) -> pd.DataFrame:
    """기초 + 생산 + 외주 - 순판매 = 계산 기말. 결측 스냅숏은 0이 아니다.

    기간은 검증에 기록된 달력월을 따른다. 호출자가 다른 기초·기말을 주면 그 날짜로
    다시 계산하지 않고 전체 판정을 막는다.
    모수는 그 달의 기초·기말 스냅숏과 그 달의 이동·보류 품목이다. 다른 달의 재고만
    있는 품목은 이 달의 누락으로 만들지 않는다. 순판매는 반품이 판매보다 크면 음수다.
    사업장별 재고 근거가 없으면 scope_id는 GROUP만 사용한다.
    delta = 계산 기말 - ERP 기말. ERP 기말은 실사가 아니다.
    품목별 보류는 그 품목만 정상에서 제외한다. 테이블 누락, 열 누락, 기간 불일치,
    기준일 불일치, 귀속 불명 보류는 전체 실행을 정상으로 두지 않는다.
    한 품목이 최종 정상이려면 전역 차단이 없고, 그 품목의 기초·기말이 확인된 정수이며,
    보류 행이 없고, 계산 기말이 0 이상이며, delta가 0이어야 한다.
    final_normal은 그 조건의 ERP 수불 일치다. 실사가 맞다거나 원장에 오류가 없다는 뜻이 아니다.
    """
    period = validation.period
    try:
        period_opening = None if period is None else period.opening
        period_closing = None if period is None else period.closing
    except (ValueError, OverflowError):
        period = None
        period_opening = None
        period_closing = None
    caller_locked = False
    if period_opening is not None and opening_date is not None and _as_date(opening_date) != period_opening:
        caller_locked = True
    if period_closing is not None and closing_date is not None and _as_date(closing_date) != period_closing:
        caller_locked = True
    period_locked = period is None or caller_locked
    opening_date = period_opening
    closing_date = period_closing
    blocked_stock = set() if validation.stocks_usable else {("*",)}
    if validation.stocks_usable:
        blocked_stock = _blocked_stock_keys(validation.stock_issues)
    held_items = _held_items(validation.held_movements, period)
    flows, unreadable = _flows(validation.accepted_movements)
    stocks = validation.stocks if validation.stocks_usable else _empty_stocks()
    item_ids = sorted(set(flows) | held_items | _period_items(stocks, opening_date, closing_date))
    global_reasons = list(validation.global_reasons)
    if period_locked and "period_locked" not in global_reasons:
        global_reasons.append("period_locked")
    if unreadable and "unreadable_accepted" not in global_reasons:
        global_reasons.append("unreadable_accepted")
    global_incomplete = bool(global_reasons)

    rows = []
    for item_id in item_ids:
        opening = None if not validation.stocks_usable else _snapshot(validation.stocks, item_id, opening_date, blocked_stock)
        erp = None if not validation.stocks_usable else _snapshot(validation.stocks, item_id, closing_date, blocked_stock)
        production_raw, outsourced_raw, sales_raw = flows.get(item_id, (0, 0, 0))
        production, production_overflow = _publish(production_raw)
        outsourced, outsourced_overflow = _publish(outsourced_raw)
        sales, sales_overflow = _publish(sales_raw)
        component_overflow = production_overflow or outsourced_overflow or sales_overflow
        gaps = []
        flags = []
        calculated = None
        if component_overflow:
            flags.append("quantity_out_of_range")
        if opening is None:
            gaps.append("missing_opening")
        elif component_overflow:
            calculated = None
        else:
            calculated_raw = opening + production_raw + outsourced_raw - sales_raw
            calculated, calculated_overflow = _publish(calculated_raw)
            if calculated_overflow:
                flags.append("quantity_out_of_range")
            elif calculated < 0:
                flags.append("negative_closing")
        if erp is None:
            gaps.append("missing_erp_closing")
        if item_id in held_items:
            gaps.append("held_rows")
        gaps.extend(_snapshot_issue_codes(validation.stock_issues, item_id, opening_date, closing_date))
        delta = None
        if calculated is not None and erp is not None:
            delta, delta_overflow = _publish(calculated - erp)
            if delta_overflow:
                flags.append("quantity_out_of_range")
            elif delta != 0:
                flags.append("erp_delta")
        reasons = gaps + flags + global_reasons
        complete = not gaps
        final_normal = (
            not global_incomplete
            and complete
            and calculated is not None
            and calculated >= 0
            and delta == 0
        )
        rows.append(_row(item_id, opening, production, outsourced, sales, calculated, erp, delta, complete, final_normal, reasons))
    if not rows and global_incomplete:
        rows.append(_row(None, None, 0, 0, 0, None, None, None, False, False, global_reasons))
    run_normal = bool(rows) and not global_incomplete and all(row["final_normal"] for row in rows)
    notes = _post_notes(validation.accepted_movements)
    for row in rows:
        row["global_incomplete"] = global_incomplete
        row["run_normal"] = run_normal
        row["normal_scope"] = "erp_book_match"
        row["net_sales_negative"] = _negative_net_sales(row["sales"])
        row["as_of"] = validation.as_of
        row["as_of_defaulted"] = bool(validation.as_of_defaulted)
        row["post_approval_records"] = notes.get(row["item_id"], "")
    return _result_frame(rows)


def _row(item_id, opening, production, outsourced, sales, calculated, erp, delta, complete, final_normal, reasons):
    return {
        "item_id": item_id,
        "scope_id": GROUP_SCOPE,
        "opening": opening,
        "production": production,
        "outsourced": outsourced,
        "sales": sales,
        "calculated_closing": calculated,
        "erp_closing": erp,
        "delta": delta,
        "complete": complete,
        "final_normal": final_normal,
        "reasons": ";".join(reasons),
        "erp_is_physical_count": False,
    }


def _negative_net_sales(sales) -> bool:
    return isinstance(sales, int) and not isinstance(sales, bool) and sales < 0


def _nullable_int64(values):
    converted = []
    for value in values:
        if value is None:
            converted.append(pd.NA)
        else:
            converted.append(int(value))
    return pd.array(converted, dtype="Int64")


def _result_frame(rows: list[dict]) -> pd.DataFrame:
    columns = [
        "item_id", "scope_id", "opening", "production", "outsourced", "sales",
        "calculated_closing", "erp_closing", "delta", "complete", "final_normal",
        "reasons", "erp_is_physical_count", "global_incomplete", "run_normal", "normal_scope",
        "net_sales_negative", "as_of", "as_of_defaulted", "post_approval_records",
    ]
    integer_columns = ("opening", "production", "outsourced", "sales", "calculated_closing", "erp_closing", "delta")
    data = {column: [row[column] for row in rows] for column in columns}
    for column in integer_columns:
        data[column] = _nullable_int64(data[column])
    return pd.DataFrame(data)


def _empty_stocks() -> pd.DataFrame:
    return pd.DataFrame(columns=["snapshot_date", "item_id", "scope_id", "unit", "quantity", "source_ref"])


def _post_notes(movements: pd.DataFrame) -> dict[str, str]:
    notes: dict[str, list[str]] = {}
    if movements.empty or "post_approval_note" not in movements.columns:
        return {}
    for raw in movements.to_dict(orient="records"):
        item_id = _text(raw.get("item_id"))
        note = raw.get("post_approval_note")
        if item_id is None or note is None or note == "" or _is_blank(note):
            continue
        notes.setdefault(item_id, []).append(str(note))
    return {item_id: " | ".join(parts) for item_id, parts in notes.items()}


def _is_blank(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _publish(value: int):
    if INT64_MIN <= value <= INT64_MAX:
        return value, False
    return None, True


def _flows(movements: pd.DataFrame):
    totals: dict[str, list[int]] = {}
    unreadable = False
    if movements.empty or "quantity_ea" not in movements.columns:
        return {}, bool(not movements.empty)
    for raw in movements.to_dict(orient="records"):
        item_id = _text(raw.get("item_id"))
        quantity = _as_int(raw.get("quantity_ea"))
        if item_id is None or quantity is None:
            unreadable = True
            continue
        bucket = totals.setdefault(item_id, [0, 0, 0])
        kind = _text(raw.get("movement_type"))
        if kind == "production":
            bucket[0] += quantity
        elif kind == "outsourced":
            bucket[1] += quantity
        elif kind == "sale":
            bucket[2] += quantity
        elif kind == "return":
            bucket[2] -= quantity
        else:
            unreadable = True
    return {item_id: (values[0], values[1], values[2]) for item_id, values in totals.items()}, unreadable


def _snapshot(stocks: pd.DataFrame, item_id: str, snapshot_date, blocked: set[tuple]) -> int | None:
    if stocks.empty:
        return None
    for raw in stocks.to_dict(orient="records"):
        key = (_as_date(raw.get("snapshot_date")), _text(raw.get("item_id")), _text(raw.get("scope_id")))
        if key in blocked or key[2] != GROUP_SCOPE:
            continue
        if key[1] == item_id and key[0] == snapshot_date:
            return _as_int(raw.get("quantity"))
    return None


def _blocked_stock_keys(stock_issues: pd.DataFrame) -> set[tuple]:
    blocked = set()
    if stock_issues.empty:
        return blocked
    for raw in stock_issues.to_dict(orient="records"):
        parts = str(raw.get("row_id") or "").split("|")
        if len(parts) != 3:
            continue
        blocked.add((_as_date(parts[0]), _text(parts[1]), _text(parts[2])))
    return blocked


def _held_items(held: pd.DataFrame, period) -> set[str]:
    if held.empty or "item_id" not in held.columns or period is None:
        return set()
    found = set()
    for raw in held.to_dict(orient="records"):
        item_id = _text(raw.get("item_id"))
        day = _as_date(raw.get("day"))
        if item_id is None:
            continue
        if day is None or period.start <= day <= period.end:
            found.add(item_id)
    return found


def _period_items(stocks: pd.DataFrame, opening_date, closing_date) -> set[str]:
    if stocks.empty or opening_date is None or closing_date is None:
        return set()
    found = set()
    for raw in stocks.to_dict(orient="records"):
        key = (_as_date(raw.get("snapshot_date")), _text(raw.get("item_id")), _text(raw.get("scope_id")))
        if key[2] != GROUP_SCOPE or key[1] is None:
            continue
        if key[0] == opening_date or key[0] == closing_date:
            found.add(key[1])
    return found


def _snapshot_issue_codes(stock_issues: pd.DataFrame, item_id: str, opening_date, closing_date) -> list[str]:
    if stock_issues.empty or opening_date is None or closing_date is None:
        return []
    codes = []
    for raw in stock_issues.to_dict(orient="records"):
        parts = str(raw.get("row_id") or "").split("|")
        if len(parts) != 3 or _text(parts[1]) != item_id or _text(parts[2]) != GROUP_SCOPE:
            continue
        if _as_date(parts[0]) not in {opening_date, closing_date}:
            continue
        code = raw.get("issue_code")
        if code and code not in codes:
            codes.append(code)
    return codes
