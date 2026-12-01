"""자연어 질의의 접근 범위: 한 실행 폴더의 한 실행·한 차수.

보고서 JSON의 hash를 다시 계산해 감사 로그(passes)의 기록과 맞아야 쓰고, 입력 표는 보고서 매니페스트의
입력 hash와 맞아야 쓴다. 감사 로그는 SQLite 읽기 전용 모드로 연다. 이 모듈은 아무것도 쓰지 않는다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from manuscope_agent.audit import AuditStore
from manuscope_agent.orchestrator import recompute_report_hash
from manuscope_agent.tables import input_hashes, load_tables


class ContextError(RuntimeError):
    pass


@dataclass
class RunContext:
    folder: Path
    run_id: str
    pass_no: int
    report: dict
    audit: dict
    tables: dict[str, pd.DataFrame] = field(repr=False)
    integrity: dict = field(default_factory=dict)

    @property
    def synthetic_only(self) -> bool:
        scope = self.report.get("data_scope") or {}
        return scope.get("kind") == "synthetic_demo" and scope.get("performance_evaluation") is False

    def report_ref(self, pointer: str) -> str:
        return f"report:{self.run_id}/pass{self.pass_no}#{pointer}"


def load_context(folder: Path | str, *, run_id: str | None = None, pass_no: int | None = None) -> RunContext:
    folder = Path(folder)
    store = AuditStore.open_readonly(folder / "audit.sqlite")
    try:
        runs = [row[0] for row in store.connection.execute("SELECT run_id FROM runs ORDER BY run_id").fetchall()]
        if not runs:
            raise ContextError("감사 로그에 실행 기록이 없다.")
        if run_id is None:
            if len(runs) > 1:
                raise ContextError("실행이 여러 개다. --run으로 하나를 고른다: " + ", ".join(runs))
            run_id = runs[0]
        if run_id not in runs:
            raise ContextError(f"이 폴더의 감사 로그에 없는 실행이다: {run_id}")
        passes = store.passes(run_id)
        if not passes:
            raise ContextError("실행 차수 기록이 없다.")
        chosen = passes[-1] if pass_no is None else next((p for p in passes if p["pass_no"] == pass_no), None)
        if chosen is None:
            raise ContextError(f"없는 실행 차수다: {pass_no}")
        report_path = folder / f"pass{chosen['pass_no']}.json"
        if not report_path.exists():
            raise ContextError(f"보고서 파일이 없다: {report_path.name}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("run_id") != run_id or report.get("pass_no") != chosen["pass_no"]:
            raise ContextError("보고서의 실행·차수가 감사 로그와 다르다.")
        recomputed = recompute_report_hash(report)
        if recomputed != report.get("report_hash") or recomputed != chosen["report_hash"]:
            raise ContextError("보고서 hash가 감사 로그 기록과 다르다. 바뀐 보고서로는 답하지 않는다.")
        tables = load_tables(folder / "inputs")
        expected_inputs = report["manifest"]["input_hashes"]
        if input_hashes(tables) != expected_inputs:
            raise ContextError("입력 표 hash가 보고서 매니페스트와 다르다. 바뀐 입력으로는 답하지 않는다.")
        events = store.events(run_id)
        decisions = store.decisions(run_id)
        audit = {
            "run": store.run(run_id),
            "passes": [{key: p[key] for key in ("pass_no", "time", "status", "report_hash")} for p in passes],
            "events": events,
            "decisions": decisions,
        }
    finally:
        store.close()
    return RunContext(
        folder=folder, run_id=run_id, pass_no=chosen["pass_no"], report=report, audit=audit, tables=tables,
        integrity={
            "report_hash": report["report_hash"],
            "report_hash_matches_audit": True,
            "inputs_match_manifest": True,
            "audit_opened_read_only": True,
        },
    )
