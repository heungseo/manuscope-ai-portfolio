"""SQLite 감사 로그와 실행 상태. 모든 표는 추가만 가능하다.

수정·삭제는 트리거가 막는다. 같은 제안에 대한 최종 결정(승인·거절)은 하나만 들어간다.
원본 자료와 확정 연구 결과는 이 저장소에 쓰지 않고 hash와 참조만 남긴다.

신뢰 경계(로컬 데모): 추가 전용은 앱 수준 트리거다. 파일에 접근할 수 있는 사람은 트리거를 지우거나
파일을 바꿀 수 있으므로 위변조 방지(tamper-proof)가 아니다. actor는 입력된 이름일 뿐이며
사용자 인증·권한 관리와 동시 처리는 구현하지 않았다. 실제 배포 전에 따로 갖춰야 한다.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

TRUST_BOUNDARY = (
    "로컬 데모 감사 로그: 앱 수준 추가 전용(트리거)이며 위변조 방지가 아니다. "
    "담당자 이름은 입력값이고 사용자 인증·권한 관리는 구현하지 않았다."
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    input_ref TEXT NOT NULL,
    data_manifest TEXT
);
CREATE TABLE IF NOT EXISTS passes (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    pass_no INTEGER NOT NULL,
    time TEXT NOT NULL,
    status TEXT NOT NULL,
    path TEXT NOT NULL,
    report_hash TEXT NOT NULL,
    manifest TEXT NOT NULL,
    PRIMARY KEY (run_id, pass_no)
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    time TEXT NOT NULL,
    actor TEXT NOT NULL,
    tool TEXT NOT NULL,
    state TEXT,
    input_refs TEXT NOT NULL,
    output_refs TEXT NOT NULL,
    decision TEXT,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS proposals (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    proposal_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('mapping', 'conversion')),
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, proposal_id)
);
CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    proposal_id TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approve', 'reject', 'hold')),
    candidate_id TEXT,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    time TEXT NOT NULL,
    FOREIGN KEY (run_id, proposal_id) REFERENCES proposals(run_id, proposal_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_final_decision
    ON decisions(run_id, proposal_id) WHERE decision IN ('approve', 'reject');
"""
APPEND_ONLY = ("runs", "passes", "events", "proposals", "decisions")


class AuditStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        with self.connection:
            self.connection.executescript(SCHEMA)
            for table in APPEND_ONLY:
                for action in ("UPDATE", "DELETE"):
                    self.connection.execute(
                        f"CREATE TRIGGER IF NOT EXISTS {table}_no_{action.lower()} BEFORE {action} ON {table} "
                        f"BEGIN SELECT RAISE(ABORT, '감사 기록은 추가만 가능하다'); END"
                    )

    @classmethod
    def open_readonly(cls, path: Path | str) -> "AuditStore":
        """SQLite 읽기 전용 모드로 연다. 쓰기 시도는 데이터베이스가 거부한다."""
        resolved = Path(path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"감사 로그가 없다: {resolved}")
        store = cls.__new__(cls)
        store.path = str(resolved)
        store.connection = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True)
        store.connection.row_factory = sqlite3.Row
        return store

    def close(self) -> None:
        self.connection.close()

    def create_run(self, run_id: str, *, time: str, input_hash: str, config_hash: str, input_ref: str, data_manifest: dict | None) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, time, input_hash, config_hash, input_ref, None if data_manifest is None else _json(data_manifest)),
            )

    def run(self, run_id: str) -> dict | None:
        row = self.connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        found = dict(row)
        found["data_manifest"] = None if found["data_manifest"] is None else json.loads(found["data_manifest"])
        return found

    def log(self, run_id: str, *, time: str, actor: str, tool: str, state: str | None,
            input_refs: dict | None = None, output_refs: dict | None = None,
            decision: str | None = None, reason: str | None = None) -> str:
        with self.connection:
            count = self.connection.execute("SELECT COUNT(*) FROM events WHERE run_id = ?", (run_id,)).fetchone()[0]
            event_id = f"{run_id}-E{count + 1:04d}"
            self.connection.execute(
                "INSERT INTO events (event_id, run_id, time, actor, tool, state, input_refs, output_refs, decision, reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (event_id, run_id, time, actor, tool, state, _json(input_refs or {}), _json(output_refs or {}), decision, reason),
            )
        return event_id

    def events(self, run_id: str) -> list[dict]:
        rows = self.connection.execute("SELECT * FROM events WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall()
        out = []
        for row in rows:
            entry = dict(row)
            entry["input_refs"] = json.loads(entry["input_refs"])
            entry["output_refs"] = json.loads(entry["output_refs"])
            out.append(entry)
        return out

    def add_proposal(self, run_id: str, proposal_id: str, kind: str, payload: dict, *, time: str) -> bool:
        """처음 보는 제안만 추가한다. 같은 ID에 다른 내용이 오면 기존 기록을 바꾸지 않고 거부한다."""
        existing = self.proposal(run_id, proposal_id)
        if existing is not None:
            if existing["payload"] != json.loads(_json(payload)) or existing["kind"] != kind:
                raise RuntimeError(f"같은 제안 ID의 내용이 달라졌다: {proposal_id}")
            return False
        with self.connection:
            self.connection.execute(
                "INSERT INTO proposals VALUES (?, ?, ?, ?, ?)", (run_id, proposal_id, kind, _json(payload), time),
            )
        return True

    def proposal(self, run_id: str, proposal_id: str) -> dict | None:
        row = self.connection.execute(
            "SELECT * FROM proposals WHERE run_id = ? AND proposal_id = ?", (run_id, proposal_id),
        ).fetchone()
        if row is None:
            return None
        entry = dict(row)
        entry["payload"] = json.loads(entry["payload"])
        return entry

    def proposals(self, run_id: str) -> list[dict]:
        rows = self.connection.execute(
            "SELECT proposal_id FROM proposals WHERE run_id = ? ORDER BY proposal_id", (run_id,),
        ).fetchall()
        return [self.proposal(run_id, row["proposal_id"]) for row in rows]

    def add_decision(self, run_id: str, proposal_id: str, *, decision: str, candidate_id: str | None,
                     actor: str, reason: str, time: str) -> str:
        with self.connection:
            count = self.connection.execute("SELECT COUNT(*) FROM decisions WHERE run_id = ?", (run_id,)).fetchone()[0]
            decision_id = f"{run_id}-D{count + 1:03d}"
            self.connection.execute(
                "INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (decision_id, run_id, proposal_id, decision, candidate_id, actor, reason, time),
            )
        return decision_id

    def decisions(self, run_id: str) -> list[dict]:
        rows = self.connection.execute(
            "SELECT * FROM decisions WHERE run_id = ? ORDER BY decision_id", (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def final_decision(self, run_id: str, proposal_id: str) -> dict | None:
        row = self.connection.execute(
            "SELECT * FROM decisions WHERE run_id = ? AND proposal_id = ? AND decision IN ('approve', 'reject')",
            (run_id, proposal_id),
        ).fetchone()
        return None if row is None else dict(row)

    def add_pass(self, run_id: str, *, pass_no: int, time: str, status: str, path: list[str], report_hash: str, manifest: dict) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO passes VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, pass_no, time, status, _json(path), report_hash, _json(manifest)),
            )

    def passes(self, run_id: str) -> list[dict]:
        rows = self.connection.execute("SELECT * FROM passes WHERE run_id = ? ORDER BY pass_no", (run_id,)).fetchall()
        out = []
        for row in rows:
            entry = dict(row)
            entry["path"] = json.loads(entry["path"])
            entry["manifest"] = json.loads(entry["manifest"])
            out.append(entry)
        return out


def _json(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
