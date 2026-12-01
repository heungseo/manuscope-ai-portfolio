"""결정론적 검토 에이전트 상태 기계 (LLM 미사용).

INGEST → VALIDATE → (BLOCK | REVIEW_MAPPING · INVESTIGATE → RECONCILE) → DETECT → REVIEW → REPORT

- 검증·수불은 동결 도구만 호출한다. 구조 오류는 실패 이유와 함께 BLOCK에서 멈춘다.
- 매핑·환산은 사람이 근거를 적어 승인·거절·보류한다. 에이전트는 자동 승인하지 않는다.
- 승인은 원본이 아니라 파생 사본에만 반영하고 다시 검증한다. 원본 표는 바꾸지 않는다.
- 보류 행이 있으면 그 품목은 불완전이고, 전역 사유가 있으면 실행 전체를 정상으로 두지 않는다.
- ML 신호는 검토 후보로만 표시하고 원장·규칙 판정을 바꾸지 않는다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Mapping

import pandas as pd

from manuscope.schema import Period

from manuscope_agent import AGENT_VERSION, ORCHESTRATOR, investigate, ml_review, tools
from manuscope_agent.audit import AuditStore
from manuscope_agent.similarity import ItemRecommender
from manuscope_agent.tables import HISTORY_TABLE, copy_tables, digest, input_hashes, is_missing, plain, records

KST = timezone(timedelta(hours=9))
AGENT_ACTOR = "manuscope-agent"
RESERVED_ACTORS = {AGENT_ACTOR, "agent", "system", "auto", "llm", "bot"}
DECISIONS = ("approve", "reject", "hold")
STRUCTURAL = ("missing_table", "missing_column", "period_locked", "as_of_mismatch")


class State:
    INGEST = "INGEST"
    VALIDATE = "VALIDATE"
    BLOCK = "BLOCK"
    REVIEW_MAPPING = "REVIEW_MAPPING"
    INVESTIGATE = "INVESTIGATE"
    RECONCILE = "RECONCILE"
    DETECT = "DETECT"
    REVIEW = "REVIEW"
    REPORT = "REPORT"


class Status:
    BLOCKED = "BLOCKED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    ERP_MATCH = "ERP_MATCH"


STATUS_TEXT = {
    Status.BLOCKED: "차단: 입력 구조 오류로 계산하지 않았다.",
    Status.AWAITING_APPROVAL: "보류: 담당자 승인을 기다린다. 최종 정상 판정을 하지 않는다.",
    Status.NEEDS_REVIEW: "검토 필요: 규칙 경보 또는 보류 행이 있다. 최종 정상 판정을 하지 않는다.",
    Status.ERP_MATCH: "ERP 수불 일치(규칙 기준). 실사 일치나 원장 무오류를 뜻하지 않는다.",
}


class DecisionRefused(ValueError):
    pass


class FixedClock:
    """재현용 시계. 호출마다 정해진 간격만큼 나아간다."""

    def __init__(self, start: str = "2026-12-01T10:00:00+09:00", step_seconds: int = 60):
        self.current = datetime.fromisoformat(start)
        self.step = timedelta(seconds=step_seconds)

    def now(self) -> str:
        value = self.current.isoformat(timespec="seconds")
        self.current += self.step
        return value


class SystemClock:
    def now(self) -> str:
        return datetime.now(KST).isoformat(timespec="seconds")


@dataclass(frozen=True)
class AgentConfig:
    period: tuple[int, int] = (2026, 9)
    top_k: int = 3
    ngram: tuple[int, int] = (2, 3)
    ml_enabled: bool = True
    ml_threshold: float = ml_review.DEMO_MAD_THRESHOLD

    def as_dict(self) -> dict:
        data = asdict(self)
        data["period"] = list(self.period)
        data["ngram"] = list(self.ngram)
        return data

    @property
    def period_obj(self) -> Period:
        return Period(*self.period)


@dataclass
class PassContext:
    run_id: str
    pass_no: int
    path: list[str] = field(default_factory=list)


class ReviewAgent:
    def __init__(self, store: AuditStore, *, clock=None, config: AgentConfig | None = None):
        self.store = store
        self.clock = clock or SystemClock()
        self.config = config or AgentConfig()
        self.engine = tools.require_frozen_engine()

    # ---- 공개 동작 ----
    def run_id_for(self, inputs: Mapping[str, pd.DataFrame]) -> str:
        return "RUN-" + digest({"inputs": input_hashes(inputs), "config": self.config.as_dict()})[:16]

    def start(self, inputs: Mapping[str, pd.DataFrame], *, input_ref: str = "inline", data_manifest: dict | None = None) -> dict:
        run_id = self.run_id_for(inputs)
        if self.store.run(run_id) is not None:
            raise RuntimeError(f"이미 있는 실행이다. resume으로 이어 간다: {run_id}")
        self.store.create_run(
            run_id, time=self.clock.now(), input_hash=digest(input_hashes(inputs)),
            config_hash=digest(self.config.as_dict()), input_ref=input_ref, data_manifest=data_manifest,
        )
        return self._pass(run_id, inputs, pass_no=1)

    def resume(self, run_id: str, inputs: Mapping[str, pd.DataFrame]) -> dict:
        stored = self.store.run(run_id)
        if stored is None:
            raise RuntimeError(f"실행 기록이 없다: {run_id}")
        if stored["input_hash"] != digest(input_hashes(inputs)):
            self.store.log(run_id, time=self.clock.now(), actor=AGENT_ACTOR, tool="resume", state=None,
                           decision="refused", reason="입력 hash가 실행 기록과 다르다")
            raise RuntimeError("입력 자료가 실행 기록과 달라 재개하지 않는다.")
        if stored["config_hash"] != digest(self.config.as_dict()):
            raise RuntimeError("에이전트 설정이 실행 기록과 달라 재개하지 않는다.")
        pass_no = len(self.store.passes(run_id)) + 1
        self.store.log(run_id, time=self.clock.now(), actor=AGENT_ACTOR, tool="resume", state=None,
                       input_refs={"pass_no": pass_no, "decisions": [d["decision_id"] for d in self.store.decisions(run_id)]})
        return self._pass(run_id, inputs, pass_no=pass_no)

    def decide(self, run_id: str, proposal_id: str, decision: str, *, actor: str, reason: str,
               candidate_id: str | None = None) -> str:
        """담당자 결정. 적합성 검사를 통과해야 기록하고, 다음 resume에서 다시 검증한다."""
        actor = "" if actor is None else str(actor).strip()
        reason = "" if reason is None else str(reason).strip()
        proposal = self.store.proposal(run_id, proposal_id)

        def refuse(message: str):
            self.store.log(run_id, time=self.clock.now(), actor=actor or "(없음)", tool="approval", state=State.REVIEW,
                           input_refs={"proposal_id": proposal_id, "decision": decision, "candidate_id": candidate_id},
                           decision="refused", reason=message)
            raise DecisionRefused(message)

        if self.store.run(run_id) is None:
            raise RuntimeError(f"실행 기록이 없다: {run_id}")
        if not actor or actor.lower() in RESERVED_ACTORS:
            refuse("담당자 이름이 필요하다. 에이전트·시스템은 승인하지 않는다.")
        if not reason:
            refuse("결정 근거를 적어야 한다.")
        if decision not in DECISIONS:
            refuse(f"결정은 {', '.join(DECISIONS)} 중 하나다.")
        if proposal is None:
            refuse("없는 제안이다.")
        final = self.store.final_decision(run_id, proposal_id)
        if final is not None:
            refuse(f"이미 최종 결정({final['decision']}, {final['decision_id']})이 있다. 다시 결정하지 않는다.")
        payload = proposal["payload"]
        if proposal["kind"] == "mapping":
            if decision == "approve":
                chosen = next((c for c in payload["candidates"] if c["item_id"] == candidate_id), None)
                if chosen is None:
                    refuse("승인할 품목은 추천 후보 중 하나여야 한다.")
                if not chosen["eligible"]:
                    refuse("규격·마스터 검사 충돌 후보는 승인하지 않는다: " + ", ".join(chosen["conflicts"]))
            elif candidate_id is not None:
                refuse("거절·보류에는 후보를 지정하지 않는다.")
        else:
            if candidate_id not in (None, payload["candidate_id"]):
                refuse("환산 승인 후보 ID가 제안과 다르다.")
            candidate_id = payload["candidate_id"] if decision != "hold" else None
        unconfirmed = unconfirmed_checks(proposal, candidate_id) if decision == "approve" else []
        time = self.clock.now()
        decision_id = self.store.add_decision(run_id, proposal_id, decision=decision, candidate_id=candidate_id,
                                              actor=actor, reason=reason, time=time)
        self.store.log(run_id, time=time, actor=actor, tool="approval", state=State.REVIEW,
                       input_refs={"proposal_id": proposal_id, "candidate_id": candidate_id, "unconfirmed_checks": unconfirmed},
                       output_refs={"decision_id": decision_id}, decision=decision, reason=reason)
        return decision_id

    # ---- 한 번의 실행 ----
    def _pass(self, run_id: str, inputs: Mapping[str, pd.DataFrame], *, pass_no: int) -> dict:
        ctx = PassContext(run_id, pass_no)
        original = input_hashes(inputs)
        self._enter(ctx, State.INGEST, tool="ingest", output_refs={"tables": original, "rows": {k: int(len(v)) for k, v in inputs.items()}})

        effective, applied = self._apply_decisions(run_id, inputs)
        period = self.config.period_obj
        as_of = applied["as_of"]
        validation = tools.run_validate(effective, period=period, as_of=as_of)
        issue_counts = validation.issues["issue_code"].value_counts().sort_index().to_dict() if not validation.issues.empty else {}
        self._enter(ctx, State.VALIDATE, tool="manuscope.schema.validate",
                    input_refs={"effective_tables": input_hashes(effective), "decisions": applied["decision_ids"],
                                "period": f"{period.year}-{period.month:02d}", "as_of": None if as_of is None else as_of.isoformat()},
                    output_refs={"accepted": int(len(validation.accepted_movements)), "held": int(len(validation.held_movements)),
                                 "issue_counts": {k: int(v) for k, v in issue_counts.items()},
                                 "global_reasons": list(validation.global_reasons), "issues_hash": digest(records(validation.issues))})

        structural = [reason for reason in validation.global_reasons if reason in STRUCTURAL]
        if structural:
            self._enter(ctx, State.BLOCK, tool="block", output_refs={"reasons": structural})
            findings = [{
                "finding_id": "F-STRUCTURE",
                "kind": "structural_block",
                "source": "rule",
                "item_id": None,
                "rule": {"codes": structural, "messages": _issue_messages(validation, structural)},
                "evidence_rows": [],
                "numbers": {},
                "comparability": "not_comparable",
                "comparability_reason": "입력 구조 오류로 수불을 계산하지 않았다.",
                "cause_status": "unconfirmed",
                "cause_candidates": [{"cause": message, "evidence": []} for message in _issue_messages(validation, structural)],
                "questions": ["필수 표·열·기간을 갖춘 자료로 다시 제출할 수 있는가?"],
                "proposals": [],
            }]
            return self._finish(ctx, inputs, effective, applied, validation, None, None, findings, Status.BLOCKED, {})

        proposals = self._propose(ctx, run_id, effective, validation)
        if proposals["mapping"]:
            self._enter(ctx, State.REVIEW_MAPPING, tool="similarity.ItemRecommender",
                        input_refs={"ngram": list(self.config.ngram), "top_k": self.config.top_k},
                        output_refs={"proposals": sorted(proposals["mapping"])})
        other_held = _other_held_codes(validation)
        if other_held or proposals["conversion"]:
            self._enter(ctx, State.INVESTIGATE, tool="investigate.rows",
                        output_refs={"held_codes": other_held, "conversion_proposals": sorted(proposals["conversion"])})

        recon = tools.run_reconcile(validation)
        self._enter(ctx, State.RECONCILE, tool="manuscope.reconcile.reconcile",
                    output_refs={"items": int(len(recon)), "run_normal": bool(recon["run_normal"].all()) if not recon.empty else False,
                                 "final_normal_items": int(recon["final_normal"].sum()) if not recon.empty else 0,
                                 "reconcile_hash": digest(records(recon))})

        ml = None
        if self.config.ml_enabled:
            ml = ml_review.review(inputs.get(HISTORY_TABLE), validation.accepted_movements, threshold=self.config.ml_threshold)
        all_props = {p["proposal_id"]: p for p in self.store.proposals(run_id)}
        findings = investigate.build_findings(
            validation=validation, recon=recon, movements=effective["movements"], items=effective["items"],
            ml=ml, proposals=all_props,
        )
        rule_findings = [f for f in findings if f["source"] == "rule"]
        self._enter(ctx, State.DETECT, tool="manuscope.detect (demo ML, 읽기 전용) + 규칙 경보",
                    output_refs={"rule_findings": len(rule_findings),
                                 "ml_candidates": 0 if ml is None else len(ml["candidates"]),
                                 "ml_enabled": bool(ml and ml["enabled"]),
                                 "findings_hash": digest(findings)})

        pending = self._pending(run_id, proposals)
        run_normal = bool(not recon.empty and recon["run_normal"].all())
        if pending:
            status = Status.AWAITING_APPROVAL
        elif rule_findings or not run_normal:
            status = Status.NEEDS_REVIEW
        else:
            status = Status.ERP_MATCH
        self._enter(ctx, State.REVIEW, tool="review", output_refs={"status": status, "pending": [p["proposal_id"] for p in pending]})
        return self._finish(ctx, inputs, effective, applied, validation, recon, ml, findings, status, {"pending": pending})

    def _enter(self, ctx: PassContext, state: str, *, tool: str, input_refs=None, output_refs=None) -> None:
        ctx.path.append(state)
        self.store.log(ctx.run_id, time=self.clock.now(), actor=AGENT_ACTOR, tool=tool, state=state,
                       input_refs={"pass_no": ctx.pass_no, **(input_refs or {})}, output_refs=output_refs or {})

    def _apply_decisions(self, run_id: str, inputs: Mapping[str, pd.DataFrame]):
        """최종 결정만 파생 사본에 반영한다. 보류는 아무것도 바꾸지 않는다."""
        effective = copy_tables(inputs)
        decision_ids, changed_rows, as_of = [], [], None
        approvals_added = []
        for decision in self.store.decisions(run_id):
            if decision["decision"] == "hold":
                continue
            proposal = self.store.proposal(run_id, decision["proposal_id"])
            payload = proposal["payload"]
            decision_ids.append(decision["decision_id"])
            if proposal["kind"] == "mapping" and decision["decision"] == "approve":
                movements = effective["movements"]
                mask = movements["row_id"].astype(str).isin(payload["row_ids"])
                movements = movements.astype({"item_id": "object", "approval_state": "object"})
                movements.loc[mask, "item_id"] = decision["candidate_id"]
                movements.loc[mask, "approval_state"] = "approved"
                effective["movements"] = movements
                changed_rows.extend(payload["row_ids"])
            elif proposal["kind"] == "conversion":
                stamp = date.fromisoformat(decision["time"][:10])
                approvals_added.append({
                    "proposal_id": f"AGT-{decision['decision_id']}",
                    "reviewer": decision["actor"],
                    "decision": decision["decision"],
                    "reason": decision["reason"],
                    "timestamp": stamp,
                    "candidate_id": payload["candidate_id"],
                })
                as_of = stamp if as_of is None or stamp > as_of else as_of
        if approvals_added:
            base = effective["approvals"]
            added = pd.DataFrame(approvals_added, columns=list(base.columns))
            effective["approvals"] = pd.concat([base.astype("object"), added.astype("object")], ignore_index=True)
        closing = self.config.period_obj.closing
        if as_of is not None and as_of < closing:
            as_of = closing
        return effective, {"decision_ids": decision_ids, "mapped_rows": sorted(changed_rows),
                           "approvals_added": len(approvals_added), "as_of": as_of}

    def _propose(self, ctx: PassContext, run_id: str, effective, validation) -> dict:
        found = {"mapping": {}, "conversion": {}}
        issues = validation.issues
        if issues.empty:
            return found
        held = {str(raw.get("row_id")): raw for raw in validation.held_movements.to_dict(orient="records")}
        mapping_rows = issues[(issues["issue_code"] == "unapproved_mapping") & issues["row_id"].notna()]["row_id"].astype(str).tolist()
        if mapping_rows:
            recommender = ItemRecommender(effective["items"], top_k=self.config.top_k, ngram=self.config.ngram)
            machines = _machine_processes(effective["site_machines"])
            groups: dict[str, list[dict]] = {}
            for row_id in mapping_rows:
                raw = held.get(row_id)
                if raw is not None:
                    groups.setdefault(_norm(raw.get("raw_item")), []).append(raw)
            for name, rows in sorted(groups.items()):
                contexts = {machines.get(str(raw.get("machine_id"))) for raw in rows if raw.get("movement_type") == "production"}
                contexts.discard(None)
                recorded = sorted({str(raw.get("item_id")) for raw in rows if not is_missing(raw.get("item_id"))})
                payload = {
                    "raw_item": name,
                    "row_ids": sorted(str(raw.get("row_id")) for raw in rows),
                    "recorded_item_ids": recorded,
                    "context_processes": sorted(contexts),
                    "candidates": recommender.recommend(name, context_processes=contexts),
                    "method": f"TF-IDF char_wb n-gram {tuple(self.config.ngram)} cosine top-{self.config.top_k}",
                    "note": "유사도는 확률이 아니다. 자동 승인하지 않는다.",
                }
                proposal_id = "MAP-" + digest(name)[:10]
                self.store.add_proposal(run_id, proposal_id, "mapping", payload, time=self.clock.now())
                found["mapping"][proposal_id] = payload
        conversion = issues[(issues["issue_code"] == "unconfirmed_conversion") & issues["row_id"].notna()]
        per_box = {str(raw["item_id"]): raw.get("ea_per_box") for raw in effective["items"].to_dict(orient="records") if not is_missing(raw.get("item_id"))}
        grouped: dict[str, list[str]] = {}
        for row_id in conversion["row_id"].astype(str):
            raw = held.get(row_id)
            if raw is None:
                continue
            item = str(raw.get("item_id"))
            box = per_box.get(item)
            if is_missing(box):
                continue
            grouped.setdefault(f"CONV-{item}-{int(box)}", []).append(row_id)
        for candidate, row_ids in sorted(grouped.items()):
            item = candidate[len("CONV-"):].rsplit("-", 1)[0]
            payload = {
                "candidate_id": candidate,
                "item_id": item,
                "ea_per_box": int(per_box[item]),
                "row_ids": sorted(row_ids),
                "note": "승인하면 파생 승인 대장에 결정일 기준으로 기록하고 다시 검증한다. 원본 승인 대장은 바꾸지 않는다.",
            }
            self.store.add_proposal(run_id, candidate, "conversion", payload, time=self.clock.now())
            found["conversion"][candidate] = payload
        return found

    def _pending(self, run_id: str, current: dict) -> list[dict]:
        pending = []
        holds = {}
        for decision in self.store.decisions(run_id):
            if decision["decision"] == "hold":
                holds[decision["proposal_id"]] = decision
        for kind in ("mapping", "conversion"):
            for proposal_id, payload in sorted(current[kind].items()):
                if self.store.final_decision(run_id, proposal_id) is not None:
                    continue
                hold = holds.get(proposal_id)
                pending.append({
                    "proposal_id": proposal_id,
                    "kind": kind,
                    "state": "on_hold" if hold else "awaiting_decision",
                    "hold_reason": None if hold is None else hold["reason"],
                    "row_ids": payload["row_ids"],
                })
        return pending

    def _finish(self, ctx, inputs, effective, applied, validation, recon, ml, findings, status, extra) -> dict:
        report = build_report(
            run_id=ctx.run_id, pass_no=ctx.pass_no, path=ctx.path + [State.REPORT], status=status,
            config=self.config, engine=self.engine, inputs=inputs, effective=effective, applied=applied,
            validation=validation, recon=recon, ml=ml, findings=findings,
            pending=extra.get("pending", []), decisions=self.store.decisions(ctx.run_id),
            proposals=self.store.proposals(ctx.run_id), run=self.store.run(ctx.run_id),
            refused=[e for e in self.store.events(ctx.run_id) if e["decision"] == "refused"],
            generated_at=self.clock.now(),
        )
        self.store.log(ctx.run_id, time=report["volatile"]["generated_at"], actor=AGENT_ACTOR, tool="report", state=State.REPORT,
                       input_refs={"pass_no": ctx.pass_no}, output_refs={"report_hash": report["report_hash"], "status": status})
        self.store.add_pass(ctx.run_id, pass_no=ctx.pass_no, time=report["volatile"]["generated_at"], status=status,
                            path=report["path"], report_hash=report["report_hash"], manifest=report["manifest"])
        report["audit"] = {"events": len(self.store.events(ctx.run_id)), "passes": ctx.pass_no}
        return report


def build_report(*, run_id, pass_no, path, status, config, engine, inputs, effective, applied, validation,
                 recon, ml, findings, pending, decisions, proposals, run, refused, generated_at) -> dict:
    items = [] if recon is None else [{key: plain(value) for key, value in row.items()} for row in recon.to_dict(orient="records")]
    manifest = {
        "run_id": run_id,
        "pass_no": pass_no,
        "agent_version": AGENT_VERSION,
        "orchestrator": ORCHESTRATOR,
        "llm_used": False,
        "config": config.as_dict(),
        "config_hash": digest(config.as_dict()),
        "input_ref": run["input_ref"],
        "input_hashes": input_hashes(inputs),
        "input_hash": run["input_hash"],
        "data_manifest_hash": None if run["data_manifest"] is None else run["data_manifest"].get("manifest_hash"),
        "effective_hashes": input_hashes(effective),
        "applied_decisions": applied["decision_ids"],
        "engine": engine,
        "ml_policy": None if ml is None else ml["policy"],
        "outputs": {
            "issues_hash": digest(records(validation.issues)),
            "reconcile_hash": digest(items),
            "ml_hash": None if ml is None else digest(ml["candidates"]),
            "findings_hash": digest(findings),
        },
    }
    report = {
        "title": "ManuScope AI 검토 보고서",
        "notice": [
            "결정론적 상태 기계 오케스트레이터(LLM 미사용). API 키 없이 같은 입력이면 같은 보고서를 만든다.",
            "검증·수불은 동결된 STEP 3 도구(schema.validate, reconcile.reconcile) 호출 결과다.",
            "ML 신호는 데모 이력으로만 적합한 추가 검토 후보이며 원장과 규칙 판정을 바꾸지 않는다.",
            "ERP 기말은 실사가 아니다. 최종 정상은 ERP 수불 일치일 뿐이다.",
        ],
        "data_scope": None if run["data_manifest"] is None else {
            "kind": run["data_manifest"].get("kind"),
            "statement": run["data_manifest"].get("statement"),
            "seed": run["data_manifest"].get("seed"),
            "performance_evaluation": run["data_manifest"].get("performance_evaluation"),
        },
        "run_id": run_id,
        "pass_no": pass_no,
        "path": path,
        "status": status,
        "status_text": STATUS_TEXT[status],
        "final_normal_allowed": status == Status.ERP_MATCH,
        "period": f"{config.period[0]}-{config.period[1]:02d}",
        "as_of": None if validation.as_of is None else validation.as_of.isoformat(),
        "global_reasons": list(validation.global_reasons),
        "pending_approvals": pending,
        "proposals": [{"proposal_id": p["proposal_id"], "kind": p["kind"], "payload": p["payload"]} for p in proposals],
        "decisions": [{key: d[key] for key in ("decision_id", "proposal_id", "decision", "candidate_id", "actor", "reason")} for d in decisions],
        "refused_attempts": [{"proposal_id": e["input_refs"].get("proposal_id"), "actor": e["actor"], "reason": e["reason"]} for e in refused],
        "reconcile": items,
        "findings": findings,
        "summary": {
            "items": len(items),
            "final_normal_items": sum(1 for row in items if row.get("final_normal")),
            "rule_findings": sum(1 for f in findings if f["source"] == "rule"),
            "ml_candidates": sum(1 for f in findings if f["kind"] == "ml_candidate"),
            "pending_approvals": len(pending),
            "accepted_rows": int(len(validation.accepted_movements)),
            "held_rows": int(len(validation.held_movements)),
        },
        "ml": None if ml is None else {key: ml[key] for key in ("enabled", "scored", "unscored", "ledger_changed")} | {"disabled_reason": ml.get("disabled_reason")},
        "manifest": manifest,
    }
    report["report_hash"] = digest(report)
    report["semantic_hash"] = semantic_hash(report)
    report["volatile"] = {
        "generated_at": generated_at,
        "decision_times": {d["decision_id"]: d["time"] for d in decisions},
    }
    return report


# report_hash는 입력 참조(input_ref, 자료 폴더 경로)를 포함한다. 같은 입력·설정·입력 참조에서만 같다.
# semantic_hash는 경로를 뺀 내용 hash다. 자료를 다른 폴더에 두어도 같은 입력·설정·결정이면 같다.
HASH_EXCLUDED = ("report_hash", "semantic_hash", "volatile", "audit")


def recompute_report_hash(report: dict) -> str:
    return digest({key: value for key, value in report.items() if key not in HASH_EXCLUDED})


def semantic_hash(report: dict) -> str:
    view = {key: value for key, value in report.items() if key not in HASH_EXCLUDED}
    view["manifest"] = {key: value for key, value in view["manifest"].items() if key != "input_ref"}
    return digest(view)


def unconfirmed_checks(proposal: dict | None, candidate_id: str | None) -> list[str]:
    """원천명에 없어 확인하지 못한 검사(unknown). 일치가 아니며 승인 근거 문서로 따로 확인해야 한다."""
    if proposal is None or proposal["kind"] != "mapping":
        return []
    chosen = next((c for c in proposal["payload"]["candidates"] if c["item_id"] == candidate_id), None)
    if chosen is None:
        return []
    return sorted(name for name, check in chosen["checks"].items() if check["result"] == "unknown")


def _issue_messages(validation, codes) -> list[str]:
    issues = validation.issues
    if issues.empty:
        return []
    chosen = issues[issues["issue_code"].isin(codes)]
    return [f"{row['issue_code']}: {row['table']} — {row['message']}" for row in chosen.to_dict(orient="records")]


def _other_held_codes(validation) -> list[str]:
    issues = validation.issues
    if issues.empty:
        return []
    codes = issues[(issues["table"] == "movements") & (issues["issue_code"] != "unapproved_mapping")]["issue_code"]
    return sorted(set(codes.tolist()))


def _machine_processes(sites: pd.DataFrame) -> dict[str, str]:
    out = {}
    for raw in sites.to_dict(orient="records"):
        if not is_missing(raw.get("machine_id")) and not is_missing(raw.get("process")):
            out[str(raw["machine_id"])] = str(raw["process"])
    return out


def _norm(value) -> str:
    return "" if is_missing(value) else " ".join(str(value).split())
