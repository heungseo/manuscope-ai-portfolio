"""검토 에이전트 CLI. demo는 시험이 아니라 합성 데모 시연이다.

    python -m manuscope_agent demo --out ../out/agent_demo
    python -m manuscope_agent run --data DIR --db PATH --out DIR
    python -m manuscope_agent decide --db PATH --run RUN --proposal ID --decision approve --actor 이름 --reason 근거 [--candidate ITEM]
    python -m manuscope_agent resume --data DIR --db PATH --run RUN --out DIR
    python -m manuscope_agent status --db PATH --run RUN
    python -m manuscope_agent ask --out DIR --question "질문" [--llm offline|anthropic|openai --model 이름 --allow-network]
    python -m manuscope_agent qa-eval --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from manuscope_agent.audit import AuditStore
from manuscope_agent.demo_data import DEMO_SEED, build_demo
from manuscope_agent.orchestrator import DecisionRefused, FixedClock, ReviewAgent, SystemClock, unconfirmed_checks
from manuscope_agent.report import CHECK_TEXT, write_report
from manuscope_agent.tables import load_tables, save_tables

DEMO_REVIEWER = "데모 검토자(스크립트 대행)"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="manuscope_agent")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="합성 데모 자료로 전체 흐름 시연(시험 아님)")
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--seed", type=int, default=DEMO_SEED)
    run = sub.add_parser("run")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--db", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    decide = sub.add_parser("decide")
    decide.add_argument("--db", type=Path, required=True)
    decide.add_argument("--run", required=True)
    decide.add_argument("--proposal", required=True)
    decide.add_argument("--decision", choices=("approve", "reject", "hold"), required=True)
    decide.add_argument("--actor", required=True, help="합성 데모용 담당자 표기. 실명·연락처·비밀 정보는 적지 않는다.")
    decide.add_argument("--reason", required=True, help="결정 근거. 회사명·거래처·원장 내용·개인정보는 적지 않는다.")
    decide.add_argument("--candidate")
    resume = sub.add_parser("resume")
    resume.add_argument("--data", type=Path, required=True)
    resume.add_argument("--db", type=Path, required=True)
    resume.add_argument("--run", required=True)
    resume.add_argument("--out", type=Path, required=True)
    status = sub.add_parser("status")
    status.add_argument("--db", type=Path, required=True)
    status.add_argument("--run", required=True)
    ask = sub.add_parser("ask", help="실행 폴더의 보고서·감사 로그에 읽기 전용 자연어 질의")
    ask.add_argument("--out", type=Path, required=True, help="demo/run 출력 폴더(audit.sqlite, passN.json, inputs/)")
    ask.add_argument("--question", required=True, help="합성 데모 질문. 회사명·계정·거래처·비밀 정보는 적지 않는다.")
    ask.add_argument("--run")
    ask.add_argument("--pass", dest="pass_no", type=int)
    ask.add_argument("--llm", choices=("offline", "anthropic", "openai"), default="offline")
    ask.add_argument("--model", help="실제 LLM 모델 이름(직접 지정, 기본값 없음)")
    ask.add_argument("--allow-network", action="store_true", help="실제 외부 API 호출 허용(명시적 opt-in)")
    ask.add_argument("--json", action="store_true")
    evaluate = sub.add_parser("qa-eval", help="자연어 질의 20문항 고정 평가(합성 데모, 성능 평가 아님)")
    evaluate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "demo":
        return run_demo(args.out, seed=args.seed)
    if args.command == "ask":
        return run_ask(args)
    if args.command == "qa-eval":
        return run_qa_eval(args.out)
    store = AuditStore(args.db)
    try:
        if args.command == "run":
            agent = ReviewAgent(store, clock=SystemClock())
            report = agent.start(load_tables(args.data), input_ref=str(args.data))
            _print_report(report, write_report(report, args.out, f"pass{report['pass_no']}"))
        elif args.command == "decide":
            from manuscope_agent.qa import contains_sensitive

            if contains_sensitive(args.actor) or contains_sensitive(args.reason):
                print("거부: --actor·--reason에 민감 정보로 보이는 내용이 있어 기록하지 않았다(원문 미저장). 합성 데모 정보만 적는다.")
                return 2
            agent = ReviewAgent(store, clock=SystemClock())
            try:
                decision_id = agent.decide(args.run, args.proposal, args.decision, actor=args.actor,
                                           reason=args.reason, candidate_id=args.candidate)
            except DecisionRefused as error:
                print(f"거부: {error}")
                return 2
            print(f"기록: {decision_id}. resume으로 다시 검증한다.")
            unknown = unconfirmed_checks(store.proposal(args.run, args.proposal), args.candidate) if args.decision == "approve" else []
            if unknown:
                print("주의: 원천명으로 확인하지 못한 규격(미확인, 일치 아님): " + ", ".join(CHECK_TEXT.get(n, n) for n in unknown)
                      + ". 결정 근거에 확인 문서가 있어야 한다. 감사 로그에 미확인 항목을 함께 남겼다.")
        elif args.command == "resume":
            agent = ReviewAgent(store, clock=SystemClock())
            report = agent.resume(args.run, load_tables(args.data))
            _print_report(report, write_report(report, args.out, f"pass{report['pass_no']}"))
        elif args.command == "status":
            passes = store.passes(args.run)
            print(json.dumps({
                "run": store.run(args.run),
                "passes": [{k: p[k] for k in ("pass_no", "status", "path", "report_hash")} for p in passes],
                "decisions": store.decisions(args.run),
                "events": len(store.events(args.run)),
            }, ensure_ascii=False, indent=2, default=str))
    finally:
        store.close()
    return 0


def scripted_review(agent: ReviewAgent, run_id: str, report: dict, log=print) -> None:
    """데모 시연용 결정. 실제 사용에서는 담당자가 decide 명령으로 직접 입력한다."""
    proposals = {p["proposal_id"]: p for p in report["proposals"]}
    cup = next(p for p in proposals.values() if p["kind"] == "mapping" and "700" in p["payload"]["raw_item"])
    bowl = next(p for p in proposals.values() if p["kind"] == "mapping" and p["payload"]["raw_item"] == "데모볼 750")
    conversion = next(p for p in proposals.values() if p["kind"] == "conversion")

    def attempt(label, *args, **kwargs):
        try:
            decision_id = agent.decide(run_id, *args, **kwargs)
            log(f"  - {label}: 기록 {decision_id}")
        except DecisionRefused as error:
            log(f"  - {label}: 거부 — {error}")

    conflicting = next((c for c in cup["payload"]["candidates"] if not c["eligible"]), None)
    eligible = next(c for c in cup["payload"]["candidates"] if c["eligible"])
    attempt("에이전트가 스스로 승인 시도", cup["proposal_id"], "approve", actor="manuscope-agent",
            reason="유사도 1위", candidate_id=eligible["item_id"])
    if conflicting is not None:
        attempt(f"규격 충돌 후보 {conflicting['item_id']} 승인 시도", cup["proposal_id"], "approve", actor=DEMO_REVIEWER,
                reason="이름이 비슷함", candidate_id=conflicting["item_id"])
    attempt(f"{eligible['item_id']} 매핑 승인", cup["proposal_id"], "approve", actor=DEMO_REVIEWER,
            reason="합성 생산 일보 대조: 700ml 투명 컵 몸통, 호기 공정 사출 일치", candidate_id=eligible["item_id"])
    attempt("같은 제안 두 번째 승인 시도", cup["proposal_id"], "approve", actor=DEMO_REVIEWER,
            reason="재확인", candidate_id=eligible["item_id"])
    attempt(f"{conversion['proposal_id']} 환산 승인", conversion["proposal_id"], "approve", actor=DEMO_REVIEWER,
            reason=f"합성 포장 사양서 {conversion['payload']['ea_per_box']}입 확인")
    attempt("'데모볼 750' 매핑 보류", bowl["proposal_id"], "hold", actor=DEMO_REVIEWER,
            reason="원천명에 색상이 없어 백색·흑색을 구분할 수 없다. 영업 담당 확인 요청")


def run_demo(out: Path, *, seed: int = DEMO_SEED) -> int:
    db_path = out / "audit.sqlite"
    if db_path.exists():
        print(f"기존 감사 로그가 있다. 지우지 않으므로 다른 --out을 쓴다: {db_path}")
        return 2
    tables, manifest = build_demo(seed)
    data_dir = out / "inputs"
    save_tables(tables, data_dir)
    (out / "demo_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded = load_tables(data_dir)
    print("ManuScope AI 검토 에이전트 데모 (합성 자료, 시험 아님, LLM 미사용)")
    print(f"- 데모 seed {manifest['seed']}, 자료 manifest {manifest['manifest_hash'][:16]}…, 기간 {manifest['period']}")

    store = AuditStore(db_path)
    try:
        agent = ReviewAgent(store, clock=FixedClock())
        first = agent.start(loaded, input_ref=str(data_dir), data_manifest=manifest)
        _print_report(first, write_report(first, out, "pass1"))
        print("담당자 결정:")
        scripted_review(agent, first["run_id"], first)
        second = agent.resume(first["run_id"], loaded)
        _print_report(second, write_report(second, out, "pass2"))

        replay = AuditStore(":memory:")
        again = ReviewAgent(replay, clock=FixedClock())
        replay_first = again.start(load_tables(data_dir), input_ref=str(data_dir), data_manifest=manifest)
        scripted_review(again, replay_first["run_id"], replay_first, log=lambda *_: None)
        replay_second = again.resume(replay_first["run_id"], load_tables(data_dir))
        replay.close()
        same = (replay_first["report_hash"], replay_second["report_hash"]) == (first["report_hash"], second["report_hash"])
        same = same and (replay_first["semantic_hash"], replay_second["semantic_hash"]) == (first["semantic_hash"], second["semantic_hash"])
        print(f"재현 확인(새 감사 DB에서 같은 입력·같은 입력 참조·같은 결정 재실행, 보고서·의미 hash 비교): {'일치' if same else '불일치'}")
        events = store.events(first["run_id"])
        print(f"감사 로그: {db_path} · 이벤트 {len(events)}건 · 결정 {len(store.decisions(first['run_id']))}건 · 실행 차수 {len(store.passes(first['run_id']))}")
    finally:
        store.close()
    return 0 if same else 1


def _print_report(report: dict, paths) -> None:
    summary = report["summary"]
    print(f"[실행 차수 {report['pass_no']}] {report['run_id']} 상태 {report['status']} — {report['status_text']}")
    print("  경로: " + " → ".join(report["path"]))
    print(f"  품목 {summary['items']} · 최종 정상 {summary['final_normal_items']} · 규칙 경보 {summary['rule_findings']} · "
          f"ML 검토 후보 {summary['ml_candidates']} · 승인 대기 {summary['pending_approvals']} · 통과 행 {summary['accepted_rows']} · 보류 행 {summary['held_rows']}")
    for entry in report["pending_approvals"]:
        state = "보류" if entry["state"] == "on_hold" else "승인 대기"
        print(f"  - {entry['proposal_id']} ({entry['kind']}, {state}) 행 {', '.join(entry['row_ids'])}" + (f" 사유: {entry['hold_reason']}" if entry["hold_reason"] else ""))
    print(f"  보고서 hash {report['report_hash'][:16]}… · 의미 hash {report['semantic_hash'][:16]}… → {paths[1]}")


def run_ask(args) -> int:
    from manuscope_agent.llm import HttpLLM
    from manuscope_agent.qa import QALog, QueryAgent
    from manuscope_agent.qa_context import ContextError, load_context

    try:
        context = load_context(args.out, run_id=args.run, pass_no=args.pass_no)
    except (ContextError, FileNotFoundError) as error:
        print(f"질의 범위를 열 수 없다: {error}")
        return 2
    adapter = None if args.llm == "offline" else HttpLLM(args.llm, args.model, allow_network=args.allow_network)
    log = QALog(args.out / "qa_audit.sqlite")
    try:
        record = QueryAgent(context, adapter=adapter, log=log).ask(args.question)
    finally:
        log.close()
    if args.json:
        print(json.dumps(record, ensure_ascii=False, indent=2, default=str))
        return 0
    status = record["llm_status"]
    print(f"[질의 {record.get('query_id')}] 실행 {record['run_id']} pass{record['pass_no']} · 어댑터 {record['adapter']} "
          f"(실제 LLM 호출 {record['real_llm_calls']}회) · {status['reason']}")
    print("도구 경로: " + (" → ".join(f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})" for c in record["calls"]) or "없음"))
    for item in record["rejected_calls"]:
        print(f"  거부된 도구 호출: {item['reason']}")
    for note in record["fallbacks"]:
        print(f"  대체: {note}")
    print(f"답변 출처: {record['answer_source']}({record['answer_policy']}: LLM은 도구 선택만, 답변은 도구 결과 템플릿) · "
          f"수치 검증 {'통과' if record['verification']['passed'] else '실패'}"
          + (f" ({'; '.join(record['verification']['problems'])})" if record["verification"]["problems"] else ""))
    print("-" * 40)
    print(record["answer"])
    return 0


def run_qa_eval(out: Path) -> int:
    from manuscope_agent.qa_eval import run_eval, write_eval

    result = run_eval(out)
    paths = write_eval(result, out / "qa_eval")
    print(result["title"])
    for text in result["notice"]:
        print(f"- {text}")
    for mode, block in result["modes"].items():
        summary = block["summary"]
        print(f"[{mode}] 통과 {summary['passed']}/{summary['questions']} · 도구 {summary['tools_ok']} · 수치 {summary['values_ok']} · "
              f"근거 {summary['refs_ok']} · 한정 표현 {summary['phrases_ok']} · 거부/모름 {summary['behavior_ok']} · 검증 {summary['verified_ok']} · "
              f"실제 LLM 호출 {summary['real_llm_calls']}")
        print(f"  템플릿 답변 {summary['template_answers']} · 거부 {summary['refusals']}")
        if mode == "mock":
            print(f"  심은 잘못된 도구 호출 {summary['planted_plan_errors']}건 중 거부 {summary['planted_plan_errors_rejected']}건 · "
                  f"오프라인과 같은 답변 {summary.get('answers_identical_to_offline', '-')}/{summary['questions']} · "
                  f"자유 초안 표시 {summary['drafts_displayed']}건 · (진단) 심은 초안 오류 {summary['planted_draft_errors']}건 중 "
                  f"검증기 표시 {summary['diagnostic_drafts_flagged']}건")
        failed = [row["id"] for row in block["rows"] if not row["passed"]]
        if failed:
            print("  실패 문항: " + ", ".join(failed))
    history = result["historical_05b"]
    print(f"05B 기록(보존): 초안 오류 차단 {history['planted_draft_errors_blocked']} · 정상 초안 채택 {history['clean_drafts_accepted']} "
          f"→ 현재 정책 {result['answer_policy']}(초안 미표시)")
    print(f"실제 LLM: {result['real_llm']['status']} — {result['real_llm']['reason']}")
    print(f"결과: {paths[0]} · {paths[1]}")
    return 0 if all(block["summary"]["passed"] == block["summary"]["questions"] for block in result["modes"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
