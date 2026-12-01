"""ManuScope AI 검토 에이전트 (STEP 5A).

결정론적 상태 기계로 동작하고 LLM을 쓰지 않는다. 검증·수불은 동결된 STEP 3 도구를 호출만 한다.
연구 시험 결과와 분리된 합성 데모 자료로 시연하며, 데모 결과는 성능 평가가 아니다.
"""

AGENT_VERSION = "05A.1"
ORCHESTRATOR = "deterministic-state-machine (LLM 미사용)"
