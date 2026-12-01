# ManuScope AI

**제조 현장 재고 수불 데이터의 정합성 검증과 이상탐지**

2026 서울사이버대학교 포트폴리오 경진대회 · 인공지능학과 박흥서

## 한눈에 보기

생산일지와 ERP에서 품목명과 단위가 다르게 기록되면 월말 재고 차이의 근거를 찾기 어렵습니다. ManuScope AI는 품목과 규격을 대조하고, 재고 차이와 검토할 행을 보여줍니다. 담당자의 승인이나 보류를 기록한 뒤 분석용 사본에서 다시 계산합니다.

**자료 검증 → 품목 후보 추천 → 재고 수불 대조 → 이상 후보 → 담당자 결정 → 재검증 및 감사 기록**

| 확인할 내용 | 요약 |
|---|---|
| 재고 수불 | 합성 품목 I03의 계산 기말은 4,110 EA, ERP 기말은 3,294 EA입니다. 차이는 +816 EA입니다. |
| 담당자 판단 | 품목명 유사도와 규격을 함께 확인합니다. 규격이 충돌하는 후보는 승인할 수 없습니다. |
| 재검증 | 합성 시연에서 매핑과 환산 두 건을 승인해 통과 행이 54행에서 57행으로 늘었습니다. 보류한 제안 한 건은 미해결로 남았습니다. |
| 자연어 질의 | 오프라인 라우터가 읽기 전용 도구를 선택하고 근거와 수치를 정해진 양식에 표시합니다. |
| 본인 기여 | 박흥서 출품자는 분석 기준일과 반품 처리 정책을 승인하고, 검증 설정이 고정된 뒤 최종 시험 1회 실행을 승인했습니다. 코드 구현에는 Cursor를, 교차검토에는 ChatGPT와 Claude를 활용했습니다. |

## 연구 결과

4% 주입 합성 최종 시험의 **행 단위** 평가에서 수량 ×10 오기 163건 중 규칙은 0건, MAD와 Isolation Forest는 각각 163건을 검출했습니다. 같은 평가의 전체 F1은 규칙 0.673, MAD 0.182, Isolation Forest 0.174였습니다.

별도의 **품목·월 단위 오염 ERP** 평가에서 결합 모델 M5의 F1은 0.641, 규칙 M0은 0.635였습니다. 짝지은 차이의 95% 신뢰구간은 −0.001~+0.013으로 개선이 입증되지 않았습니다. 통제 달을 제외한 평가 대상 1,000개당 결합 모델의 경보는 약 118건 많았습니다.

모든 수치는 합성 데이터에 해당합니다. 실제 공장 성능, 업무시간 절감, 외부 LLM 응답 성능은 미측정입니다.

## 로컬 실행

Windows PowerShell에서 저장소를 받은 뒤 실행합니다.

```powershell
cd portfolio
python -m pip install -r requirements.txt -r requirements-dashboard.txt
$env:PYTHONPATH = "src;agent"
python -m streamlit run dashboard/app.py --server.address localhost --server.port 8501
```

브라우저에서 http://localhost:8501 을 열고 왼쪽의 **새 데모 세션**을 선택합니다. **예시 실행**으로 승인과 재검증을 마친 합성 결과도 볼 수 있습니다.

## 자료 찾아보기

| 자료 | 위치 |
|---|---|
| 화면과 데모 동작 | [대시보드](portfolio/dashboard) |
| 품목 추천, 관리자 검토, 질의, 감사 기록 | [에이전트](portfolio/agent/manuscope_agent) |
| 수불 계산, 규칙 검증, 모델 비교 | [분석 엔진](portfolio/src/manuscope) |
| 연구 집계 | [검증 결과](portfolio/experiments/full_validation/manifest.json) · [최종 시험 결과](portfolio/experiments/holdout/manifest.json) |

원본 동결 태그는 `manuscope-v1.0-portfolio-freeze`, 원본 커밋은 `8da94f4961c9ae682bafc14db7b3993dd041fd13`입니다. 이 출품 저장소에는 데모 코드와 봉인된 연구 집계 파일을 별도로 수록했습니다. 전체 테스트 세트와 원본 이력은 원본 동결본에 보관되어 있습니다.
