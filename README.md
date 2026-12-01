# ManuScope AI

2026 서울사이버대학교 포트폴리오 경진대회 출품용 저장소입니다. 제조 현장 재고 수불 정합성 검증과 이상탐지를 시연합니다.

## 로컬 실행

Windows PowerShell에서 저장소를 받은 뒤 실행합니다.

```powershell
cd portfolio
python -m pip install -r requirements.txt -r requirements-dashboard.txt
$env:PYTHONPATH = "src;agent"
python -m streamlit run dashboard/app.py --server.address localhost --server.port 8501
```

브라우저에서 http://localhost:8501 을 열고 왼쪽의 **새 데모 세션**을 선택합니다. 합성 데이터만 사용하며 대시보드는 오프라인으로 동작합니다.

## 출품본 범위

원본 동결 태그: `manuscope-v1.0-portfolio-freeze` (커밋 `8da94f4961c9ae682bafc14db7b3993dd041fd13`). 이 저장소에는 데모 실행 코드, 설정, 봉인된 연구 집계 파일을 별도로 수록했습니다. 원래 저장소의 Git 이력과 전체 테스트 세트는 포함하지 않습니다. 연구 화면은 기록된 집계 결과를 조회합니다. 결과 수치는 합성 실험에서 측정했으며 실공장 성능은 미측정입니다.
