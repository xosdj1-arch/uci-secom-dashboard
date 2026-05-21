# UCI SECOM — ML Experiments & Analytics Dashboard

반도체 공정 센서(UCI SECOM) 기반 Pass/Fail 분류 실험 결과를 **Streamlit**으로 탐색하는 프로젝트입니다.

## Streamlit Cloud 배포

1. [share.streamlit.io](https://share.streamlit.io) → **New app**
2. GitHub repo 연결 후 설정:
   - **Main file path**: `streamlit_app.py`
   - **Requirements file**: `requirements.txt`
3. **Python 3.11** 선택 (`.python-version` 참고 — 3.14는 ML 패키지 미지원)
4. Deploy (Secrets 불필요 — 데이터·산출물이 repo에 포함됨)

> matplotlib 미사용(네이티브 `st.bar_chart` / `st.scatter_chart`) — Cloud 설치 경량화

로컬 실행:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## HTML 발표 슬라이드 (16:9)

`presentations/index.html` — Chart.js + CSS 애니메이션, 단일 파일. 브라우저에서 열고 `←` `→` 또는 스와이프로 이동.

## Repo 구조

| 경로 | 설명 |
|------|------|
| `streamlit_app.py` | **Streamlit Cloud 진입점** |
| `app/dashboard.py` | 대시보드 UI |
| `src/` | 데이터·실험·분석 로직 |
| `artifacts/` | 대시보드용 CSV 캐시 |
| `results/` | 실험 OOF·fold 메트릭 |
| `reports/` | EDA·통계·고도화 문서 |
| `data/raw/uci-secom.csv` | 원본 데이터 |

## 로컬에서 실험 재실행

```bash
pip install -r requirements-dev.txt
# Kaggle: .env 에 KAGGLE_USERNAME, KAGGLE_API_TOKEN
python -m src.experiments.run_experiments
python -m src.train_final
python scripts/build_dashboard_artifacts.py
```

상세: [README_SECOM.md](README_SECOM.md) · 초보자 가이드: [reports/보고서_가이드.md](reports/보고서_가이드.md)
