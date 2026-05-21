"""Beginner-friendly help text for SECOM Streamlit dashboard."""
from __future__ import annotations

from src.config import REPORTS_DIR

GUIDE_PATH = REPORTS_DIR / "보고서_가이드.md"


def load_full_guide() -> str:
    if GUIDE_PATH.exists():
        return GUIDE_PATH.read_text(encoding="utf-8")
    return "가이드 파일 없음: reports/보고서_가이드.md"


PROJECT_INTRO = """
**목표**: 반도체 공정 **센서 약 590개**로 웨이퍼 **Pass(정상)** / **Fail(불량)** 을 예측합니다.

- 데이터: 약 **1,567**행, 불량 **~6.6%** → Accuracy만 보면 속을 수 있음
- **챔피언**: OOF F1이 가장 높았던 설정 (`L3_sampling_samp_F` 등)
- **OOF**: 5-fold로 모델이 **본 적 없는** 행에 대한 예측으로 실험 비교
- **Hold-out 20%**: 설정 선택 후 **딱 한 번** 최종 시험 (탭3)
"""

WORKFLOW = """
```
EDA → L0~L4 실험(탭1) → 통계 검증(탭1) → 챔피언 학습 → Hold-out(탭3) → 고도화 계획(탭3)
```
"""

METRICS_TABLE = """
| 지표 | 좋은 방향 | 한 줄 설명 |
|------|-----------|------------|
| **F1 (Fail)** | ↑ | 불량을 얼마나 잘 잡았는지 — **챔피언 선정 1순위** |
| **BER** | ↓ | Pass/Fail 오류를 균형 있게 평균 — 불균형 데이터에 적합 |
| **AUPRC** | ↑ | 불량 검출·정밀도 균형 (불량이 적을 때 AUROC보다 유용한 경우 많음) |
| **AUROC** | ↑ | 점수 순위 구분력 (참고) |
| **Accuracy** | ↑ | 전체 맞춤 비율 — **Pass만 찍어도 높음** → 보조만 |
| **Threshold** | — | 불량 확률 ≥ 임계값 → Fail. 낮을수록 FN↓, FP↑ |
| **fold_*_std** | ↓ | fold마다 들쭉날쭉하면 불안정·소표본 영향 |
"""

LEVELS_TABLE = """
| Level | 설명 |
|-------|------|
| **L0** | 로지스틱 회귀 베이스라인 |
| **L1** | Random Forest (이 데이터에선 fold F1 약함) |
| **L2** | XGBoost / LightGBM 부스팅 |
| **L3** | 결측·샘플링·이상치·k 등 **한 가지씩** 변경 |
| **L4** | LightGBM 하이퍼파라미터 튜닝 |
"""

METHOD_TABLE = """
| 코드 | 의미 |
|------|------|
| miss_A | 결측 컬럼 유지 + 중앙값 대체 |
| miss_B | NaN>50% 컬럼 삭제 후 impute (**챔피언**) |
| miss_C | NaN>70% 컬럼 삭제 |
| miss_D | miss_B + KNN impute |
| out_A | 이상치 처리 없음 |
| out_B | IQR 윈저라이즈 |
| out_C | \|z\|>3 → 중앙값 |
| samp_A | class_weight balanced |
| samp_B/C | SMOTE / SMOTETomek |
| samp_F | scale_pos_weight (**챔피언**) |
| feat_A + k | SelectKBest 상위 k개 센서 (20/40/60) |
"""

TAB1_INTRO = """
**이 탭에서 할 일**: 19개 실험을 표로 비교하고, L0·인접 Level 통계 검정을 보며, **왜 챔피언이 골라졌는지** 해석합니다.

1. 상단 **챔피언 메트릭** = OOF 기준 최고 설정  
2. **전체 실험 테이블** — `f1_fail`로 정렬해 L0·챔피언 행 비교  
3. **L0 대비 paired** — 각 실험이 베이스라인보다 fold F1에서 나은지  
4. **인접 Level** — L0→L1→L2→L4 단계적 개선 (대부분 p>0.05 → fold 5개 한계)  
5. **해석 / 향후 제안** — 방법론별 효과 요약
"""

TAB1_TABLE_HELP = """
- **experiment_id**: 실험 이름 (`L3_sampling_samp_F` = L3에서 sampling만 samp_F로 변경)  
- **miss_id / samp_id / feat_k**: 바뀐 전처리·샘플링·특성 수  
- **f1_fail, ber, auprc**: OOF 전체 집계 (실험 선택에 사용)  
- **fold_f1_mean ± std**: 5개 fold 각각 F1의 평균·편차 — std 크면 불안정
"""

TAB1_STATS_HELP = """
| 열 | 의미 |
|----|------|
| exp_a, exp_b | 비교하는 두 실험 |
| mean_a, mean_b | fold 평균 점수 |
| delta_a_minus_b | a−b ( **BER은 낮을수록 좋음** ) |
| p_adjusted | Holm 보정 p — **<0.05면 significant** |
| significant | False가 많음 → 통계적 “증명”은 어렵지만 **방향**은 참고 |
| engineering_ok | 유의하진 않아도 실무 채택 검토 가치 |

**주의**: Champion vs L0에서 fold 평균 winner가 L0여도, **OOF 집계 f1_fail**로는 챔피언이 더 좋을 수 있습니다.
"""

TAB2_INTRO = """
**이 탭에서 할 일**: 챔피언 모델이 **어떤 센서를 중요하게 쓰는지**, Pass/Fail에서 값이 다른지, 숨은 상관을 봅니다.

- **Importance**: 모델이 Fail 예측에 많이 쓰는 센서 (LightGBM gain)  
- **Mann-Whitney**: 중요/비중요 센서의 Pass vs Fail 분포 차이 (p<0.05)  
- **MI**: 라벨과의 정보량 (전역, 591개 기준)  
- **상관 히트맵**: 중요 센서끼리 비슷하게 움직이는 군집 → 다중공선성
"""

TAB2_IMPORTANCE_HELP = """
막대가 긴 센서일수록 모델 판단에 기여합니다.  
**EDA §5**와 함께 보면: 단일 센서만으로는 분리가 약하지만, **조합(40개 선택)** 으로는 패턴이 잡힙니다.
"""

TAB2_SCATTER_HELP = """
- **빨간 점**: importance 상위 센서  
- **파란 점**: 하위 센서  
- 대각선에서 **멀리 떨어진** 점 → Pass/Fail 중앙값이 다름 (공정 후보)  
- 대각선 **가까움** → Pass/Fail이 비슷 → 모델이 구분하기 어려운 신호
"""

TAB2_EDA_INSIGHT = """
- **591개** 중 학습에 쓰는 것은 SelectKBest **약 40개**  
- **miss_B**: 결측 50% 이상 센서 제거로 노이즈 감소  
- 상관 \|r\| 높은 군집 → PCA·대표 센서로 추가 축소 가능 (eda §6)
"""

TAB3_INTRO = """
**이 탭에서 할 일**: 최종 모델이 **hold-out(20%)** 에서 틀린 케이스를 직접 보며, 임계값·라벨·다음 개선을 판단합니다.

- **OOF F1 ~0.24** vs **Hold-out F1 ~0.17** → 최종 성능은 보수적으로 기대  
- **FN**: 불량 놓침 (가장 위험) · **FP**: 오경보 (재검 비용)  
- **margin** = \|예측확률 − 임계값\| — 작으면 threshold 조정으로 구제 가능
"""

TAB3_BUCKET_HELP = """
| bucket | 의미 | 다음 액션 |
|--------|------|-----------|
| FN_아쉬운오류 | 임계값 바로 아래서 놓침 | threshold ↓ 또는 recall 우선 |
| FN_확신있게놓침 | 확률도 낮게 Pass 예측 | 특성·2단계 모델·FN oversample |
| FP_아쉬운오류 | 임계값 바로 위서 오판 | threshold ↑ |
| FP_확신있게오판 | 높은 확률로 Fail 예측 | 정상 군집·anomaly 결합 |
"""

TAB3_LABEL_HELP = """
**라벨 의심(높음)**: FN인데 센서 프로파일이 **Pass 중앙값에 더 가까움** → 현장에서 라벨이 Pass가 맞는지 재확인.  
재라벨 후 소량 재학습하면 F1이 변할 수 있습니다 (고도화 계획 §3.2).
"""

TAB3_HOLDOUT_HELP = """
Hold-out은 실험 설계에 **사용하지 않고** 마지막에 1회만 평가합니다.  
불량이 ~20건뿐이라 F1·BER이 **요동**할 수 있어, 단일 숫자보다 **오분류 패턴(FN/FP 비율)** 을 함께 보세요.
"""

FAQ = """
**Q. Accuracy 87%인데 왜 별로인가요?**  
Pass만 찍어도 93%에 가깝습니다. **F1(Fail)·BER·FN 건수**를 보세요.

**Q. 통계적으로 유의하지 않다는 뜻은?**  
개선이 **증명되지 않았다**는 뜻이지 실험이 쓸모없다는 뜻은 아닙니다 (fold 5개).

**Q. 챔피언을 바로 배포해도 되나요?**  
연구·베이스라인으로는 OK. 배포 전 **임계값·라벨 감사·FN 비용** 반영이 필요합니다.
"""
