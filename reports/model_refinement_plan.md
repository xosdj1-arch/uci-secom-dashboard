# SECOM 모델 고도화 계획 (대시보드 인사이트 반영)

> **섹션별 설명**: [`보고서_가이드.md`](보고서_가이드.md) §8 — Phase·성공 기준·액션 항목 읽는 법.

> 기준 챔피언: `L3_sampling_samp_F` (LightGBM, miss_B, feat_k=40, scale_pos_weight)  
> 갱신: Streamlit 3탭 분석 + hold-out 오분류 검토 후

---

## 1. 현황 요약

| 구분 | OOF | Hold-out |
|------|-----|----------|
| F1 (Fail) | ~0.24 | ~0.17 |
| BER | ~0.41 | ~0.44 |
| AUPRC | ~0.17 | ~0.13 |

- OOF 대비 hold-out 하락 → **임계값·분포 차이** 또는 소표본(불량 ~21건) 변동.
- 통계 검정: 인접 Level 대부분 **유의하지 않음** (fold n=5) — 개선은 방향성 수준.

---

## 2. 실험에서 확인된 사실

1. **트리 부스팅 > LogReg/RF** (L2 이후)
2. **miss_B** (고결측 컬럼 제거) 채택 타당
3. **SMOTE**는 fold F1↑ but OOF/BER trade-off 불리 — FP·임계값 이슈
4. **scale_pos_weight (samp_F)** OOF F1 최고
5. **이상치 처리(out_B/C)** 단독 이득 없음
6. **L4 튜닝** OOF F1이 samp_F 단독 대비 크게 개선되지 않음

---

## 3. 오분류·라벨 감사에서 도출한 액션

### 3.1 임계값·운영 정책 (단기, 1주)
- [ ] OOF에서 **Recall ≥ 0.45** 제약 후 threshold 선택
- [ ] FP/FN 비용 가중 BER 정의 후 threshold 스윕 Streamlit 연동
- [ ] Hold-out이 아닌 **nested CV**로 threshold만 선택 (누수 방지)

### 3.2 라벨 품질 (단기)
- [ ] `label_noise_suspicion=높음` FN 케이스 **현장/도메인 재검토** (목표 5~10건)
- [ ] 재라벨 후 소규모 재학습 → F1 변화 측정

### 3.3 특성·모델 (중기, 2~3주)
- [ ] Permutation 상위 40개 고정 + **파생특성** (구간 통계, Pass-Fail 차이 큰 센서 ratio)
- [ ] **앙상블**: LGBM(samp_F) + LogReg(L0) soft vote
- [ ] **캘리브레이션**: isotonic on OOF proba
- [ ] FN hard example: misclassified_enriched FN만 oversample (SMOTE 전체 대신)

### 3.4 검증 강화 (중기)
- [ ] **Repeated 5-fold** (5×5)로 통계 검정력 확보
- [ ] 시간 블록 split (타임스탬프 drift 검증)
- [ ] `miss_E` 1회 ablation (시간 허용 시)

### 3.5 배포·모니터링 (후기)
- [ ] Streamlit **Predict** 탭: CSV 업로드 추론
- [ ] FN 알림 리스트 자동 export (공정 엔지니어 워크플로)

---

## 4. 우선순위 로드맵

```mermaid
flowchart LR
  P1[Phase1 Threshold and label audit]
  P2[Phase2 Feature and ensemble]
  P3[Phase3 Repeated CV and deploy]
  P1 --> P2 --> P3
```

| Phase | 목표 KPI | 예상 F1(Fail) hold-out |
|-------|----------|------------------------|
| 1 | threshold + 라벨 10건 검토 | 0.17 → 0.20 |
| 2 | 앙상블 + 캘리브레이션 | 0.20 → 0.25 |
| 3 | 반복 CV + 특성 공학 | 0.25+ (목표, 보장 없음) |

---

## 5. 성공 기준 (고도화 완료)

- [ ] Hold-out F1(Fail) ≥ 0.22 **또는** BER ≤ 0.38
- [ ] FN 건수 hold-out 기준 20% 이상 감소
- [ ] 라벨 감사 케이스 문서화 ≥ 5건
- [ ] Repeated CV에서 챔피언 vs L0 **adjusted p < 0.05** (F1)

---

## 6. 참고 산출물

- `artifacts/misclassified_enriched.csv`
- `artifacts/feature_importance.csv`
- `reports/statistical_validation.md`
- `app/streamlit_app.py` (3탭)
