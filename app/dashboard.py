"""SECOM analytics dashboard UI (Streamlit)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, REPORTS_DIR  # noqa: E402
from src.dashboard.analytics import (  # noqa: E402
    adjacent_level_summary,
    build_stat_comparison_table,
    enrich_misclassifications,
    future_experiment_ideas,
    interpret_experiments,
    load_champion_config,
    load_experiments,
    load_feature_analysis_bundle,
    misclassification_insights,
)
from src.dashboard.help_content import (  # noqa: E402
    FAQ,
    LEVELS_TABLE,
    METRICS_TABLE,
    METHOD_TABLE,
    PROJECT_INTRO,
    TAB1_INTRO,
    TAB1_STATS_HELP,
    TAB1_TABLE_HELP,
    TAB2_EDA_INSIGHT,
    TAB2_IMPORTANCE_HELP,
    TAB2_INTRO,
    TAB2_SCATTER_HELP,
    TAB3_BUCKET_HELP,
    TAB3_HOLDOUT_HELP,
    TAB3_INTRO,
    TAB3_LABEL_HELP,
    WORKFLOW,
    load_full_guide,
)


def _artifact_status() -> dict[str, bool]:
    checks = {
        "experiments.csv": (ARTIFACTS_DIR.parent / "results" / "experiments.csv").exists(),
        "dashboard caches": (ARTIFACTS_DIR / "dashboard_experiments_enriched.csv").exists(),
        "feature importance": (ARTIFACTS_DIR / "feature_importance.csv").exists(),
        "misclassified": (ARTIFACTS_DIR / "misclassified_samples.csv").exists(),
        "champion config": (ARTIFACTS_DIR / "champion_config.json").exists(),
    }
    return checks


def run() -> None:
    st.set_page_config(
        page_title="SECOM Analytics Dashboard",
        layout="wide",
        page_icon="🔬",
    )

    with st.sidebar:
        st.header("📘 프로젝트 안내")
        show_help = st.toggle("초보자 설명 표시", value=True)
        st.markdown(PROJECT_INTRO)
        if show_help:
            with st.expander("전체 흐름"):
                st.markdown(WORKFLOW)
            with st.expander("지표 읽는 법"):
                st.markdown(METRICS_TABLE)
            with st.expander("실험 Level (L0~L4)"):
                st.markdown(LEVELS_TABLE)
            with st.expander("전처리·샘플링 코드표"):
                st.markdown(METHOD_TABLE)
            with st.expander("자주 묻는 질문"):
                st.markdown(FAQ)
            with st.expander("전체 가이드 (보고서_가이드.md)", expanded=False):
                st.markdown(load_full_guide())
        with st.expander("데이터·산출물 상태"):
            for name, ok in _artifact_status().items():
                st.write(f"{'✅' if ok else '❌'} {name}")
        st.divider()
        st.markdown("### 로컬 실행")
        st.code("streamlit run streamlit_app.py", language="bash")
        st.caption("캐시 갱신: `python scripts/build_dashboard_artifacts.py`")

    def _help(text: str, title: str = "📖 설명"):
        if show_help:
            with st.expander(title, expanded=False):
                st.markdown(text)

    st.title("UCI SECOM 반도체 불량 예측 — 분석 대시보드")
    st.caption("5-fold OOF 검증 · hold-out 최종 1회 평가 · Primary: BER / F1(Fail) / AUPRC")

    @st.cache_data(ttl=3600)
    def _load_experiments():
        p = ARTIFACTS_DIR / "dashboard_experiments_enriched.csv"
        if p.exists():
            return pd.read_csv(p)
        return load_experiments()

    @st.cache_data(ttl=3600)
    def _load_feature_analysis():
        return load_feature_analysis_bundle()

    @st.cache_data(ttl=3600)
    def _load_mis_enriched(margin_near: float, margin_far: float):
        return enrich_misclassifications(margin_near, margin_far)

    tab1, tab2, tab3 = st.tabs(
        ["1️⃣ 실험 결과", "2️⃣ 입력 변수 분석", "3️⃣ 오분류 심화 분석"]
    )

    with tab1:
        st.header("실험 결과 & 통계 검증")
        _help(TAB1_INTRO, "📖 이 탭 읽는 법")

        exp = _load_experiments()
        if exp.empty:
            st.warning("실험 결과 없음. `results/experiments.csv` 또는 빌드 스크립트를 확인하세요.")
            st.stop()

        best = exp.iloc[0]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("챔피언", best["experiment_id"], help="OOF F1(Fail)이 가장 높았던 실험 설정")
        col2.metric("OOF F1 (Fail)", f"{best['f1_fail']:.3f}", help="불량 검출 F1. 챔피언 선정 1순위")
        col3.metric("OOF BER", f"{best['ber']:.3f}", help="균형 오류율. 낮을수록 좋음")
        col4.metric("OOF AUPRC", f"{best['auprc']:.3f}", help="Precision-Recall 곡선 면적")

        st.subheader("전체 실험 테이블")
        _help(TAB1_TABLE_HELP, "📖 표 컬럼 설명")
        show_cols = [
            c
            for c in [
                "experiment_id", "level", "model", "miss_id", "out_id", "samp_id", "feat_k",
                "f1_fail", "ber", "auprc", "auroc",
                "fold_f1_mean", "fold_f1_std", "fold_ber_mean",
            ]
            if c in exp.columns
        ]
        sort_metric = st.selectbox(
            "정렬 기준", ["f1_fail", "ber", "auprc", "auroc"], key="sort1",
            help="ber 선택 시 낮은 순(좋은 설정이 위로)",
        )
        st.dataframe(
            exp[show_cols].sort_values(sort_metric, ascending=sort_metric == "ber"),
            width="stretch",
            height=400,
        )

        if show_help:
            with st.expander("방법론 코드표 (miss / out / samp)", expanded=False):
                st.markdown(METHOD_TABLE)

        st.subheader("L0 대비 paired 비교 (fold F1)")
        _help("각 실험이 **베이스라인 L0**보다 fold F1에서 나은지 paired 검정입니다.", "📖 L0 대비 비교")
        stat_p = ARTIFACTS_DIR / "dashboard_stat_vs_l0.csv"
        if stat_p.exists():
            st.dataframe(pd.read_csv(stat_p), width="stretch")
        else:
            st.dataframe(build_stat_comparison_table(), width="stretch")

        st.subheader("인접 Level 통계 검정")
        _help(TAB1_STATS_HELP, "📖 통계 표 열 설명")
        for metric, df in adjacent_level_summary().items():
            st.markdown(f"**{metric}** — L0→L1→L2→L4")
            st.dataframe(df, width="stretch")

        stat_md = REPORTS_DIR / "statistical_validation.md"
        if stat_md.exists():
            with st.expander("통계 검정 원문"):
                st.markdown(stat_md.read_text(encoding="utf-8"))

        if show_help and (REPORTS_DIR / "eda_decisions.md").exists():
            with st.expander("EDA 근거 (eda_decisions.md)"):
                st.markdown((REPORTS_DIR / "eda_decisions.md").read_text(encoding="utf-8"))

        st.subheader("해석")
        st.markdown(interpret_experiments(exp))
        st.subheader("향후 실험 제안")
        st.markdown(future_experiment_ideas())

        fig, ax = plt.subplots(figsize=(8, 4))
        plot_exp = exp.head(12)
        ax.bar(range(len(plot_exp)), plot_exp["f1_fail"], alpha=0.8)
        ax.set_xticks(range(len(plot_exp)))
        ax.set_xticklabels(plot_exp["experiment_id"], rotation=45, ha="right")
        ax.set_ylabel("F1 (Fail)")
        ax.set_title("상위 실험 OOF F1")
        st.pyplot(fig)
        plt.close()

    with tab2:
        st.header("입력 변수(센서) 분석")
        _help(TAB2_INTRO, "📖 이 탭 읽는 법")

        fa = _load_feature_analysis()
        if "error" in fa:
            st.error(fa["error"])
            st.info("로컬에서 `python scripts/build_dashboard_artifacts.py` 실행 후 재배포하세요.")
        else:
            fi = fa["feature_importance"]
            st.subheader("Feature Importance (챔피언 LGBM)")
            _help(TAB2_IMPORTANCE_HELP, "📖 Importance란?")
            st.dataframe(fi.head(25), width="stretch")

            fig, ax = plt.subplots(figsize=(8, 5))
            top = fi.head(20)
            ax.barh(top["feature"][::-1], top["importance_mean"][::-1])
            ax.set_xlabel("Importance (gain)")
            st.pyplot(fig)
            plt.close()

            st.subheader("중요 vs 비중요 — Pass/Fail 분포 차이")
            _help(TAB2_SCATTER_HELP, "📖 산점도 읽는 법")
            pf = fa["pass_fail_stats"]
            if not pf.empty:
                st.dataframe(pf.sort_values("mw_pvalue"), width="stretch")
                sig = pf[pf["mw_pvalue"] < 0.05]
                st.info(f"Mann-Whitney p<0.05: **{len(sig)} / {len(pf)}**")
                fig2, ax2 = plt.subplots(figsize=(7, 4))
                colors = ["#c44" if t else "#48a" for t in pf["in_top_importance"]]
                ax2.scatter(pf["pass_median"], pf["fail_median"], c=colors, alpha=0.7)
                lo, hi = pf["pass_median"].min(), pf["pass_median"].max()
                ax2.plot([lo, hi], [lo, hi], "k--", lw=1)
                ax2.set_xlabel("Pass 중앙값")
                ax2.set_ylabel("Fail 중앙값")
                st.pyplot(fig2)
                plt.close()

            st.subheader("전역 Mutual Information (상위 30)")
            st.dataframe(fa["mutual_info_top"], width="stretch")

            if not fa["corr_top"].empty:
                st.subheader("상위 특성 상관관계")
                fig3, ax3 = plt.subplots(figsize=(7, 6))
                sns.heatmap(fa["corr_top"], ax=ax3, cmap="RdBu_r", center=0, annot=False)
                st.pyplot(fig3)
                plt.close()

            st.markdown(TAB2_EDA_INSIGHT)

    with tab3:
        st.header("오분류 심화 분석 (hold-out)")
        _help(TAB3_INTRO, "📖 이 탭 읽는 법")
        _help(TAB3_HOLDOUT_HELP, "📖 OOF vs Hold-out")

        cfg = load_champion_config()
        if cfg:
            hm = cfg.get("holdout_metrics", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Hold-out F1", f"{hm.get('f1_fail', 0):.3f}")
            c2.metric("Hold-out BER", f"{hm.get('ber', 0):.3f}")
            c3.metric("Threshold", f"{cfg.get('threshold', 0):.3f}")
            c4.metric("Hold-out AUPRC", f"{hm.get('auprc', 0):.3f}")

        margin_near = st.slider("임계값 근접 margin", 0.01, 0.15, 0.05, 0.01)
        margin_far = st.slider("확신 오류 margin", 0.10, 0.40, 0.15, 0.01)
        _help(TAB3_BUCKET_HELP, "📖 오분류 bucket 설명")

        mis = _load_mis_enriched(margin_near, margin_far)
        if mis.empty:
            st.warning("오분류 데이터 없음. `artifacts/misclassified_samples.csv` 필요")
        else:
            fn_n = (mis["error_type"] == "FN").sum()
            fp_n = (mis["error_type"] == "FP").sum()
            st.info(f"오분류 **{len(mis)}건** — FN **{fn_n}** · FP **{fp_n}**")

            st.subheader("오분류 유형 분포")
            st.bar_chart(mis["error_bucket"].value_counts())

            bucket_filter = st.multiselect(
                "표시할 bucket", mis["error_bucket"].unique().tolist(),
                default=mis["error_bucket"].unique().tolist(),
            )
            sub = mis[mis["error_bucket"].isin(bucket_filter)] if bucket_filter else mis

            st.subheader("샘플 검토")
            idx = st.number_input("행 index", 0, max(0, len(sub) - 1), 0)
            row = sub.iloc[int(idx)]
            meta_cols = [
                c for c in [
                    "y_true", "y_pred", "y_proba", "margin", "error_type",
                    "error_bucket", "label_noise_suspicion", "near_threshold",
                ]
                if c in sub.columns
            ]
            st.table(pd.DataFrame({"항목": meta_cols, "값": [row[c] for c in meta_cols]}))

            sensor_cols = [c for c in row.index if c.startswith("f_")]
            st.line_chart(pd.Series(row[sensor_cols].astype(float).values))

            display_cols = [c for c in meta_cols + sensor_cols[:20] if c in sub.columns]
            st.dataframe(sub.sort_values("margin")[display_cols].head(50), width="stretch", height=320)

            near = sub[sub["near_threshold"]]
            far = sub[~sub["near_threshold"] & (sub["margin"] >= margin_far)]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**임계값 근접** ({len(near)}건)")
                st.write(near[meta_cols].describe() if len(near) else "없음")
            with c2:
                st.markdown(f"**확신 오류** ({len(far)}건)")
                st.write(far[meta_cols].describe() if len(far) else "없음")

            if "label_noise_suspicion" in sub.columns:
                _help(TAB3_LABEL_HELP, "📖 라벨 의심")
                susp = sub[sub["label_noise_suspicion"] == "높음(패스와유사)"]
                st.subheader(f"라벨링 의심 FN ({len(susp)}건)")
                if len(susp):
                    st.dataframe(
                        susp[[c for c in meta_cols + sensor_cols[:15] if c in susp.columns]],
                        width="stretch",
                    )

            st.markdown(misclassification_insights(mis))

            plan_md = REPORTS_DIR / "model_refinement_plan.md"
            if plan_md.exists():
                with st.expander("모델 고도화 계획"):
                    st.markdown(plan_md.read_text(encoding="utf-8"))

            fig, ax = plt.subplots(figsize=(6, 4))
            thr = cfg.get("threshold", 0.025) if cfg else 0.025
            for et, color in [("FN", "coral"), ("FP", "steelblue")]:
                m = sub[sub["error_type"] == et]
                if len(m):
                    ax.scatter(m["y_proba"], m["margin"], label=et, alpha=0.7, c=color)
            ax.axvline(thr, color="k", ls="--", label=f"threshold={thr:.3f}")
            ax.legend()
            st.pyplot(fig)
            plt.close()


if __name__ == "__main__":
    run()
