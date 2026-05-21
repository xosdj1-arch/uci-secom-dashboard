# Statistical Validation Report

> **표 열·검정 해석**: [`보고서_가이드.md`](보고서_가이드.md) §6 — exp_a/b, p_adjusted, significant, engineering_ok 등.

## Adjacent levels — f1_fail

  exp_a         exp_b  metric   mean_a   mean_b  delta_a_minus_b  t_pvalue  wilcoxon_pvalue  cohens_d_paired        winner  p_adjusted  significant  engineering_ok
     L0            L1 f1_fail 0.195613 0.000000         0.195613  0.000230           0.0625         6.288094            L0      0.2500        False            True
     L1        L2_xgb f1_fail 0.000000 0.064327        -0.064327  0.203937           0.5000        -0.758350        L2_xgb      1.0000        False            True
 L2_xgb       L2_lgbm f1_fail 0.064327 0.060000         0.004327  0.898410           1.0000         0.067987        L2_xgb      1.0000        False           False
L2_lgbm L4_lgbm_tuned f1_fail 0.060000 0.169152        -0.109152  0.148645           0.1875        -0.892989 L4_lgbm_tuned      0.5625        False            True



## Adjacent levels — ber

  exp_a         exp_b metric   mean_a   mean_b  delta_a_minus_b  t_pvalue  wilcoxon_pvalue  cohens_d_paired        winner  p_adjusted  significant  engineering_ok
     L0            L1    ber 0.386340 0.500000        -0.113660  0.003186           0.0625        -3.165474            L0      0.2500        False            True
     L1        L2_xgb    ber 0.500000 0.483327         0.016673  0.254199           0.6250         0.665147        L2_xgb      1.0000        False           False
 L2_xgb       L2_lgbm    ber 0.483327 0.482959         0.000368  0.971269           1.0000         0.019160       L2_lgbm      1.0000        False           False
L2_lgbm L4_lgbm_tuned    ber 0.482959 0.447599         0.035360  0.150177           0.1875         0.888592 L4_lgbm_tuned      0.5625        False            True



## Adjacent levels — auprc

  exp_a         exp_b metric   mean_a   mean_b  delta_a_minus_b  t_pvalue  wilcoxon_pvalue  cohens_d_paired  winner  p_adjusted  significant  engineering_ok
     L0            L1  auprc 0.163142 0.215940        -0.052798  0.305261           0.4375        -0.587365      L1         1.0        False            True
     L1        L2_xgb  auprc 0.215940 0.198587         0.017352  0.358175           0.3125         0.518661      L1         1.0        False           False
 L2_xgb       L2_lgbm  auprc 0.198587 0.193396         0.005192  0.811177           1.0000         0.127583  L2_xgb         1.0        False           False
L2_lgbm L4_lgbm_tuned  auprc 0.193396 0.188861         0.004535  0.775986           0.8125         0.152212 L2_lgbm         1.0        False           False



## Champion vs L0

exp_a              exp_b  metric   mean_a   mean_b  delta_a_minus_b  t_pvalue  wilcoxon_pvalue  cohens_d_paired winner
   L0 L3_sampling_samp_F f1_fail 0.195613 0.101587         0.094026  0.222877           0.3125         0.720778     L0