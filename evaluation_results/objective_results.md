# Project 1 objective results

Protocol: `primary`. Results: `D:\FYP CODE\results_project1_v4\definitive\primary`.

| Objective | Evaluation status | Definitive final fits available / required |
|---|---|---|
| Feature comparison and development-selected fusion contrast | evaluated | 45 / 45 |
| Matched Poincare and Euclidean benchmark | evaluated | 30 / 30 |
| Calibration and smoothing effects | evaluated | 120 / 120 |

A completed evaluation may favour either method or show mixed results. Positive improvement is not a prerequisite for answering an objective.

## Objective 1

| Model | Metric | P1 | P2 | P3 | P4 | P5 | Mean | Sample SD |
|---|---|---|---|---|---|---|---|---|
| amplitude_only | macro_f1 | 0.3515 | 0.4524 | 0.4020 | 0.3767 | 0.5592 | 0.4284 | 0.0821 |
| covariance_only | macro_f1 | 0.4263 | 0.3802 | 0.4940 | 0.4915 | 0.5186 | 0.4621 | 0.0571 |
| fused_poincare | macro_f1 | 0.4162 | 0.3826 | 0.5274 | 0.4434 | 0.5364 | 0.4612 | 0.0681 |

| Participant | Selected single branch | Covariance inner macro-F1 | Amplitude inner macro-F1 |
|---|---|---|---|
| P1 | covariance_only | 0.4720 | 0.4464 |
| P2 | covariance_only | 0.4281 | 0.3704 |
| P3 | covariance_only | 0.3703 | 0.3501 |
| P4 | amplitude_only | 0.4692 | 0.4830 |
| P5 | covariance_only | 0.4442 | 0.4061 |

| Contrast | Metric | P1 | P2 | P3 | P4 | P5 | Mean difference | Sample SD |
|---|---|---|---|---|---|---|---|---|
| zero_calibration / covariance_minus_amplitude / raw | macro_f1 | 0.0748 | -0.0722 | 0.0919 | 0.1148 | -0.0406 | 0.0338 | 0.0842 |
| zero_calibration / fusion_minus_development_selected_branch / raw | macro_f1 | -0.0102 | 0.0024 | 0.0334 | 0.0667 | 0.0178 | 0.0220 | 0.0299 |
| zero_calibration / fusion_minus_covariance / raw | macro_f1 | -0.0102 | 0.0024 | 0.0334 | -0.0481 | 0.0178 | -0.0009 | 0.0310 |
| zero_calibration / fusion_minus_amplitude / raw | macro_f1 | 0.0647 | -0.0698 | 0.1253 | 0.0667 | -0.0228 | 0.0328 | 0.0780 |

The main fusion comparator was selected from inner development results. Capacity differs across single-branch and fused models, so this assesses the combined design rather than isolated information complementarity.

## Objective 2

| Model | Metric | P1 | P2 | P3 | P4 | P5 | Mean | Sample SD |
|---|---|---|---|---|---|---|---|---|
| fused_euclidean | macro_f1 | 0.4044 | 0.3916 | 0.5362 | 0.4405 | 0.5374 | 0.4620 | 0.0706 |
| fused_euclidean | accuracy | 0.5753 | 0.4097 | 0.5607 | 0.6979 | 0.6863 | 0.5860 | 0.1166 |
| fused_poincare | macro_f1 | 0.4162 | 0.3826 | 0.5274 | 0.4434 | 0.5364 | 0.4612 | 0.0681 |
| fused_poincare | accuracy | 0.5715 | 0.4062 | 0.5575 | 0.6987 | 0.6895 | 0.5847 | 0.1191 |

| Contrast | Metric | P1 | P2 | P3 | P4 | P5 | Mean difference | Sample SD |
|---|---|---|---|---|---|---|---|---|
| zero_calibration / poincare_minus_euclidean / raw | macro_f1 | 0.0117 | -0.0090 | -0.0088 | 0.0030 | -0.0011 | -0.0008 | 0.0087 |
| zero_calibration / poincare_minus_euclidean / raw | accuracy | -0.0039 | -0.0034 | -0.0032 | 0.0008 | 0.0032 | -0.0013 | 0.0031 |

Latent diagnostics are in `objective2_latent_by_seed.csv`, `objective2_latent_participant_means.csv` and `objective2_latent_summary.csv`. The last file reports descriptive means and sample SDs across participant seed means, separately for each geometry. Norm statistics have different geometric bounds and cannot establish that one geometry is intrinsically more stable.

## Objective 3

| Model | Metric | P1 | P2 | P3 | P4 | P5 | Mean | Sample SD |
|---|---|---|---|---|---|---|---|---|
| calibrated / amplitude_only / causal_smoothed | macro_f1 | 0.4311 | 0.5004 | 0.5160 | 0.3649 | 0.5291 | 0.4683 | 0.0691 |
| calibrated / amplitude_only / causal_smoothed | kappa | 0.2199 | 0.3061 | 0.3249 | 0.1170 | 0.4640 | 0.2864 | 0.1290 |
| calibrated / amplitude_only / raw | macro_f1 | 0.4234 | 0.4936 | 0.5039 | 0.3643 | 0.5290 | 0.4628 | 0.0676 |
| calibrated / amplitude_only / raw | kappa | 0.2067 | 0.2970 | 0.3080 | 0.1071 | 0.4437 | 0.2725 | 0.1253 |
| calibrated / amplitude_only / retrospective_smoothed | macro_f1 | 0.4303 | 0.4966 | 0.5152 | 0.3631 | 0.5307 | 0.4672 | 0.0696 |
| calibrated / amplitude_only / retrospective_smoothed | kappa | 0.2182 | 0.3020 | 0.3234 | 0.1123 | 0.4654 | 0.2843 | 0.1310 |
| calibrated / covariance_only / causal_smoothed | macro_f1 | 0.4750 | 0.5774 | 0.4883 | 0.3878 | 0.2837 | 0.4424 | 0.1113 |
| calibrated / covariance_only / causal_smoothed | kappa | 0.2390 | 0.3892 | 0.3227 | 0.1745 | 0.0933 | 0.2438 | 0.1171 |
| calibrated / covariance_only / raw | macro_f1 | 0.4617 | 0.5661 | 0.4890 | 0.3889 | 0.2875 | 0.4387 | 0.1057 |
| calibrated / covariance_only / raw | kappa | 0.2188 | 0.3702 | 0.3196 | 0.1704 | 0.0908 | 0.2340 | 0.1125 |
| calibrated / covariance_only / retrospective_smoothed | macro_f1 | 0.4710 | 0.5755 | 0.4894 | 0.3856 | 0.2838 | 0.4411 | 0.1108 |
| calibrated / covariance_only / retrospective_smoothed | kappa | 0.2331 | 0.3869 | 0.3234 | 0.1701 | 0.0929 | 0.2413 | 0.1174 |
| calibrated / fused_euclidean / causal_smoothed | macro_f1 | 0.4783 | 0.6102 | 0.4794 | 0.4023 | 0.2992 | 0.4539 | 0.1143 |
| calibrated / fused_euclidean / causal_smoothed | kappa | 0.2490 | 0.4312 | 0.2933 | 0.2108 | 0.1083 | 0.2585 | 0.1183 |
| calibrated / fused_euclidean / raw | macro_f1 | 0.4694 | 0.5913 | 0.4801 | 0.3999 | 0.3005 | 0.4482 | 0.1073 |
| calibrated / fused_euclidean / raw | kappa | 0.2336 | 0.4004 | 0.2917 | 0.2019 | 0.1037 | 0.2462 | 0.1099 |
| calibrated / fused_euclidean / retrospective_smoothed | macro_f1 | 0.4741 | 0.6073 | 0.4809 | 0.3998 | 0.2989 | 0.4522 | 0.1136 |
| calibrated / fused_euclidean / retrospective_smoothed | kappa | 0.2429 | 0.4271 | 0.2945 | 0.2060 | 0.1067 | 0.2555 | 0.1180 |
| calibrated / fused_poincare / causal_smoothed | macro_f1 | 0.4745 | 0.5912 | 0.4856 | 0.4068 | 0.2858 | 0.4488 | 0.1125 |
| calibrated / fused_poincare / causal_smoothed | kappa | 0.2424 | 0.4040 | 0.3033 | 0.2174 | 0.0876 | 0.2509 | 0.1163 |
| calibrated / fused_poincare / raw | macro_f1 | 0.4661 | 0.5746 | 0.4826 | 0.4047 | 0.2877 | 0.4431 | 0.1061 |
| calibrated / fused_poincare / raw | kappa | 0.2279 | 0.3767 | 0.2962 | 0.2104 | 0.0845 | 0.2391 | 0.1084 |
| calibrated / fused_poincare / retrospective_smoothed | macro_f1 | 0.4701 | 0.5881 | 0.4869 | 0.4043 | 0.2858 | 0.4470 | 0.1116 |
| calibrated / fused_poincare / retrospective_smoothed | kappa | 0.2357 | 0.3999 | 0.3044 | 0.2125 | 0.0864 | 0.2478 | 0.1160 |
| zero_calibration / amplitude_only / causal_smoothed | macro_f1 | 0.3541 | 0.4618 | 0.4030 | 0.3832 | 0.5595 | 0.4323 | 0.0813 |
| zero_calibration / amplitude_only / causal_smoothed | kappa | 0.1380 | 0.2519 | 0.2077 | 0.1467 | 0.4643 | 0.2417 | 0.1329 |
| zero_calibration / amplitude_only / raw | macro_f1 | 0.3515 | 0.4524 | 0.4020 | 0.3767 | 0.5592 | 0.4284 | 0.0821 |
| zero_calibration / amplitude_only / raw | kappa | 0.1305 | 0.2389 | 0.2023 | 0.1339 | 0.4452 | 0.2302 | 0.1287 |
| zero_calibration / amplitude_only / retrospective_smoothed | macro_f1 | 0.3544 | 0.4591 | 0.4025 | 0.3804 | 0.5595 | 0.4312 | 0.0814 |
| zero_calibration / amplitude_only / retrospective_smoothed | kappa | 0.1387 | 0.2492 | 0.2067 | 0.1406 | 0.4647 | 0.2400 | 0.1340 |
| zero_calibration / covariance_only / causal_smoothed | macro_f1 | 0.4334 | 0.3778 | 0.4956 | 0.4940 | 0.5190 | 0.4640 | 0.0577 |
| zero_calibration / covariance_only / causal_smoothed | kappa | 0.1711 | 0.1793 | 0.3081 | 0.3107 | 0.2877 | 0.2514 | 0.0701 |
| zero_calibration / covariance_only / raw | macro_f1 | 0.4263 | 0.3802 | 0.4940 | 0.4915 | 0.5186 | 0.4621 | 0.0571 |
| zero_calibration / covariance_only / raw | kappa | 0.1602 | 0.1767 | 0.3033 | 0.2978 | 0.2847 | 0.2445 | 0.0700 |
| zero_calibration / covariance_only / retrospective_smoothed | macro_f1 | 0.4293 | 0.3790 | 0.4957 | 0.4915 | 0.5187 | 0.4628 | 0.0574 |
| zero_calibration / covariance_only / retrospective_smoothed | kappa | 0.1657 | 0.1801 | 0.3082 | 0.3053 | 0.2857 | 0.2490 | 0.0702 |
| zero_calibration / fused_euclidean / causal_smoothed | macro_f1 | 0.4039 | 0.3936 | 0.5327 | 0.4452 | 0.5451 | 0.4641 | 0.0711 |
| zero_calibration / fused_euclidean / causal_smoothed | kappa | 0.1451 | 0.1884 | 0.3292 | 0.2339 | 0.3076 | 0.2408 | 0.0778 |
| zero_calibration / fused_euclidean / raw | macro_f1 | 0.4044 | 0.3916 | 0.5362 | 0.4405 | 0.5374 | 0.4620 | 0.0706 |
| zero_calibration / fused_euclidean / raw | kappa | 0.1422 | 0.1814 | 0.3295 | 0.2289 | 0.2986 | 0.2361 | 0.0782 |
| zero_calibration / fused_euclidean / retrospective_smoothed | macro_f1 | 0.4012 | 0.3937 | 0.5342 | 0.4419 | 0.5449 | 0.4632 | 0.0722 |
| zero_calibration / fused_euclidean / retrospective_smoothed | kappa | 0.1427 | 0.1883 | 0.3307 | 0.2282 | 0.3065 | 0.2393 | 0.0789 |
| zero_calibration / fused_poincare / causal_smoothed | macro_f1 | 0.4191 | 0.3844 | 0.5273 | 0.4492 | 0.5461 | 0.4652 | 0.0695 |
| zero_calibration / fused_poincare / causal_smoothed | kappa | 0.1595 | 0.1817 | 0.3281 | 0.2365 | 0.3049 | 0.2421 | 0.0739 |
| zero_calibration / fused_poincare / raw | macro_f1 | 0.4162 | 0.3826 | 0.5274 | 0.4434 | 0.5364 | 0.4612 | 0.0681 |
| zero_calibration / fused_poincare / raw | kappa | 0.1539 | 0.1752 | 0.3234 | 0.2298 | 0.2945 | 0.2354 | 0.0734 |
| zero_calibration / fused_poincare / retrospective_smoothed | macro_f1 | 0.4166 | 0.3849 | 0.5288 | 0.4457 | 0.5465 | 0.4645 | 0.0704 |
| zero_calibration / fused_poincare / retrospective_smoothed | kappa | 0.1576 | 0.1819 | 0.3296 | 0.2304 | 0.3046 | 0.2408 | 0.0749 |

| Contrast | Metric | P1 | P2 | P3 | P4 | P5 | Mean difference | Sample SD |
|---|---|---|---|---|---|---|---|---|
| calibrated / amplitude_only / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0132 | 0.0091 | 0.0168 | 0.0099 | 0.0203 | 0.0138 | 0.0047 |
| calibrated / amplitude_only / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | 0.0077 | 0.0069 | 0.0121 | 0.0006 | 0.0001 | 0.0055 | 0.0051 |
| calibrated / amplitude_only / retrospective_minus_causal | kappa | -0.0018 | -0.0041 | -0.0014 | -0.0047 | 0.0015 | -0.0021 | 0.0025 |
| calibrated / amplitude_only / retrospective_minus_causal | macro_f1 | -0.0008 | -0.0038 | -0.0008 | -0.0018 | 0.0016 | -0.0011 | 0.0020 |
| calibrated / amplitude_only / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0114 | 0.0050 | 0.0154 | 0.0052 | 0.0218 | 0.0117 | 0.0071 |
| calibrated / amplitude_only / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | 0.0069 | 0.0030 | 0.0113 | -0.0012 | 0.0017 | 0.0043 | 0.0049 |
| calibrated / covariance_only / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0202 | 0.0190 | 0.0031 | 0.0041 | 0.0025 | 0.0098 | 0.0090 |
| calibrated / covariance_only / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | 0.0132 | 0.0112 | -0.0008 | -0.0011 | -0.0037 | 0.0038 | 0.0078 |
| calibrated / covariance_only / retrospective_minus_causal | kappa | -0.0059 | -0.0022 | 0.0007 | -0.0045 | -0.0004 | -0.0025 | 0.0028 |
| calibrated / covariance_only / retrospective_minus_causal | macro_f1 | -0.0039 | -0.0019 | 0.0012 | -0.0022 | 0.0001 | -0.0014 | 0.0020 |
| calibrated / covariance_only / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0143 | 0.0167 | 0.0038 | -0.0004 | 0.0021 | 0.0073 | 0.0077 |
| calibrated / covariance_only / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | 0.0093 | 0.0093 | 0.0004 | -0.0033 | -0.0036 | 0.0024 | 0.0065 |
| calibrated / fused_euclidean / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0155 | 0.0308 | 0.0016 | 0.0089 | 0.0046 | 0.0123 | 0.0116 |
| calibrated / fused_euclidean / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | 0.0088 | 0.0190 | -0.0006 | 0.0024 | -0.0013 | 0.0057 | 0.0084 |
| calibrated / fused_euclidean / retrospective_minus_causal | kappa | -0.0061 | -0.0040 | 0.0012 | -0.0048 | -0.0016 | -0.0031 | 0.0029 |
| calibrated / fused_euclidean / retrospective_minus_causal | macro_f1 | -0.0042 | -0.0029 | 0.0015 | -0.0025 | -0.0003 | -0.0017 | 0.0023 |
| calibrated / fused_euclidean / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0093 | 0.0268 | 0.0028 | 0.0041 | 0.0030 | 0.0092 | 0.0102 |
| calibrated / fused_euclidean / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | 0.0046 | 0.0161 | 0.0008 | -0.0001 | -0.0015 | 0.0040 | 0.0071 |
| calibrated / fused_poincare / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0144 | 0.0274 | 0.0070 | 0.0070 | 0.0030 | 0.0118 | 0.0096 |
| calibrated / fused_poincare / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | 0.0085 | 0.0167 | 0.0029 | 0.0022 | -0.0019 | 0.0057 | 0.0072 |
| calibrated / fused_poincare / retrospective_minus_causal | kappa | -0.0067 | -0.0041 | 0.0011 | -0.0049 | -0.0012 | -0.0031 | 0.0031 |
| calibrated / fused_poincare / retrospective_minus_causal | macro_f1 | -0.0045 | -0.0031 | 0.0014 | -0.0026 | -0.0000 | -0.0018 | 0.0024 |
| calibrated / fused_poincare / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0078 | 0.0232 | 0.0082 | 0.0021 | 0.0019 | 0.0086 | 0.0087 |
| calibrated / fused_poincare / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | 0.0040 | 0.0135 | 0.0043 | -0.0004 | -0.0020 | 0.0039 | 0.0060 |
| calibrated_minus_zero / amplitude_only / causal_smoothed | kappa | 0.0820 | 0.0541 | 0.1172 | -0.0297 | -0.0004 | 0.0446 | 0.0598 |
| calibrated_minus_zero / amplitude_only / causal_smoothed | macro_f1 | 0.0770 | 0.0387 | 0.1130 | -0.0183 | -0.0304 | 0.0360 | 0.0612 |
| calibrated_minus_zero / amplitude_only / raw | kappa | 0.0762 | 0.0582 | 0.1057 | -0.0267 | -0.0016 | 0.0424 | 0.0550 |
| calibrated_minus_zero / amplitude_only / raw | macro_f1 | 0.0719 | 0.0411 | 0.1019 | -0.0124 | -0.0302 | 0.0345 | 0.0556 |
| calibrated_minus_zero / amplitude_only / retrospective_smoothed | kappa | 0.0794 | 0.0527 | 0.1168 | -0.0284 | 0.0007 | 0.0443 | 0.0586 |
| calibrated_minus_zero / amplitude_only / retrospective_smoothed | macro_f1 | 0.0759 | 0.0375 | 0.1127 | -0.0173 | -0.0288 | 0.0360 | 0.0603 |
| calibrated_minus_zero / covariance_only / causal_smoothed | kappa | 0.0679 | 0.2098 | 0.0147 | -0.1361 | -0.1944 | -0.0076 | 0.1619 |
| calibrated_minus_zero / covariance_only / causal_smoothed | macro_f1 | 0.0416 | 0.1996 | -0.0074 | -0.1062 | -0.2352 | -0.0215 | 0.1627 |
| calibrated_minus_zero / covariance_only / raw | kappa | 0.0586 | 0.1935 | 0.0163 | -0.1274 | -0.1939 | -0.0106 | 0.1536 |
| calibrated_minus_zero / covariance_only / raw | macro_f1 | 0.0354 | 0.1859 | -0.0049 | -0.1026 | -0.2311 | -0.0235 | 0.1558 |
| calibrated_minus_zero / covariance_only / retrospective_smoothed | kappa | 0.0673 | 0.2068 | 0.0152 | -0.1352 | -0.1928 | -0.0077 | 0.1602 |
| calibrated_minus_zero / covariance_only / retrospective_smoothed | macro_f1 | 0.0417 | 0.1965 | -0.0063 | -0.1059 | -0.2349 | -0.0218 | 0.1615 |
| calibrated_minus_zero / fused_euclidean / causal_smoothed | kappa | 0.1039 | 0.2428 | -0.0359 | -0.0231 | -0.1993 | 0.0177 | 0.1656 |
| calibrated_minus_zero / fused_euclidean / causal_smoothed | macro_f1 | 0.0743 | 0.2166 | -0.0533 | -0.0429 | -0.2459 | -0.0102 | 0.1711 |
| calibrated_minus_zero / fused_euclidean / raw | kappa | 0.0914 | 0.2190 | -0.0378 | -0.0270 | -0.1949 | 0.0101 | 0.1549 |
| calibrated_minus_zero / fused_euclidean / raw | macro_f1 | 0.0650 | 0.1997 | -0.0562 | -0.0406 | -0.2369 | -0.0138 | 0.1613 |
| calibrated_minus_zero / fused_euclidean / retrospective_smoothed | kappa | 0.1002 | 0.2388 | -0.0362 | -0.0222 | -0.1998 | 0.0162 | 0.1639 |
| calibrated_minus_zero / fused_euclidean / retrospective_smoothed | macro_f1 | 0.0729 | 0.2136 | -0.0533 | -0.0421 | -0.2459 | -0.0110 | 0.1699 |
| calibrated_minus_zero / fused_poincare / causal_smoothed | kappa | 0.0828 | 0.2224 | -0.0249 | -0.0191 | -0.2173 | 0.0088 | 0.1613 |
| calibrated_minus_zero / fused_poincare / causal_smoothed | macro_f1 | 0.0555 | 0.2068 | -0.0418 | -0.0423 | -0.2603 | -0.0164 | 0.1702 |
| calibrated_minus_zero / fused_poincare / raw | kappa | 0.0740 | 0.2014 | -0.0272 | -0.0194 | -0.2099 | 0.0038 | 0.1510 |
| calibrated_minus_zero / fused_poincare / raw | macro_f1 | 0.0499 | 0.1920 | -0.0448 | -0.0388 | -0.2486 | -0.0181 | 0.1605 |
| calibrated_minus_zero / fused_poincare / retrospective_smoothed | kappa | 0.0781 | 0.2180 | -0.0252 | -0.0180 | -0.2182 | 0.0070 | 0.1596 |
| calibrated_minus_zero / fused_poincare / retrospective_smoothed | macro_f1 | 0.0534 | 0.2032 | -0.0419 | -0.0414 | -0.2608 | -0.0175 | 0.1689 |
| zero_calibration / amplitude_only / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0074 | 0.0131 | 0.0054 | 0.0128 | 0.0191 | 0.0116 | 0.0054 |
| zero_calibration / amplitude_only / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | 0.0026 | 0.0094 | 0.0010 | 0.0065 | 0.0003 | 0.0040 | 0.0039 |
| zero_calibration / amplitude_only / retrospective_minus_causal | kappa | 0.0008 | -0.0027 | -0.0010 | -0.0061 | 0.0004 | -0.0017 | 0.0028 |
| zero_calibration / amplitude_only / retrospective_minus_causal | macro_f1 | 0.0003 | -0.0027 | -0.0006 | -0.0028 | -0.0000 | -0.0012 | 0.0015 |
| zero_calibration / amplitude_only / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0082 | 0.0104 | 0.0043 | 0.0068 | 0.0195 | 0.0098 | 0.0058 |
| zero_calibration / amplitude_only / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | 0.0029 | 0.0066 | 0.0004 | 0.0037 | 0.0003 | 0.0028 | 0.0026 |
| zero_calibration / covariance_only / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0109 | 0.0026 | 0.0048 | 0.0128 | 0.0030 | 0.0068 | 0.0047 |
| zero_calibration / covariance_only / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | 0.0071 | -0.0025 | 0.0016 | 0.0025 | 0.0004 | 0.0018 | 0.0035 |
| zero_calibration / covariance_only / retrospective_minus_causal | kappa | -0.0054 | 0.0008 | 0.0001 | -0.0054 | -0.0020 | -0.0024 | 0.0029 |
| zero_calibration / covariance_only / retrospective_minus_causal | macro_f1 | -0.0041 | 0.0012 | 0.0001 | -0.0025 | -0.0003 | -0.0011 | 0.0021 |
| zero_calibration / covariance_only / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0055 | 0.0034 | 0.0050 | 0.0074 | 0.0010 | 0.0045 | 0.0024 |
| zero_calibration / covariance_only / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | 0.0030 | -0.0013 | 0.0017 | -0.0000 | 0.0001 | 0.0007 | 0.0017 |
| zero_calibration / fused_euclidean / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0029 | 0.0070 | -0.0003 | 0.0050 | 0.0090 | 0.0047 | 0.0036 |
| zero_calibration / fused_euclidean / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | -0.0005 | 0.0020 | -0.0035 | 0.0047 | 0.0076 | 0.0021 | 0.0043 |
| zero_calibration / fused_euclidean / retrospective_minus_causal | kappa | -0.0024 | -0.0001 | 0.0015 | -0.0057 | -0.0011 | -0.0016 | 0.0027 |
| zero_calibration / fused_euclidean / retrospective_minus_causal | macro_f1 | -0.0028 | 0.0001 | 0.0015 | -0.0033 | -0.0002 | -0.0009 | 0.0020 |
| zero_calibration / fused_euclidean / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0005 | 0.0069 | 0.0012 | -0.0007 | 0.0079 | 0.0032 | 0.0039 |
| zero_calibration / fused_euclidean / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | -0.0033 | 0.0021 | -0.0020 | 0.0015 | 0.0074 | 0.0011 | 0.0042 |
| zero_calibration / fused_poincare / causal_smoothed_minus_raw / causal_smoothed | kappa | 0.0056 | 0.0064 | 0.0047 | 0.0067 | 0.0104 | 0.0068 | 0.0022 |
| zero_calibration / fused_poincare / causal_smoothed_minus_raw / causal_smoothed | macro_f1 | 0.0029 | 0.0018 | -0.0001 | 0.0057 | 0.0098 | 0.0040 | 0.0038 |
| zero_calibration / fused_poincare / retrospective_minus_causal | kappa | -0.0020 | 0.0003 | 0.0015 | -0.0060 | -0.0003 | -0.0013 | 0.0029 |
| zero_calibration / fused_poincare / retrospective_minus_causal | macro_f1 | -0.0024 | 0.0005 | 0.0015 | -0.0035 | 0.0004 | -0.0007 | 0.0022 |
| zero_calibration / fused_poincare / retrospective_smoothed_minus_raw / retrospective_smoothed | kappa | 0.0037 | 0.0067 | 0.0062 | 0.0006 | 0.0101 | 0.0055 | 0.0036 |
| zero_calibration / fused_poincare / retrospective_smoothed_minus_raw / retrospective_smoothed | macro_f1 | 0.0005 | 0.0023 | 0.0015 | 0.0022 | 0.0102 | 0.0033 | 0.0039 |

Seed-averaged confusion counts and class-normalised rates are saved by participant and by recording in `objective3_confusion_matrices.csv` and the JSON report; `objective3_confusions_by_seed.csv` preserves each seed. The CSV scope and record_id columns preserve session nesting. Equal-participant confusion summaries average rates, not all windows pooled together. Retrospective smoothing uses future predictions and remains an offline analysis.

## Interpretation limits

Generalisation units are five participants; seeds, sessions and overlapping windows are nested. Labels are protocol-derived rather than independently measured cognition. Prior EDA included all five participants. Calibration assumes the instructed focused start. Report individual differences and sample SDs, and keep conclusions within this dataset and protocol.
