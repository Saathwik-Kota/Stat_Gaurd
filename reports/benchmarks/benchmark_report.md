# StatGuard Validation Benchmark Report

Generated across `n_sims=10,000` runs (`seed=42`).

## 1. Peeking False-Positive Audit (21 Daily Looks)

| Method | Empirical A/A FPR | H1 Power | Mean Stop Day (H1) |
|---|---:|---:|---:|
| Naive Daily Welch t-test | 25.57% | — | — |
| Johari mSPRT (Anytime-Valid) | 1.34% | 97.64% | 8.60 |
| Lan-DeMets O'Brien-Fleming GST | 4.70% | 99.72% | 9.50 |
| Lan-DeMets Pocock GST | 4.75% | 99.32% | 7.02 |

## 2. CUPED vs Cross-Fitted CUPAC (N=20,000)

| Estimator | SE | CI Width | Variance Reduction | Sample Multiplier | Fit Time (ms) |
|---|---:|---:|---:|---:|---:|
| Raw Welch | 0.5063 | 1.9848 | 0.00% | 1.00x | 0.4 |
| Linear CUPED | 0.4651 | 1.8232 | 15.62% | 1.19x | 1.0 |
| CUPAC (Ridge 5-Fold) | 0.4393 | 1.7223 | 24.70% | 1.33x | 402.5 |
| CUPAC (LightGBM 5-Fold) | 0.4320 | 1.6936 | 27.19% | 1.37x | 958.4 |

Zero-leakage A/A FPR: Linear CUPED = `5.21%` (`n=10,000`), Ridge CUPAC = `5.50%` (`n=2,000`), LightGBM CUPAC = `6.00%` (`n=250`).

## 3. Ratio Metric Calibration (Clustered User-Session CTR)

| Estimator | Empirical A/A FPR | Mean SE | SE Inflation Factor |
|---|---:|---:|---:|
| Naive Event-Level Z-Test | 54.59% | 0.00394 | 1.00x |
| Multivariate Delta Method | 5.14% | 0.01277 | 3.24x |

## 4. Fault-Injection Integrity Audit (SRM & Whale Outliers)

- **Sequential SRM (`50.8%/49.2%` split, `alpha=0.001`):** Detection rate = `78.83%`, median detection day = `13.0`, clean 50/50 sequential false-alarm rate = `0.030%` (vs naive daily Chi-Square FPR `0.840%`).

| Winsorization Level | ATE | SE | p-value | SE Reduction |
|---|---:|---:|---:|---:|
| raw | 5.3945 | 2.0289 | 0.007852 | 0.00% |
| p99.5 | 0.3792 | 0.4584 | 0.408 | 77.41% |
| p99.0 | 0.3521 | 0.4338 | 0.417 | 78.62% |

## 5. Guarded HTE Recovery Under Zero Global ATE (N=40,000)

- **Global ATE:** `0.322pp` (`p=0.4309` — naive test misses signal).
- **Chernozhukov BLP Omnibus Test (`native_crossfit_lgbm_dr`):** `beta_het=0.6219`, `het_p_value=2.1310e-08`, `heterogeneity_detected=True`.
- **Null Noise-Slicing FWER (`10,000` runs, M=10 slices):** Naive raw slicing FWER = `39.67%`, BH-FDR = `4.74%`, Holm-Bonferroni = `4.59%`.

| Segment | Value | ATE | p_raw | q_BH | p_Holm | DR CATE |
|---|---|---:|---:|---:|---:|---:|
| user_segment | new_visitor | -0.0265 | 5.657e-08 | 2.828e-07 | 5.091e-07 | -0.0212 |
| user_segment | returning_browser | 0.0038 | 0.5315 | 0.6027 | 1 | 0.0007 |
| user_segment | returning_buyer | 0.0777 | 1.131e-09 | 1.131e-08 | 1.131e-08 | 0.0670 |
| device_type | desktop | 0.0085 | 0.2598 | 0.6027 | 1 | 0.0058 |
| device_type | mobile | 0.0032 | 0.5424 | 0.6027 | 1 | 0.0018 |
| device_type | tablet | -0.0119 | 0.4011 | 0.6027 | 1 | -0.0014 |
| noise_segment | seg_a | 0.0069 | 0.4015 | 0.6027 | 1 | 0.0030 |
| noise_segment | seg_b | 0.0108 | 0.1873 | 0.6027 | 1 | 0.0027 |
| noise_segment | seg_c | 0.0011 | 0.8958 | 0.8958 | 1 | 0.0026 |
| noise_segment | seg_d | -0.0059 | 0.4752 | 0.6027 | 1 | 0.0029 |
