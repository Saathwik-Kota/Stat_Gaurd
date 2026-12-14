# Experiment Audit Readout: `hte_segment_audit`

## Decision: **KILL**

### Decision Rationale
- Primary sequential inference is significantly negative (estimate=-0.006228, CI=[-0.00989, -0.0004589]).

### Recommended Actions
- Kill variant; primary KPI degraded beyond statistical noise.

## 1. Integrity Diagnostics (SRM & Covariate Balance)
- **Fixed SRM:** `chi2=2.6420`, `p=0.1041`, `passed=True` (`alpha=0.001`)
- **Sequential SRM:** `passed=True`, `first_flagged_day=None`
- **Covariate Balance (`SMD <= 0.1`):** `max_abs_smd=0.0089`, `passed=True`, `flagged=[]`

## 2. Variance Reduction Summary
- **Method:** `cupac_ridge` (`fit_time_ms=1530.3 ms`)
- **Raw ATE:** `-0.00452` (`SE=0.00285`, `p=0.1121`)
- **Adjusted ATE:** `-0.00623` (`SE=0.00268`, `p=0.02007`)
- **Variance Reduction:** `11.41%` (`1.13x` sample multiplier)

## 3. Sequential Inference Trajectory
- **Method:** `msprt` (`significant=True`, `direction=negative`)
- **Final Estimate:** `-0.00623`, `CI=[-0.00989, -0.00046]`, `p=0.02718`
- **First Crossing Day:** `16` (Naive daily first crossing: `3`)

## 4. Exposure-Day Novelty & Decay Analysis
- **Fit Method:** `exponential_curve` (`n_exposure_days=21`)
- **Asymptotic Steady-State Lift (`tau_inf`):** `-0.00045` | `delta_0=0.00551` (`p=0.8352`) | `half_life=0.46d`
- **Novelty Detected:** `False` | **Stabilized:** `True`

## 5. Non-Inferiority Guardrails

| Guardrail | Direction | Margin | Diff | CI | NI p-value | Passed |
|---|---|---:|---:|---|---:|---|
| api_latency_ms | higher_is_worse | 15 | -0.01175 | [-0.2385, 0.215] | 0 | True |

## 6. Guarded HTE & Causal Segment Discovery
- **Chernozhukov BLP Omnibus Test (`native_crossfit_lgbm_dr`):** `beta_het=0.3639` (`SE=0.1457`, `p=0.01246`), `heterogeneity_detected=True`

| Segment | Value | N (C / T) | ATE | p_raw | q_BH | p_Holm | DR CATE |
|---|---|---|---:|---:|---:|---:|---:|
| user_segment | new_visitor | 17584/17211 | -0.00778 | 0.03694 | 0.1847 | 0.3324 | -0.00599 |
| user_segment | returning_browser | 25342/24859 | -0.00224 | 0.5886 | 0.6654 | 1 | -0.00280 |
| user_segment | returning_buyer | 7331/7673 | -0.01954 | 0.01674 | 0.1674 | 0.1674 | -0.01657 |
| device_type | desktop | 16177/16122 | -0.00425 | 0.4039 | 0.6654 | 1 | -0.00576 |
| device_type | mobile | 30127/29672 | -0.00482 | 0.187 | 0.3741 | 1 | -0.00600 |
| device_type | tablet | 3953/3949 | -0.00403 | 0.6876 | 0.6876 | 1 | -0.00666 |
| noise_segment | seg_a | 12633/12548 | -0.00406 | 0.4742 | 0.6654 | 1 | -0.00623 |
| noise_segment | seg_b | 12394/12375 | -0.00925 | 0.1066 | 0.3554 | 0.853 | -0.00584 |
| noise_segment | seg_c | 12633/12359 | 0.00300 | 0.5989 | 0.6654 | 1 | -0.00599 |
| noise_segment | seg_d | 12597/12461 | -0.00782 | 0.1676 | 0.3741 | 1 | -0.00584 |
