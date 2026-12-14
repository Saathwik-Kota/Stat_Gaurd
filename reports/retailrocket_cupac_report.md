# Experiment Audit Readout: `retailrocket_cupac`

## Decision: **HOLD**

### Decision Rationale
- Primary sequential inference is inconclusive (estimate=-0.5717, p=0.3143).

### Recommended Actions
- Hold ship decision; collect more sample or evaluate HTE segment learnings.

## 1. Integrity Diagnostics (SRM & Covariate Balance)
- **Fixed SRM:** `chi2=2.6420`, `p=0.1041`, `passed=True` (`alpha=0.001`)
- **Sequential SRM:** `passed=True`, `first_flagged_day=None`
- **Covariate Balance (`SMD <= 0.1`):** `max_abs_smd=0.0089`, `passed=True`, `flagged=[]`

## 2. Variance Reduction Summary
- **Method:** `cupac_lightgbm` (`fit_time_ms=4333.5 ms`)
- **Raw ATE:** `-0.37713` (`SE=0.30882`, `p=0.222`)
- **Adjusted ATE:** `-0.57169` (`SE=0.25860`, `p=0.02706`)
- **Variance Reduction:** `29.88%` (`1.43x` sample multiplier)

## 3. Sequential Inference Trajectory
- **Method:** `msprt` (`significant=False`, `direction=neutral`)
- **Final Estimate:** `-0.57169`, `CI=[-0.38978, 0.15533]`, `p=0.3143`
- **First Crossing Day:** `None` (Naive daily first crossing: `13`)

## 4. Exposure-Day Novelty & Decay Analysis
- **Fit Method:** `exponential_curve` (`n_exposure_days=21`)
- **Asymptotic Steady-State Lift (`tau_inf`):** `-0.01930` | `delta_0=0.13357` (`p=0.891`) | `half_life=0.57d`
- **Novelty Detected:** `False` | **Stabilized:** `True`

## 5. Non-Inferiority Guardrails

| Guardrail | Direction | Margin | Diff | CI | NI p-value | Passed |
|---|---|---:|---:|---|---:|---|
| api_latency_ms | higher_is_worse | 15 | -0.01175 | [-0.2385, 0.215] | 0 | True |
| bounce_rate | higher_is_worse | 0.02 | -0.0008561 | [-0.001842, 0.0001298] | 5.562e-264 | True |

## 6. Guarded HTE & Causal Segment Discovery
- **Chernozhukov BLP Omnibus Test (`native_crossfit_lgbm_dr`):** `beta_het=0.1573` (`SE=0.1963`, `p=0.423`), `heterogeneity_detected=False`

| Segment | Value | N (C / T) | ATE | p_raw | q_BH | p_Holm | DR CATE |
|---|---|---|---:|---:|---:|---:|---:|
| user_segment | new_visitor | 17584/17211 | -0.33786 | 0.03187 | 0.3187 | 0.3187 | -0.33970 |
| user_segment | returning_browser | 25342/24859 | -0.74006 | 0.07547 | 0.3774 | 0.6792 | -0.57790 |
| user_segment | returning_buyer | 7331/7673 | -1.61801 | 0.2064 | 0.4129 | 1 | -1.28143 |
| device_type | desktop | 16177/16122 | -0.39970 | 0.5132 | 0.6887 | 1 | -0.59708 |
| device_type | mobile | 30127/29672 | -0.51035 | 0.173 | 0.4129 | 1 | -0.60351 |
| device_type | tablet | 3953/3949 | 0.58411 | 0.551 | 0.6887 | 1 | -0.59269 |
| noise_segment | seg_a | 12633/12548 | -0.68959 | 0.2618 | 0.4363 | 1 | -0.60783 |
| noise_segment | seg_b | 12394/12375 | 0.14327 | 0.8178 | 0.8985 | 1 | -0.57717 |
| noise_segment | seg_c | 12633/12359 | -0.07896 | 0.8985 | 0.8985 | 1 | -0.61886 |
| noise_segment | seg_d | 12597/12461 | -0.87799 | 0.1538 | 0.4129 | 1 | -0.59820 |
