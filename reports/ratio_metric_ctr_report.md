# Experiment Audit Readout: `ratio_metric_ctr`

## Decision: **HOLD**

### Decision Rationale
- Primary sequential inference is inconclusive (estimate=0.001347, p=0.5138).

### Recommended Actions
- Hold ship decision; collect more sample or evaluate HTE segment learnings.

## 1. Integrity Diagnostics (SRM & Covariate Balance)
- **Fixed SRM:** `chi2=2.6420`, `p=0.1041`, `passed=True` (`alpha=0.001`)
- **Sequential SRM:** `passed=True`, `first_flagged_day=None`
- **Covariate Balance (`SMD <= 0.1`):** `max_abs_smd=0.0058`, `passed=True`, `flagged=[]`

## 2. Clustered Ratio Metric (Multivariate Delta Method)
- **Control Ratio:** `0.10014` | **Treatment Ratio:** `0.10149`
- **Diff:** `0.00135` (`rel_lift=1.34%`)
- **Delta Method:** `SE=0.00206`, `p=0.5138`, `CI=[-0.00270, 0.00539]`
- **Naive Event Z-Test:** `SE=0.00051`, `p=0.008098` (`SE inflation=4.06x`)

## 3. Sequential Inference Trajectory
- **Method:** `gst_obf` (`significant=False`, `direction=neutral`)
- **Final Estimate:** `0.00135`, `CI=[-0.00313, 0.00582]`, `p=0.5138`
- **First Crossing Day:** `None` (Naive daily first crossing: `2`)

## 5. Non-Inferiority Guardrails

| Guardrail | Direction | Margin | Diff | CI | NI p-value | Passed |
|---|---|---:|---:|---|---:|---|
| api_latency_ms | higher_is_worse | 15 | -0.01175 | [-0.2385, 0.215] | 0 | True |

## 6. Guarded HTE & Causal Segment Discovery

| Segment | Value | N (C / T) | ATE | p_raw | q_BH | p_Holm | DR CATE |
|---|---|---|---:|---:|---:|---:|---:|
| user_segment | new_visitor | 17584/17211 | -0.01289 | 0.5045 | 0.6968 | 1 | — |
| user_segment | returning_browser | 25342/24859 | 0.05802 | 0.1816 | 0.6273 | 1 | — |
| user_segment | returning_buyer | 7331/7673 | -0.17567 | 0.2091 | 0.6273 | 1 | — |
| device_type | desktop | 16177/16122 | 0.01512 | 0.8035 | 0.8035 | 1 | — |
| device_type | mobile | 30127/29672 | 0.02470 | 0.5281 | 0.6968 | 1 | — |
| device_type | tablet | 3953/3949 | -0.05267 | 0.5807 | 0.6968 | 1 | — |
