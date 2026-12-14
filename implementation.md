# StatGuard — Technical Architecture & Implementation Blueprint

## 1. Executive Overview & Engineering Principles

**StatGuard** is a production-grade **Sequential A/B Testing, Variance Reduction, and Causal Diagnostics Platform** engineered to the statistical and software standards of internal experimentation platforms (Statsig, Eppo, Uber XP, Airbnb ERF).

### Core Engineering Standards
1. **Strict Zero-Leakage Guarantee:** Pre-experiment covariates (`pre_*`) and post-experiment outcomes (`post_*`) are partitioned by strict timestamp cutoffs in DuckDB ETL and isolated by schema contracts. Cross-fitted CUPAC and DR-Learner nuisance models never inspect post-period treatment assignments out-of-fold.
2. **Anytime-Valid & Multiplicity-Safe Inference:** Continuous peeking is governed by Johari mSPRT always-valid p-values and confidence sequences alongside exact recursive Lan-DeMets Group Sequential alpha-spending boundaries. Subgroup exploration is protected by Benjamini-Hochberg (FDR), Holm-Bonferroni (FWER), and Chernozhukov BLP omnibus heterogeneity testing.
3. **Vectorized Numerical Computing:** Core statistical estimators operate on typed NumPy arrays (`NDArray[np.float64]`), enabling 10,000-iteration Monte Carlo validation audits via vectorized batching and `joblib` parallelism.
4. **Strict Typing & Validation:** Python 3.11+, `src`-layout installable package (`statguard`), `pydantic` v2 config and result contracts, `mypy`-clean annotations, and `ruff` linting/formatting.
5. **Reproducible Evidence:** Every metric surfaced in `README.md` and reports is generated directly by executed `statguard` CLI runs and benchmark suites persisted under `reports/`.

---

## 2. Target Repository Architecture & Module Dependency Graph

```text
statguard/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Runs ruff, mypy, and fast pytest suite on push/PR
├── configs/
│   ├── retailrocket_cupac.yaml     # Experiment config: variance reduction + mSPRT
│   ├── ratio_metric_ctr.yaml       # Experiment config: Delta Method clustered CTR
│   └── hte_segment_audit.yaml      # Experiment config: HTE + FDR + DR-Learner
├── data/
│   ├── raw/                        # Git-ignored (holds optional Retailrocket/Criteo CSVs)
│   └── processed/                  # Git-ignored (DuckDB-generated Parquet panels)
├── reports/                        # Generated benchmark JSONs, executive MD reports & charts
├── src/
│   └── statguard/
│       ├── __init__.py
│       ├── schemas.py              # Pydantic v2 models for configs, results & decisions
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loader.py           # DuckDB ETL for Retailrocket/Criteo -> pre/post Parquet panels
│       │   └── dgp.py              # Calibrated synthetic DGP (heavy-tail, SRM, novelty, HTE, ratio)
│       ├── core/
│       │   ├── __init__.py
│       │   ├── assignment.py       # Salted SHA-256 bucketing & analytical/bootstrap power planner
│       │   ├── diagnostics.py      # Chi-square SRM, sequential SRM, SMD balance, winsorization
│       │   ├── variance.py         # Pooled-theta CUPED, K-fold cross-fitted CUPAC, Delta Method
│       │   ├── sequential.py       # Johari mSPRT (always-valid p/CI) & Lan-DeMets GST (OBF/Pocock)
│       │   ├── novelty.py          # Exposure-day cohort tracking & exponential decay curve fit
│       │   ├── hte.py              # BH-FDR / Holm-Bonferroni slicing + DR-Learner CATE & BLP test
│       │   └── decision.py         # Non-inferiority guardrails & automated Ship/Hold/Kill engine
│       ├── simulation/
│       │   ├── __init__.py
│       │   └── benchmarks.py       # 10,000-run Monte Carlo validation & benchmark report generator
│       └── cli.py                  # Typer CLI: `statguard run`, `statguard benchmark`, `statguard prepare-data`
├── app/
│   └── dashboard.py                # Multi-tab Streamlit + Plotly experimentation decision console
├── tests/
│   ├── test_data_and_assignment.py
│   ├── test_diagnostics.py
│   ├── test_variance.py
│   ├── test_sequential.py
│   ├── test_novelty_hte_decision.py
│   └── test_cli_integration.py
├── implementation.md               # Phase 0 architecture blueprint
├── .gitignore
├── LICENSE                         # Standard MIT License
├── pyproject.toml
└── README.md
```

### Module Dependency Flow

```mermaid
flowchart TD
    schemas["schemas.py (Pydantic v2 Contracts)"]
    assign["core/assignment.py"]
    diag["core/diagnostics.py"]
    var["core/variance.py"]
    seq["core/sequential.py"]
    nov["core/novelty.py"]
    hte["core/hte.py"]
    dec["core/decision.py"]
    loader["data/loader.py (DuckDB ETL)"]
    dgp["data/dgp.py (Calibrated DGP)"]
    bench["simulation/benchmarks.py"]
    cli["cli.py (Typer CLI)"]
    dash["app/dashboard.py (Streamlit + Plotly)"]

    schemas --> assign
    schemas --> diag
    schemas --> var
    schemas --> seq
    schemas --> nov
    schemas --> hte
    schemas --> dec
    schemas --> loader
    schemas --> dgp

    assign --> loader
    assign --> dgp
    diag --> dec
    var --> seq
    var --> dec
    seq --> dec
    nov --> dec
    hte --> dec

    dgp --> bench
    diag --> bench
    var --> bench
    seq --> bench
    hte --> bench

    loader --> cli
    dgp --> cli
    dec --> cli
    bench --> cli
    dec --> dash
    dgp --> dash
```

---

## 3. Tech Stack, Environment & Packaging

### Package Dependencies (`pyproject.toml`)
- **Build backend:** `hatchling` (PEP 621 `src`-layout, package `statguard`, console script `statguard = "statguard.cli:app"`).
- **Python constraint:** `requires-python = ">=3.11"`.
- **Core runtime dependencies:**
  - Data & Compute: `duckdb>=1.1`, `pandas>=2.2`, `pyarrow>=17.0`, `numpy>=1.26`, `scipy>=1.13`, `joblib>=1.4`
  - Statistical & Causal ML: `lightgbm>=4.5`, `scikit-learn>=1.5`, `statsmodels>=0.14`
  - CLI & Config: `typer>=0.12`, `pydantic>=2.8`, `pyyaml>=6.0`, `rich>=13.7`
  - Visualization & UI: `streamlit>=1.40`, `plotly>=5.24` (plus `kaleido` optional/fallback to matplotlib/plotly image export if headless Chrome/kaleido constraint appears; we will ensure PNG chart generation works reliably in headless environments).
- **Optional extras:**
  - `[causal]`: `econml>=0.15` (kept optional so native C++ build constraints on Windows/Linux never break base installation; `core/hte.py` uses `econml.dr.DRLearner` when requested and available, with our cross-fitted `LightGBM`/`scikit-learn` DR-Learner as the native zero-build implementation).
  - `[dev]`: `pytest>=8.3`, `pytest-cov>=5.0`, `ruff>=0.6`, `mypy>=1.11`, `types-PyYAML`, `pandas-stubs`.

### Hygiene & Repo Constraints
- Root metadata files strictly limited to `.gitignore`, `.github/workflows/ci.yml`, `LICENSE` (MIT), `pyproject.toml`, `implementation.md`, and `README.md`.
- Zero copyright headers, author boilerplate, or license comment blocks inside `.py`, `.yaml`, or source files.
- `data/raw/*` and `data/processed/*` are git-ignored; `reports/` artifacts generated from real benchmark/CLI executions are committed as verifiable proof.

---

## 4. Data Contracts & Dual-Track Data Layer

### 4.1 Pydantic v2 Schemas (`src/statguard/schemas.py`)
All configs and statistical outputs are validated via `pydantic.BaseModel` (`model_config = ConfigDict(extra="forbid")` on configs to catch typos immediately):

1. **Configuration Models:**
   - `VariantAllocation`: `name: str`, `weight: float` (validated `0 < weight <= 1`, total sum = `1.0`).
   - `MetricSpec`: `name: str`, `column: str`, `metric_type: Literal["continuous", "proportion", "ratio"]`, `numerator_col: str | None`, `denominator_col: str | None`, `cuped_covariate: str | None`.
   - `GuardrailSpec`: `name: str`, `column: str`, `direction: Literal["higher_is_worse", "lower_is_worse"]`, `margin: float` (`> 0`), `alpha: float = 0.05`.
   - `VarianceReductionConfig`: `method: Literal["none", "cuped", "cupac_ridge", "cupac_lightgbm"]`, `covariate_cols: list[str]`, `n_folds: int = 5`, `random_state: int = 42`.
   - `SequentialConfig`: `method: Literal["msprt", "gst_obf", "gst_pocock", "fixed"]`, `alpha: float = 0.05`, `mixing_variance: float | None = None`, `planned_looks: int = 21`, `min_sample_per_arm: int = 30`, `use_variance_reduction: bool = True`.
   - `NoveltyConfig`: `enabled: bool = True`, `min_exposure_days: int = 7`, `stabilization_threshold_ratio: float = 0.15`, `alpha: float = 0.05`.
   - `HTEConfig`: `enabled: bool = True`, `segment_cols: list[str]`, `alpha: float = 0.05`, `use_dr_learner: bool = True`, `n_folds: int = 5`.
   - `ExperimentConfig`: `name`, `salt`, `data_path`, `daily_data_path`, `variants`, `primary_metric`, `guardrails`, `variance_reduction`, `sequential`, `novelty`, `hte`, `srm_alpha: float = 0.001`, `smd_threshold: float = 0.1`, `winsorize_quantiles: list[float] = [0.995, 0.99]`.

2. **Output / Result Models:**
   - `PowerPlanResult`: `required_total_n`, `control_n`, `treatment_n`, `mde_abs`, `mde_rel`, `cuped_adjusted_n`, `sample_savings_pct`, `bootstrap_power`, `bootstrap_power_ci`.
   - `SRMResult`: `observed_counts`, `expected_counts`, `chi2_stat`, `p_value`, `alpha`, `passed`, `sequential_trajectory: list[SequentialSRMPoint]`.
   - `BalanceCheckResult`: `covariate_smds: dict[str, float]`, `flagged_covariates: list[str]`, `max_abs_smd: float`, `passed: bool`.
   - `WinsorizationPoint` & `WinsorizationSensitivityResult`: raw vs capped `(0.995, 0.99)` ATE, SE, p-value, relative shift %, stability flag.
   - `VarianceReductionResult`: `method`, `raw_ate`, `raw_se`, `raw_ci`, `raw_p_value`, `adjusted_ate`, `adjusted_se`, `adjusted_ci`, `adjusted_p_value`, `theta`, `variance_reduction_pct`, `effective_sample_multiplier`, `estimated_days_saved_pct`, `fit_time_ms`.
   - `RatioMetricResult`: `control_ratio`, `treatment_ratio`, `diff`, `delta_se`, `delta_ci`, `delta_p_value`, `naive_se`, `naive_p_value`, `se_inflation_factor`.
   - `SequentialStep` & `SequentialResult`: day-by-day trajectory (`step`, `calendar_day`, `n_control`, `n_treatment`, `estimate`, `raw_se`, `naive_p_value`, `naive_ci_low`, `naive_ci_high`, `always_valid_p`, `cs_low`, `cs_high`, `gst_z_stat`, `gst_boundary`, `stopped`), overall `significant`, `first_crossing_day`, `final_ci`.
   - `NoveltyDayPoint` & `NoveltyResult`: per-exposure-day lift + SE, fitted parameters `(tau_inf, delta_0, decay_lambda)`, `half_life_days`, `delta_0_p_value`, `remaining_transient_ratio`, `novelty_detected`, `is_stabilized`.
   - `SubgroupEffect`, `BLPTestResult`, `HTEResult`: segment lifts with `p_raw`, `q_bh_fdr`, `p_holm`, DR-Learner segment CATE aggregates, and BLP `beta_ate`, `beta_het`, `het_se`, `het_p_value`.
   - `GuardrailResult` & `DecisionReport`: `decision: Literal["SHIP", "HOLD", "KILL", "INVALID_SRM"]`, `reasons`, `recommended_actions`, plus nested diagnostic, variance, sequential, novelty, and HTE summaries.

### 4.2 Standardized Panel Schemas (`data/processed/`)
Both `loader.py` and `dgp.py` produce identically structured Parquet datasets so all downstream engines run seamlessly on real logs or synthetic benchmarks:
- **`users.parquet` (1 row per randomized `user_id`):**
  - Identity & exposure: `user_id (str)`, `variant (str: control|treatment)`, `first_exposure_day (int32)`
  - Strictly Pre-Experiment Covariates: `pre_views (int64)`, `pre_carts (int64)`, `pre_transactions (int64)`, `pre_cart_rate (float64)`, `pre_unique_items (int64)`, `pre_active_days (int64)`, `pre_recency_days (float64)`, `pre_revenue_proxy (float64)`, `user_segment (str)`, `device_type (str)`, `noise_segment (str)`
  - Strictly Post-Experiment Outcomes: `post_views (int64)`, `post_clicks (int64)`, `post_sessions (int64)`, `post_carts (int64)`, `post_transactions (int64)`, `post_converted (int8)`, `post_revenue_proxy (float64)`, `post_latency_ms (float64)`, `post_bounce_rate (float64)`
- **`daily_exposure.parquet` (longitudinal user-day panel):**
  - `user_id (str)`, `variant (str)`, `calendar_day (int32)`, `first_exposure_day (int32)`, `exposure_day (int32)` (`calendar_day - first_exposure_day`), `daily_views (int64)`, `daily_clicks (int64)`, `daily_sessions (int64)`, `daily_carts (int64)`, `daily_transactions (int64)`, `daily_converted (int8)`, `daily_revenue (float64)`, `daily_latency_ms (float64)`

### 4.3 Real Dataset DuckDB ETL (`src/statguard/data/loader.py`)
1. **Retailrocket (`data/raw/events.csv`):**
   - DuckDB reads `(timestamp, visitorid, event, itemid, transactionid)` using `read_csv_auto`.
   - Computes global `[min_ts, max_ts]` and `split_ts = min_ts + pre_window_fraction * (max_ts - min_ts)` (default `0.5`).
   - **Pre-Window (`timestamp < split_ts`):** Aggregates per `visitorid` to compute `pre_views`, `pre_carts`, `pre_transactions`, `pre_cart_rate = pre_carts / GREATEST(pre_views, 1)`, `pre_unique_items`, `pre_active_days`, `pre_recency_days = (split_ts - MAX(timestamp)) / 86400000.0`, `pre_revenue_proxy = pre_transactions * 45.0 + pre_carts * 4.5 + pre_views * 0.25`. Derives `user_segment` (`"returning_buyer"` if `pre_transactions > 0`, `"returning_browser"` if `pre_views > 0`, else `"new_visitor"`).
   - **Experiment Window (`timestamp >= split_ts`):** Includes visitors active in pre-window and/or post-window (with `COALESCE(..., 0)` pre-features for new visitors, `pre_recency_days = -1.0` or imputed max window length for new users). Records `first_exposure_day` and per-day longitudinal rows (`calendar_day = FLOOR((timestamp - split_ts) / 86400000)`).
   - **Deterministic Assignment:** Applies `core.assignment.assign_variant(visitorid, salt)` so real logs undergo authentic A/A or replayed evaluation with deterministic orthogonal hash splits.
2. **Criteo Uplift (`data/raw/criteo-uplift*.csv` or `.parquet`):**
   - DuckDB samples up to `sample_rows` (default `100_000`) deterministically (`USING SAMPLE reservoir`), maps `f0..f11` to pre-experiment covariates, `treatment` (`0/1`) to `control/treatment`, and `conversion`/`visit`/`exposure` to post-outcomes, outputting `criteo_users.parquet` for CUPAC/HTE validation.

### 4.4 Calibrated Synthetic E-Commerce DGP (`src/statguard/data/dgp.py`)
Generates realistic zero-inflated, heavy-tailed multi-day panels via vectorized NumPy (`Generator(PCG64(seed))`):
- **Pre-period generation:** Latent user propensity $u_i \sim \mathcal{N}(0, 1)$, segment mixture (`returning_buyer` ~15%, `returning_browser` ~50%, `new_visitor` ~35%), `device_type` (`mobile` ~60%, `desktop` ~32%, `tablet` ~8%), orthogonal `noise_segment` (`seg_a..seg_d`, 25% each).
- **Pre-post correlation (`rho`):** Latent post-period propensity $z_i = \rho \, u_i + \sqrt{1 - \rho^2}\,\epsilon_i + \text{nonlinear}(X_{\text{pre}, i})$ (quadratic cart-rate interaction, segment-recency interaction) so CUPAC genuinely extracts nonlinear signal beyond single-feature linear CUPED.
- **Zero-inflated heavy-tailed metrics:**
  - Views/sessions: Negative Binomial (`nbinom`) conditional on $z_i$.
  - Clicks/CTR: Clustered Beta-Binomial model with intra-user latent click rate $p_i \sim \text{Beta}(\alpha_i, \beta_i)$ so user-level clicks correlate strongly across sessions (critical for Benchmark 3 Ratio Calibration!).
  - Revenue: Hurdle model (Bernoulli conversion $\times$ Log-Normal spend).
- **Deterministic Fault & Signal Injectors (`DGPConfig`):**
  - `ate_rel_lift` / `ate_abs_lift`: known true treatment effect $\tau$.
  - `srm_treatment_prob`: e.g. `0.508` (vs `0.5`) to inject subtle SRM.
  - `whale_rate` & `whale_multiplier`: inject extreme top `0.1%` spenders (`100x` spend).
  - `novelty_initial_delta` & `novelty_decay_lambda`: inject $\tau(d) = \tau_\infty + \delta_0 e^{-\lambda d}$ across exposure day $d$.
  - `hte_lifts`: segment-specific overrides (e.g. `{"returning_buyer": +0.08, "new_visitor": -0.04, "returning_browser": 0.0}` yielding $\approx 0\%$ global ATE).

---

## 5. Exact Statistical & Mathematical Specifications

### 5.1 Module A: Deterministic Assignment & Power Planner (`core/assignment.py`)
- **Salted SHA-256 Bucketing:**
  For user identifier `user_id` and experiment `salt`:
  $$b = \text{int.from\_bytes}(\text{SHA256}(\texttt{"\{salt\}:\{user\_id\}"})[:8],\; \text{"big"}) \bmod 10000 \in \{0, \dots, 9999\}$$
  Map $b$ against cumulative integer thresholds derived from variant weights $\sum w_j = 1$. Maximum modulo bias $< 10^4 / 2^{64} \approx 5.4 \times 10^{-16}$.
- **Analytical Power & MDE (Two-Sample Continuous & Proportion):**
  For treatment allocation share $r \in (0, 1)$, variance factor $v_{\text{alloc}} = \frac{1}{r} + \frac{1}{1-r}$:
  - Continuous total $N$ for absolute MDE $\Delta$:
    $$N_{\text{raw}} = \left\lceil \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 \, \sigma_0^2 \, \left(\frac{1}{r} + \frac{1}{1-r}\right)}{\Delta^2} \right\rceil$$
  - Proportion total $N$ ($p_1 = p_0 + \Delta$, $\bar{p} = (1-r)p_0 + r p_1$):
    $$N_{\text{raw}} = \left\lceil \frac{\left(z_{1-\alpha/2}\sqrt{\bar{p}(1-\bar{p})\left(\frac{1}{r}+\frac{1}{1-r}\right)} + z_{1-\beta}\sqrt{\frac{p_0(1-p_0)}{1-r} + \frac{p_1(1-p_1)}{r}}\right)^2}{\Delta^2} \right\rceil$$
  - **CUPED-Adjusted Sample Size:** $N_{\text{CUPED}} = \lceil N_{\text{raw}} (1 - \rho^2) \rceil$, $\text{MDE}_{\text{CUPED}} = \text{MDE}_{\text{raw}} \sqrt{1 - \rho^2}$.
- **Non-Parametric Bootstrap Power Estimator:**
  For heavy-tailed array $y_{\text{hist}}$, draw $B$ vectorized bootstrap replicates of size $(n_0, n_1)$ with additive/multiplicative lift $\Delta$ applied to treatment draws, run vectorized Welch $t$-tests (or CUPED-adjusted if $x_{\text{hist}}$ provided), and return empirical power $\hat{\pi} = \frac{1}{B}\sum \mathbb{I}(p_b < \alpha)$ with 95% Wilson CI.

### 5.2 Module B: Integrity Diagnostics (`core/diagnostics.py`)
1. **Fixed SRM (Pearson Chi-Square):**
   $$\chi^2 = \sum_{j=1}^k \frac{(O_j - E_j)^2}{E_j}, \quad p = 1 - F_{\chi^2_{k-1}}(\chi^2), \quad \text{pass} \iff p \ge \alpha_{\text{SRM}} \;(0.001)$$
2. **Sequential Always-Valid SRM (Dirichlet-Multinomial Mixture Martingale):**
   Under $H_0: \mathbf{p} = \mathbf{w}$ vs $H_1: \mathbf{p} \sim \text{Dirichlet}(\boldsymbol{\alpha})$ with $\boldsymbol{\alpha} = \kappa \mathbf{w}$ (default concentration $\kappa = 20.0$):
   At cumulative variant counts $\mathbf{n}_t = (n_{t,1}, \dots, n_{t,k})$ with $N_t = \sum_j n_{t,j}$:
   $$\ln M_t = \ln\Gamma(\kappa) - \ln\Gamma(\kappa + N_t) + \sum_{j=1}^k \left[ \ln\Gamma(\alpha_j + n_{t,j}) - \ln\Gamma(\alpha_j) - n_{t,j} \ln w_j \right]$$
   Because $\mathbb{E}_{H_0}[M_t \mid \mathcal{F}_{t-1}] = M_{t-1}$ ($M_0 = 1$), Ville's inequality guarantees $P_{H_0}(\exists t \ge 1: M_t \ge 1/\alpha_{\text{SRM}}) \le \alpha_{\text{SRM}}$, giving always-valid sequential p-value:
   $$p_t^{\text{av,SRM}} = \min\left(1.0,\; \min_{1 \le s \le t} \exp(-\ln M_s)\right)$$
3. **Covariate Balance (`SMD`):**
   $$\text{SMD}_j = \frac{\bar{X}_{j,1} - \bar{X}_{j,0}}{\sqrt{(s_{j,1}^2 + s_{j,0}^2)/2}}, \quad \text{flag if } |\text{SMD}_j| > 0.1$$
4. **Winsorization Sensitivity:**
   Compute pooled upper quantiles $q_{0.995}, q_{0.990}$ across combined control + treatment (preserving randomization symmetry), cap observations at `np.minimum(y, q)`, recompute Welch inference, and report ATE/SE shift percentages.

### 5.3 Module C: Variance Reduction & Ratio Metrics (`core/variance.py`)
1. **Pooled-Theta CUPED (Deng et al., 2013):**
   Compute $\hat{\theta}$ strictly on the **pooled** control + treatment sample to ensure unbiasedness and avoid regression-to-mean bias:
   $$\hat{\theta} = \frac{\widehat{\text{Cov}}(Y_{\text{pool}}, X_{\text{pool}})}{\widehat{\text{Var}}(X_{\text{pool}})}, \quad Y_i^{\text{CUPED}} = Y_i - \hat{\theta}\,(X_i - \bar{X}_{\text{pool}})$$
   Evaluate difference in means $\hat{\Delta}_{\text{CUPED}} = \bar{Y}_1^{\text{CUPED}} - \bar{Y}_0^{\text{CUPED}}$ via Welch $t$-test; report variance reduction $\text{VR} = 1 - \frac{\text{SE}_{\text{CUPED}}^2}{\text{SE}_{\text{raw}}^2}$ and effective sample multiplier $\frac{1}{1 - \text{VR}}$.
2. **K-Fold Cross-Fitted CUPAC (Ridge & LightGBM):**
   - Strictly restrict input matrix $X_{\text{pre}}$ to pre-experiment columns.
   - Partition into $K$ folds stratified by variant $T$ (default $K=5$).
   - For fold $k$: fit $\hat{f}_k(X_{\text{pre}})$ to predict $Y$ on training folds $(-k)$ **without $T$ as a feature**; predict $\hat{Y}_{\text{oof}}^{(k)} = \hat{f}_k(X_{\text{pre}}^{(k)})$ on held-out fold $k$.
   - Apply pooled-theta CUPED using $Z = \hat{Y}_{\text{oof}}$:
     $$\hat{\theta}_{\text{oof}} = \frac{\widehat{\text{Cov}}(Y, \hat{Y}_{\text{oof}})}{\widehat{\text{Var}}(\hat{Y}_{\text{oof}})}, \quad Y_i^{\text{CUPAC}} = Y_i - \hat{\theta}_{\text{oof}}\,(\hat{Y}_{\text{oof},i} - \bar{\hat{Y}}_{\text{oof}})$$
   - Supports `"ridge"` (`StandardScaler` + `RidgeCV`) and `"lightgbm"` (`LGBMRegressor` with regularized shallow trees `max_depth=4, num_leaves=15, min_child_samples=50`).
3. **Multivariate Delta Method (Clustered Ratio Metrics):**
   For user-level numerator $Y_i$ and denominator $X_i$ in arm $a \in \{0, 1\}$, $R_a = \bar{Y}_a / \bar{X}_a$:
   $$\widehat{\text{Var}}(R_a) = \frac{1}{n_a} \left[ \frac{s_{Y,a}^2}{\bar{X}_a^2} - \frac{2 \bar{Y}_a \, \widehat{\text{Cov}}_a(Y, X)}{\bar{X}_a^3} + \frac{\bar{Y}_a^2 \, s_{X,a}^2}{\bar{X}_a^4} \right]$$
   Two-sample inference:
   $$\hat{\Delta}_R = R_1 - R_0, \quad \text{SE}(\hat{\Delta}_R) = \sqrt{\widehat{\text{Var}}(R_1) + \widehat{\text{Var}}(R_0)}, \quad z = \frac{\hat{\Delta}_R}{\text{SE}(\hat{\Delta}_R)}$$
   Also computes the naive event-level binomial z-test SE for direct inflation comparison.

### 5.4 Module D: Peek-Safe Sequential Inference (`core/sequential.py`)
1. **Johari mSPRT (Continuous Peeking):**
   At sequential step $t$ (with burn-in guard $n_{0,t}, n_{1,t} \ge n_{\min}$), let $\hat{D}_t = \bar{Y}_{1,t} - \bar{Y}_{0,t}$ and $v_t = \frac{s_{0,t}^2}{n_{0,t}} + \frac{s_{1,t}^2}{n_{1,t}}$ (equivalent to $\sigma^2 / n_{\text{eff}}$). With normal-mixture prior variance $\tau^2$:
   $$\Lambda_t = \sqrt{\frac{v_t}{v_t + \tau^2}} \exp\left(\frac{\tau^2 \hat{D}_t^2}{2 v_t (v_t + \tau^2)}\right)$$
   - **Always-Valid p-value:** $p_t^{\text{av}} = \min\left(1.0,\; \min_{1 \le s \le t} \frac{1}{\Lambda_s}\right)$ (computed safely in log-space when $\Lambda_t$ is large).
   - **Anytime-Valid $(1-\alpha)$ Confidence Sequence:**
     $$w_t = \sqrt{\frac{v_t(v_t + \tau^2)}{\tau^2}\left[\ln\left(\frac{v_t + \tau^2}{v_t}\right) - 2\ln\alpha\right]}$$
     With running-intersection tightening $L_t = \max_{s \le t}(\hat{D}_s - w_s)$ and $U_t = \min_{s \le t}(\hat{D}_s + w_s)$ so $0 \notin [L_t, U_t] \iff p_t^{\text{av}} \le \alpha$.
   - **CUPED/CUPAC + mSPRT Integration:** Applies mSPRT directly to variance-reduced outcomes $Y^{\text{adj}}$, estimating pooled $\hat{\theta}_t$ sequentially (no future look leakage) or via fixed pre-calibrated $\theta$ to achieve simultaneous variance reduction and peek-safety.
2. **Lan-DeMets Group Sequential Testing (GST):**
   - Alpha-spending functions over information fraction $t \in (0, 1]$:
     - **O'Brien-Fleming:** $\alpha_{\text{OBF}}(t) = 2 - 2\Phi\left(\frac{z_{1-\alpha/2}}{\sqrt{t}}\right)$
     - **Pocock:** $\alpha_{\text{Pocock}}(t) = \alpha \ln\left(1 + (e - 1)t\right)$
   - **Exact Recursive Brownian Integration Solver:**
     Incremental alpha spent at look $k$ is $\pi_k = \alpha^*(t_k) - \alpha^*(t_{k-1})$. Using independent increments $Z_k \mid Z_{k-1}=u \sim \mathcal{N}\left(u\sqrt{t_{k-1}/t_k},\; (t_k - t_{k-1})/t_k\right)$, track the continuation sub-density $f_{k-1}(u)$ on a high-precision quadrature grid over $[-c_{k-1}, c_{k-1}]$ and solve for exact critical boundary $c_k$ via `scipy.optimize.brentq` so cumulative exit probability equals $\alpha$ accurately.

### 5.5 Module E: Time-Dynamics & Novelty Decay (`core/novelty.py`)
- Aligns longitudinal daily records by **exposure day** $d = \text{calendar\_day} - \text{first\_exposure\_day} \ge 0$ (separate from calendar date).
- Computes per-exposure-day lift $\hat{\tau}_d$ and standard error $\text{SE}_d$.
- Fits exponential decay model weighted by $\text{SE}_d$:
  $$\tau(d) = \tau_\infty + \delta_0 \exp(-\lambda d), \quad \lambda \in [10^{-3}, 5.0]$$
  via `scipy.optimize.curve_fit` (with bounded nonlinear search and weighted linear fallback if curve fit does not converge or $D < 4$).
- Computes half-life $t_{1/2} = \ln(2)/\hat{\lambda}$, Wald test for $H_0: \delta_0 = 0$, early-vs-late lift difference test, and remaining transient ratio at experiment end:
  $$\text{transient\_ratio} = \frac{|\hat{\delta}_0 e^{-\hat{\lambda} d_{\max}}|}{\max(|\hat{\tau}_\infty|, \text{SE}_\infty)}$$
  Flags `is_stabilized = False` when novelty/primacy is statistically active and transient effect has not decayed below threshold.

### 5.6 Module F: Guarded HTE & Causal Segment Discovery (`core/hte.py`)
1. **Multiplicity-Controlled Subgroup Slicing:**
   Computes segment lift $\hat{\tau}_m$, SE, CI, and raw Welch $p_m$ across all configured slices $m = 1 \dots M$, plus:
   - **Benjamini-Hochberg (BH-FDR):** $q_{(m)} = \min_{k \ge m} \min\left(1, \frac{M}{k} p_{(k)}\right)$
   - **Holm-Bonferroni (FWER):** $p_{(m)}^{\text{Holm}} = \max_{k \le m} \min\left(1, (M - k + 1) p_{(k)}\right)$
2. **Cross-Fitted DR-Learner & Chernozhukov BLP Omnibus Test:**
   - Fits K-fold cross-fitted outcome nuisances $\hat{\mu}_0^{(-k)}(X), \hat{\mu}_1^{(-k)}(X)$ and propensity $\hat{e}^{(-k)}(X)$ (clipped to $[0.02, 0.98]$), forming AIPW pseudo-outcomes:
     $$\psi_i = \hat{\mu}_1^{(-k)}(X_i) - \hat{\mu}_0^{(-k)}(X_i) + \frac{T_i (Y_i - \hat{\mu}_1^{(-k)}(X_i))}{\hat{e}^{(-k)}(X_i)} - \frac{(1 - T_i)(Y_i - \hat{\mu}_0^{(-k)}(X_i))}{1 - \hat{e}^{(-k)}(X_i)}$$
   - Regresses $\psi_i$ out-of-fold onto $X_i$ (using regularized `LGBMRegressor` or optional `econml.dr.DRLearner`) to obtain leak-free out-of-fold CATE predictions $\hat{S}(X_i)$.
   - Runs **Chernozhukov et al. (2018) Best Linear Predictor (BLP)** OLS regression with `HC3` robust SEs:
     $$Y_i - \hat{m}(X_i) = \beta_1 (T_i - \hat{e}(X_i)) + \beta_2 (T_i - \hat{e}(X_i))(\hat{S}(X_i) - \bar{S}) + \varepsilon_i$$
     Testing $H_0: \beta_2 = 0$ verifies whether detected heterogeneity is statistically real or ML overfitting noise.

### 5.7 Module G: Guardrails & Automated Decision Engine (`core/decision.py`)
- **Non-Inferiority Guardrails:**
  - `lower_is_worse`: passes iff one-sided lower bound $\hat{\Delta}_g - z_{1-\alpha}\text{SE}_g > -\text{margin}$.
  - `higher_is_worse`: passes iff one-sided upper bound $\hat{\Delta}_g + z_{1-\alpha}\text{SE}_g < +\text{margin}$.
- **Deterministic Decision Rules:**
  1. `INVALID_SRM` if fixed SRM $p < \alpha_{\text{SRM}}$ OR sequential SRM $p^{\text{av}} < \alpha_{\text{SRM}}$.
  2. `KILL` if any guardrail violates non-inferiority OR primary sequential CI is strictly negative (`ci_upper < 0`).
  3. `HOLD` if novelty decay is still active (`not is_stabilized`) OR primary sequential CI spans zero (`ci_lower <= 0 <= ci_upper`).
  4. `SHIP` if SRM passes, all guardrails pass, novelty stabilized, and primary sequential CI is strictly positive (`ci_lower > 0`).

---

## 6. Configuration & CLI Specification (`configs/`, `cli.py`)

### YAML Config Presets
1. `configs/retailrocket_cupac.yaml` — Primary conversion/revenue readout using 5-fold LightGBM CUPAC + mSPRT + novelty + latency/views guardrails.
2. `configs/ratio_metric_ctr.yaml` — Clustered click/session CTR evaluation using Multivariate Delta Method + SRM/balance diagnostics.
3. `configs/hte_segment_audit.yaml` — Segment HTE audit across `user_segment`, `device_type`, and `noise_segment` with BH-FDR, Holm-Bonferroni, DR-Learner, and BLP test.

### Typer CLI Commands (`statguard`)
- `statguard prepare-data [--raw-dir data/raw] [--out-dir data/processed] [--n-users 100000] [--n-days 21] [--force-synthetic]`
  Ingests Retailrocket `events.csv` (and optional Criteo Uplift) via DuckDB if present; otherwise generates a 100,000-user, 21-day calibrated Parquet dataset and prints instructions for dropping in Retailrocket logs.
- `statguard run --config configs/<name>.yaml --output reports/`
  Executes the end-to-end statistical & causal audit pipeline and outputs `<exp_name>_report.json` + executive `<exp_name>_report.md`.
- `statguard benchmark [--n-sims 10000 | --fast] [--output reports/benchmarks/]`
  Executes all 5 Monte Carlo & causal validation benchmarks, exporting `benchmark_summary.json`, `benchmark_report.md`, and high-resolution charts.

---

## 7. Five Mandatory Validation Benchmarks (`simulation/benchmarks.py`)

| # | Benchmark | Simulation Setup | Verified Claim & Output Metric |
|---|-----------|------------------|--------------------------------|
| 1 | **Peeking False-Positive Audit** | `n_sims` A/A runs (10,000 full, 1,000 fast), 21 daily peeks ($N=4,200$) | Naive daily t-test FPR inflates to ~25–30%; mSPRT, OBF GST, and Pocock GST keep empirical FPR $\le 5.0\%$ |
| 2 | **CUPED vs. Cross-Fitted CUPAC** | Multi-feature nonlinear DGP ($N=20,000$) + `n_sims` A/A FPR audit | Quantifies variance drop (%), SE reduction (%), sample/days saved, runtime (ms), and calibrated ~5% A/A FPR (zero ML leakage) |
| 3 | **Ratio Metric Calibration** | `n_sims` A/A runs of clustered user-session CTR with intra-user correlation | Naive event-level z-test inflates Type I error well above 5%; Multivariate Delta Method restores ~5% calibration |
| 4 | **Fault-Injection Integrity Audit** | `50.8%/49.2%` SRM over 21 days + `0.1%` (`100x`) whale outlier | Sequential SRM catches skew early while keeping clean A/A false-alarm rate $\le 0.1\%$; 99.5%/99.0% winsorization isolates whale bias |
| 5 | **HTE Recovery Under Zero Global ATE** | `+8%` on `returning_buyer`, `-4%` on `new_visitor`, `0%` on `returning_browser` & noise segments | Global ATE misses effect; naive slicing triggers false positives on noise segments; BH-FDR + DR-Learner + BLP recovers true lifts ($p_{\text{BLP}} < 0.001$) |

---

## 8. Interactive Decision Console (`app/dashboard.py`)

Built with **Streamlit + Plotly** (following the `developing-with-streamlit` bundled reference docs during Phase 6):
- **Sidebar Controls:** Load preset YAML config or processed Parquet panel; interactive scenario simulator (`n_users`, `ate_lift`, `srm_skew`, `whale_rate`, `novelty_delta`, `hte_mode`) with live re-run button.
- **5 Analytical Tabs:**
  1. **Experiment Health & SRM Monitor:** Decision status banner (`SHIP`/`HOLD`/`KILL`/`INVALID_SRM`), traffic split gauge, cumulative sequential SRM curve, covariate SMD balance dot plot, winsorization sensitivity table.
  2. **Sequential Readout Trajectory:** Day-by-day mSPRT anytime-valid confidence sequence & OBF boundaries vs. naive fixed-horizon CI, highlighting false-peeking crossings.
  3. **Variance Reduction Lab:** Side-by-side Raw vs. CUPED vs. CUPAC (Ridge/LightGBM) forest/bar comparison (point estimate, CI width, variance reduction %, days saved) + Delta Method vs. naive ratio SE diagnostic.
  4. **Novelty & Cohort Decay:** Exposure-day cohort lift trajectory with fitted exponential decay asymptote ($\tau_\infty$) and half-life stability readout.
  5. **Subgroup & HTE Explorer:** Subgroup forest plot toggling raw vs. BH-FDR / Holm-Bonferroni significance + DR-Learner CATE uplift distribution and BLP omnibus heterogeneity readout.

---

## 9. Testing & CI Strategy

### Test Suite (`tests/`)
- `tests/test_data_and_assignment.py`: Deterministic SHA-256 bucketing uniformity (`chi2` test), salt orthogonality across concurrent experiments, analytical & CUPED power formulas, bootstrap power monotonicity, DuckDB temporal leakage isolation (pre vs post split), DGP schema & injector checks.
- `tests/test_diagnostics.py`: Fixed SRM detection & calibration, sequential SRM martingale Ville's bound check & 50.8%/49.2% detection, SMD flagging on imbalanced data, winsorization recovery under whale outliers.
- `tests/test_variance.py`: CUPED unbiasedness & exact theta identity (`Cov(Y,X)/Var(X)`), 5-fold cross-fitted CUPAC (Ridge & LightGBM) zero-leakage A/A FPR test, Delta Method analytical vs bootstrap variance equivalence & clustered ratio calibration.
- `tests/test_sequential.py`: mSPRT anytime-valid p-value monotonicity & consistency with CI exclusion, CUPED+mSPRT variance reduction, Lan-DeMets OBF/Pocock exact recursive boundary cumulative Type I error validation (numerical integration + Monte Carlo).
- `tests/test_novelty_hte_decision.py`: Exponential novelty decay parameter recovery, BH-FDR / Holm-Bonferroni mathematical correctness, DR-Learner + BLP null vs true HTE separation, non-inferiority guardrails & all 4 decision states (`SHIP`, `HOLD`, `KILL`, `INVALID_SRM`).
- `tests/test_cli_integration.py`: End-to-end `statguard prepare-data`, `statguard run` across all 3 YAML configs, and `statguard benchmark --fast` verifying JSON + Markdown artifact generation.

### CI Pipeline (`.github/workflows/ci.yml`)
Triggered on `push` and `pull_request` to `main`:
1. Install Python 3.11 and package with `[dev]`.
2. `ruff check src tests app` and `ruff format --check src tests app`.
3. `mypy src/statguard`.
4. `pytest --cov=statguard --cov-report=term-missing` (running fast tests in < 60s).

---

## 10. Phase-by-Phase Execution Roadmap

| Phase | Scope & Deliverables | Verification Exit Gate |
|-------|----------------------|----------------------|
| **Phase 0** | Architecture Blueprint (`implementation.md`) | User review & explicit approval |
| **Phase 1** | Repo scaffolding (`pyproject.toml`, `.gitignore`, `LICENSE`, `.github/workflows/ci.yml`), `schemas.py`, DuckDB ETL (`data/loader.py`), Calibrated DGP (`data/dgp.py`), initial data tests | `ruff`, `mypy`, `pytest tests/test_data_and_assignment.py` |
| **Phase 2** | Assignment & Power Planner (`core/assignment.py`), Diagnostics (`core/diagnostics.py`), Delta Method (`core/variance.py`) + statistical calibration tests | `ruff`, `mypy`, `pytest` on assignment, diagnostics & Delta Method |
| **Phase 3** | Variance Reduction Engine: pooled-theta CUPED & K-fold cross-fitted CUPAC (`core/variance.py`) + zero-leakage A/A tests | `ruff`, `mypy`, `pytest tests/test_variance.py` |
| **Phase 4** | Sequential Engine (`core/sequential.py`: mSPRT + Lan-DeMets GST) + Benchmarks 1–4 (`simulation/benchmarks.py`) + initial benchmark artifacts in `reports/benchmarks/` | `ruff`, `mypy`, `pytest tests/test_sequential.py` + benchmark verification |
| **Phase 5** | Novelty (`core/novelty.py`), HTE + DR-Learner + BLP (`core/hte.py`), Decision Engine (`core/decision.py`), YAML `configs/*.yaml`, Typer `cli.py`, Benchmark 5, end-to-end CLI tests | `ruff`, `mypy`, `pytest` full suite + `statguard run` across all configs |
| **Phase 6** | Streamlit 5-tab Console (`app/dashboard.py`), full 10,000-sim benchmark execution, publication charts, executive `README.md`, full CI parity check | `ruff`, `mypy`, `pytest --cov`, Streamlit smoke launch, full benchmark report verification |
