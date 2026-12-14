# StatGuard

**Sequential A/B Testing, Variance Reduction, and Causal Diagnostics Platform**

StatGuard is a modular Python experimentation platform engineered to the statistical and software standards of modern internal experimentation systems. It combines deterministic traffic assignment, automated Sample Ratio Mismatch (SRM) and covariate balance auditing, zero-leakage variance reduction (CUPED & K-fold cross-fitted CUPAC), clustered ratio-metric inference (Multivariate Delta Method), anytime-valid sequential testing (Johari mSPRT & Lan-DeMets Group Sequential Testing), exposure-cohort novelty decay modeling, and multiplicity-controlled Heterogeneous Treatment Effect (HTE) discovery inside a Pydantic-validated CLI and interactive Streamlit + Plotly decision console.

---

## System Architecture

```mermaid
flowchart LR
    RAW["Raw Logs (Retailrocket / Criteo CSV)<br/>or Calibrated Synthetic DGP"] --> ETL["DuckDB ETL & Panel Builder<br/>(Strict Pre / Post Split)"]
    CFG["Experiment YAML Config<br/>(Pydantic v2 Validation)"] --> CLI["Typer CLI / Core Engine"]
    ETL --> CLI
    CLI --> DIAG["Integrity Diagnostics<br/>Fixed & Sequential SRM, SMD, Winsorization"]
    DIAG --> VAR["Variance Reduction & Ratio Inference<br/>Pooled CUPED, Cross-Fitted CUPAC, Delta Method"]
    VAR --> SEQ["Sequential Inference<br/>Johari mSPRT & Lan-DeMets GST (OBF / Pocock)"]
    SEQ --> CAUSAL["Time-Dynamics & Causal HTE<br/>Exponential Novelty Decay, BH-FDR, Holm, DR-Learner + BLP"]
    CAUSAL --> DEC["Decision Engine<br/>Non-Inferiority Guardrails -> SHIP / HOLD / KILL / INVALID_SRM"]
    DEC --> OUT["JSON & Executive MD Reports<br/>+ 5-Tab Streamlit & Plotly Console"]
```

---

## Statistical Methodology

| Capability | Module | Key Formulation & Guarantees |
| :--- | :--- | :--- |
| **Deterministic Bucketing & Power** | `core/assignment.py` | Salted `SHA-256` hashing into `[0, 10000)` buckets; analytical, non-parametric bootstrap, and CUPED-adjusted `(1 - rho^2)` MDE & sample-size planning. |
| **Integrity & Fault Diagnostics** | `core/diagnostics.py` | Fixed Chi-Square SRM (`alpha = 0.001`), anytime-valid sequential SRM across daily cumulative counts, pre-experiment Standardized Mean Difference (`\|SMD\| > 0.1` alerts), and pooled `99.5th` / `99.0th` winsorization sensitivity. |
| **Variance Reduction** | `core/variance.py` | Pooled-sample `theta = Cov(Y, X) / Var(X)` CUPED (`Y_cuped = Y - theta * (X - mean(X))`) and strict K-fold (`K=5`) out-of-fold cross-fitted CUPAC (`Ridge` and `LightGBM`) to prevent ML overfitting leakage. |
| **Clustered Ratio Inference** | `core/variance.py` | Multivariate Delta Method on user-level totals (`Var(R) ≈ (1/N) * [Var(Y)/mean(X)^2 - 2*mean(Y)*Cov(Y,X)/mean(X)^3 + mean(Y)^2*Var(X)/mean(X)^4]`), eliminating intra-user correlation bias. |
| **Peek-Safe Sequential Testing** | `core/sequential.py` | Johari normal-mixture SPRT (`p_t^av = min(p_{t-1}^av, 1 / Lambda_t)`) with anytime-valid confidence sequences (including CUPED/CUPAC residuals), plus Lan-DeMets O'Brien-Fleming and Pocock recursive boundary solvers. |
| **Novelty Decay Modeling** | `core/novelty.py` | Exposure-day cohort tracking with bounded nonlinear fit `tau(d) = tau_inf + delta_0 * exp(-lambda * d)` to separate transient novelty spikes from steady-state lift. |
| **Guarded HTE Discovery** | `core/hte.py` | Subgroup slicing with Benjamini-Hochberg (`q_BH`) and Holm-Bonferroni (`p_Holm`) multiplicity control, paired with cross-fitted DR-Learner CATE estimation and a Chernozhukov Best Linear Predictor (BLP) omnibus test. |
| **Automated Ship Policy** | `core/decision.py` | One-sided non-inferiority guardrail checks combined with SRM, sequential primary bounds, and novelty stability into deterministic `SHIP`, `HOLD`, `KILL`, or `INVALID_SRM` verdicts. |

---

## Executed Validation Benchmarks (`n_sims = 10,000`)

All metrics below are taken directly from running `statguard benchmark --n-sims 10000 --output reports/benchmarks` (`seed=42`, runtime `142.27s`), persisted in [`reports/benchmarks/benchmark_report.md`](reports/benchmarks/benchmark_report.md) and [`reports/benchmarks/benchmark_summary.json`](reports/benchmarks/benchmark_summary.json).

### 1. Peeking False-Positive Audit (21 Daily Looks)

| Method | Empirical A/A FPR | H1 Power | Mean Stop Day (H1) |
| :--- | :---: | :---: | :---: |
| Naive Daily Welch t-test | `25.57%` | — | — |
| Johari mSPRT (Anytime-Valid) | `1.34%` | `97.64%` | `8.60` |
| Lan-DeMets O'Brien-Fleming GST | `4.70%` | `99.72%` | `9.50` |
| Lan-DeMets Pocock GST | `4.75%` | `99.32%` | `7.02` |

![Peeking False-Positive Audit](reports/benchmarks/benchmark_1_peeking_fpr.png)

### 2. CUPED vs. K-Fold Cross-Fitted CUPAC Variance Reduction (`N = 20,000`)

| Estimator | SE | 95% CI Width | Variance Reduction | Sample Multiplier | Fit Time | Zero-Leakage A/A FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Welch | `0.5063` | `1.9848` | `0.00%` | `1.00x` | `0.4 ms` | — |
| Linear CUPED | `0.4651` | `1.8232` | `15.62%` | `1.19x` | `1.0 ms` | `5.21%` (`n=10,000`) |
| CUPAC (Ridge 5-Fold) | `0.4393` | `1.7223` | `24.70%` | `1.33x` | `402.5 ms` | `5.50%` (`n=2,000`) |
| CUPAC (LightGBM 5-Fold) | `0.4320` | `1.6936` | `27.19%` | `1.37x` | `958.4 ms` | `6.00%` (`n=250`) |

![CUPED vs Cross-Fitted CUPAC](reports/benchmarks/benchmark_2_variance_reduction.png)

### 3. Ratio Metric Calibration (Clustered User-Session CTR)

| Estimator | Empirical A/A FPR | Mean SE | SE Inflation Factor |
| :--- | :---: | :---: | :---: |
| Naive Event-Level Z-Test | `54.59%` | `0.00394` | `1.00x` |
| Multivariate Delta Method | `5.14%` | `0.01277` | `3.24x` |

![Ratio Metric Calibration](reports/benchmarks/benchmark_3_ratio_calibration.png)

### 4. Fault-Injection Integrity Audit (SRM & Whale Outliers)

- **Subtle SRM (`50.8% / 49.2%`, `alpha = 0.001`):** Sequential SRM detects the split skew in `78.83%` of runs (median detection day `13.0`), while maintaining a `0.030%` false-alarm rate on clean 50/50 runs (compared to `0.840%` under naive unadjusted daily Chi-Square peeking).
- **Whale Outlier Winsorization:** Raw ATE `5.3945` (`SE 2.0289`, `p = 0.007852`) stabilizes to `0.3792` (`SE 0.4584`, `p = 0.408`, `77.41%` SE reduction) at `p99.5` and `0.3521` (`SE 0.4338`, `p = 0.417`, `78.62%` SE reduction) at `p99.0`.

![Fault-Injection Integrity Audit](reports/benchmarks/benchmark_4_fault_audit.png)

### 5. Guarded HTE Recovery Under Zero Global ATE (`N = 40,000`)

- **Global ATE:** `0.322pp` (`p = 0.4309`) — global hypothesis testing misses opposing segment effects.
- **Omnibus Heterogeneity (Chernozhukov BLP via `native_crossfit_lgbm_dr`):** `beta_het = 0.6219`, `het_p_value = 2.1310e-08` (`heterogeneity_detected = True`).
- **Null Noise-Slicing FWER (`10,000` runs, `M = 10` slices):** Naive raw slicing FWER inflates to `39.67%`, whereas `BH-FDR` controls FWER at `4.74%` and `Holm-Bonferroni` at `4.59%`.
- **Recovered Segments:** `returning_buyer` (`ATE = 0.0777`, `p_raw = 1.131e-09`, `q_BH = 1.131e-08`, `DR CATE = 0.0670`) and `new_visitor` (`ATE = -0.0265`, `p_raw = 5.657e-08`, `q_BH = 2.828e-07`, `DR CATE = -0.0212`); all `returning_browser`, `device_type`, and `noise_segment` slices are cleanly suppressed (`q_BH >= 0.6027`, `p_Holm = 1`).

![Guarded HTE Recovery](reports/benchmarks/benchmark_5_hte_recovery.png)

### Sample Experiment Audit Readouts (`100,000` Users, `512,280` Daily Rows)

- **Variance Reduction & mSPRT (`configs/retailrocket_cupac.yaml` -> [`reports/retailrocket_cupac_report.md`](reports/retailrocket_cupac_report.md)):** Verdict `HOLD`, Fixed SRM `p = 0.1041`, `max_abs_smd = 0.0089`, `cupac_lightgbm` achieves `29.88%` variance reduction (`1.43x` sample multiplier; Raw SE `0.30882` -> Adjusted SE `0.25860`), `mSPRT p = 0.3143`.
- **Clustered CTR (`configs/ratio_metric_ctr.yaml` -> [`reports/ratio_metric_ctr_report.md`](reports/ratio_metric_ctr_report.md)):** Verdict `HOLD`, Control CTR `0.10014` vs. Treatment CTR `0.10149`, Delta Method SE `0.00206` (`p = 0.5138`, `4.06x` naive SE `0.00051` which falsely yielded `p = 0.008098`), O'Brien-Fleming GST `p = 0.5138`.
- **HTE & Causal Discovery (`configs/hte_segment_audit.yaml` -> [`reports/hte_segment_audit_report.md`](reports/hte_segment_audit_report.md)):** Verdict `KILL`, `cupac_ridge` achieves `11.41%` variance reduction (`1.13x` multiplier), `mSPRT p = 0.02718` (`CI = [-0.00989, -0.00046]`), Chernozhukov BLP detects heterogeneity (`beta_het = 0.3639`, `p = 0.01246`).

---

## Quickstart

### 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

*(On Linux/macOS: `source .venv/bin/activate` and run `pip install -e ".[dev]"`.)*

### 2. Prepare Data (Real Logs or Calibrated Benchmark Panel)

```powershell
statguard prepare-data
```

- **Default (Zero Setup):** Automatically generates a calibrated 100,000-user (`512,280`-row daily longitudinal) Parquet benchmark dataset in `data/processed/`.
- **Real E-Commerce Logs (Retailrocket / Criteo):** Download Retailrocket `events.csv` into `data/raw/` and re-run `statguard prepare-data` so DuckDB automatically partitions events strictly by timestamp into pre-experiment covariates and post-experiment outcomes. For Criteo Uplift CSV/Parquet files, call `statguard.data.loader.prepare_criteo_panel(...)`.

### 3. Run YAML-Configured Experiment Audits

```powershell
statguard run --config configs/retailrocket_cupac.yaml --output reports
statguard run --config configs/ratio_metric_ctr.yaml --output reports
statguard run --config configs/hte_segment_audit.yaml --output reports
```

Each run writes structured machine-readable JSON (`reports/*_report.json`) and an executive Markdown readout (`reports/*_report.md`).

### 4. Launch the Interactive Decision Console

```powershell
streamlit run app/dashboard.py
```

Provides live scenario switching (Synthetic Simulator vs. YAML Presets) across 5 interactive tabs: **Experiment Health & SRM**, **Sequential Readout Trajectory**, **Variance Reduction Lab**, **Novelty & Cohort Decay**, and **Subgroup & HTE Explorer**.

### 5. Run with Docker

```powershell
docker build -t statguard:latest .
docker run --rm -p 8501:8501 statguard:latest
```

To persist DuckDB Parquet panels and CLI audit reports on the host:

```powershell
docker run --rm -v ${PWD}/data:/app/data -v ${PWD}/reports:/app/reports statguard:latest statguard prepare-data
docker run --rm -v ${PWD}/data:/app/data -v ${PWD}/reports:/app/reports statguard:latest statguard run --config configs/retailrocket_cupac.yaml --output reports
```

*(On Linux/macOS, replace `${PWD}` with `$(pwd)`.)*

### 6. Reproduce Benchmarks & Run CI Checks

```powershell
statguard benchmark --n-sims 10000 --output reports/benchmarks
ruff check src tests app
ruff format --check src tests app
mypy src/statguard app/dashboard.py
pytest --cov=statguard --cov-report=term-missing -v
```

---

## Repository Layout

```text
statguard/
├── .github/workflows/ci.yml        # Ruff, mypy, and pytest CI workflow
├── configs/                        # YAML experiment specifications
├── data/                           # Raw inputs & DuckDB-generated Parquet panels (git-ignored)
├── reports/                        # Audit JSON/MD readouts & benchmark PNGs
├── src/statguard/
│   ├── schemas.py                  # Pydantic v2 config & result schemas
│   ├── cli.py                      # Typer CLI (prepare-data, run, benchmark)
│   ├── data/                       # DuckDB ETL (loader.py) & synthetic DGP (dgp.py)
│   ├── core/                       # assignment, diagnostics, variance, sequential, novelty, hte, decision
│   └── simulation/                 # Monte Carlo validation suite (benchmarks.py)
├── app/dashboard.py                # 5-tab Streamlit + Plotly decision console
├── tests/                          # Unit, statistical calibration & CLI/AppTest suite
├── implementation.md               # Complete statistical & architectural specification
├── Dockerfile                      # Containerized Decision Console & CLI image
├── .dockerignore
├── .gitignore
├── LICENSE                         # MIT License
└── pyproject.toml
```

Licensed under the [MIT License](LICENSE).
