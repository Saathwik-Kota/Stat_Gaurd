"""Pydantic v2 configuration, data summary, and statistical result schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DecisionStatus = Literal["SHIP", "HOLD", "KILL", "INVALID_SRM"]
MetricType = Literal["continuous", "proportion", "ratio"]
GuardrailDirection = Literal["higher_is_worse", "lower_is_worse"]
VarianceReductionMethod = Literal["none", "cuped", "cupac_ridge", "cupac_lightgbm"]
SequentialMethod = Literal["msprt", "gst_obf", "gst_pocock", "fixed"]

DEFAULT_PRE_COVARIATES: tuple[str, ...] = (
    "pre_views",
    "pre_carts",
    "pre_transactions",
    "pre_cart_rate",
    "pre_unique_items",
    "pre_active_days",
    "pre_recency_days",
    "pre_revenue_proxy",
)

FORBIDDEN_COVARIATE_NAMES: frozenset[str] = frozenset(
    {"variant", "treatment", "user_id", "first_exposure_day", "calendar_day", "exposure_day"}
)


def _validate_pre_covariates(cols: list[str]) -> list[str]:
    """Ensure covariate lists never reference post-experiment outcomes or assignment labels."""
    for col in cols:
        lower = col.lower()
        if lower.startswith(("post_", "daily_")) or lower in FORBIDDEN_COVARIATE_NAMES:
            raise ValueError(
                f"Data leakage guard: column '{col}' is not a valid pre-experiment covariate."
            )
    return cols


class VariantAllocation(BaseModel):
    """Traffic split specification for a single experiment arm."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    weight: float = Field(gt=0.0, le=1.0)


class MetricSpec(BaseModel):
    """Primary or secondary experiment metric definition."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    column: str = Field(min_length=1)
    metric_type: MetricType = "continuous"
    numerator_col: str | None = None
    denominator_col: str | None = None
    cuped_covariate: str | None = None

    @model_validator(mode="after")
    def _validate_ratio_and_covariate(self) -> MetricSpec:
        if self.metric_type == "ratio" and (not self.numerator_col or not self.denominator_col):
            raise ValueError("Ratio metrics require both 'numerator_col' and 'denominator_col'.")
        if self.cuped_covariate is not None:
            _validate_pre_covariates([self.cuped_covariate])
        return self


class GuardrailSpec(BaseModel):
    """Non-inferiority guardrail configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    column: str = Field(min_length=1)
    direction: GuardrailDirection = "higher_is_worse"
    margin: float = Field(gt=0.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)


class VarianceReductionConfig(BaseModel):
    """CUPED / cross-fitted CUPAC variance reduction configuration."""

    model_config = ConfigDict(extra="forbid")

    method: VarianceReductionMethod = "cupac_lightgbm"
    covariate_cols: list[str] = Field(default_factory=lambda: list(DEFAULT_PRE_COVARIATES))
    n_folds: int = Field(default=5, ge=2, le=20)
    random_state: int = 42

    @field_validator("covariate_cols")
    @classmethod
    def _check_no_leakage(cls, cols: list[str]) -> list[str]:
        return _validate_pre_covariates(cols)


class SequentialConfig(BaseModel):
    """Anytime-valid mSPRT and Lan-DeMets Group Sequential Testing configuration."""

    model_config = ConfigDict(extra="forbid")

    method: SequentialMethod = "msprt"
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    mixing_variance: float | None = Field(default=None, gt=0.0)
    planned_looks: int = Field(default=21, ge=1)
    min_sample_per_arm: int = Field(default=30, ge=2)
    use_variance_reduction: bool = True


class NoveltyConfig(BaseModel):
    """Exposure-day novelty and primacy decay diagnostics configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_exposure_days: int = Field(default=7, ge=2)
    stabilization_threshold_ratio: float = Field(default=0.15, gt=0.0, le=2.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)


class HTEConfig(BaseModel):
    """Subgroup slicing, multiplicity correction, and DR-Learner configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    segment_cols: list[str] = Field(
        default_factory=lambda: ["user_segment", "device_type", "noise_segment"]
    )
    feature_cols: list[str] = Field(
        default_factory=lambda: [*DEFAULT_PRE_COVARIATES, "user_segment", "device_type"]
    )
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    use_dr_learner: bool = True
    n_folds: int = Field(default=5, ge=2, le=20)
    random_state: int = 42

    @field_validator("feature_cols")
    @classmethod
    def _check_feature_leakage(cls, cols: list[str]) -> list[str]:
        return _validate_pre_covariates(cols)


class ExperimentConfig(BaseModel):
    """End-to-end YAML-serializable experiment audit configuration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    salt: str = Field(min_length=1)
    data_path: str = "data/processed/users.parquet"
    daily_data_path: str = "data/processed/daily_exposure.parquet"
    variants: list[VariantAllocation] = Field(
        default_factory=lambda: [
            VariantAllocation(name="control", weight=0.5),
            VariantAllocation(name="treatment", weight=0.5),
        ]
    )
    control_variant: str = "control"
    treatment_variant: str = "treatment"
    primary_metric: MetricSpec
    guardrails: list[GuardrailSpec] = Field(default_factory=list)
    variance_reduction: VarianceReductionConfig = Field(default_factory=VarianceReductionConfig)
    sequential: SequentialConfig = Field(default_factory=SequentialConfig)
    novelty: NoveltyConfig = Field(default_factory=NoveltyConfig)
    hte: HTEConfig = Field(default_factory=HTEConfig)
    srm_alpha: float = Field(default=0.001, gt=0.0, lt=0.5)
    smd_threshold: float = Field(default=0.1, gt=0.0)
    winsorize_quantiles: list[float] = Field(default_factory=lambda: [0.995, 0.99])

    @model_validator(mode="after")
    def _validate_variants(self) -> ExperimentConfig:
        if len(self.variants) < 2:
            raise ValueError("At least two variants are required.")
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError("Variant names must be unique.")
        total_weight = sum(v.weight for v in self.variants)
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"Variant weights must sum to 1.0, got {total_weight:.6f}.")
        if self.control_variant not in names or self.treatment_variant not in names:
            raise ValueError("control_variant and treatment_variant must exist in variants.")
        if self.control_variant == self.treatment_variant:
            raise ValueError("control_variant and treatment_variant must differ.")
        for q in self.winsorize_quantiles:
            if not (0.5 < q < 1.0):
                raise ValueError(f"Winsorization quantile must be in (0.5, 1.0), got {q}.")
        return self


class DGPConfig(BaseModel):
    """Calibrated synthetic e-commerce DGP parameters and fault injectors."""

    model_config = ConfigDict(extra="forbid")

    n_users: int = Field(default=100_000, ge=10)
    n_days: int = Field(default=21, ge=1)
    seed: int = 42
    salt: str = "statguard_exp_v1"
    treatment_prob: float = Field(default=0.5, gt=0.0, lt=1.0)
    pre_post_rho: float = Field(default=0.70, ge=0.0, lt=1.0)
    ate_rel_lift: float = 0.0
    ate_abs_lift: float = 0.0
    whale_rate: float = Field(default=0.0, ge=0.0, le=0.1)
    whale_multiplier: float = Field(default=100.0, ge=1.0)
    whale_target: Literal["both", "treatment", "control"] = "treatment"
    novelty_initial_delta: float = 0.0
    novelty_decay_lambda: float = Field(default=0.35, gt=0.0)
    hte_segment_lifts: dict[str, float] = Field(default_factory=dict)
    intra_user_corr: float = Field(default=0.45, ge=0.0, lt=1.0)
    guardrail_latency_shift_ms: float = 0.0
    staggered_entry: bool = True


class DataSummary(BaseModel):
    """Metadata emitted after dataset ETL or synthetic generation."""

    source: Literal["retailrocket", "criteo", "synthetic"]
    n_users: int
    n_daily_rows: int
    users_path: str
    daily_path: str | None = None
    pre_window_days: float | None = None
    post_window_days: float | None = None
    split_timestamp_ms: int | None = None


class PowerPlanResult(BaseModel):
    """Analytical, CUPED-adjusted, and bootstrap power/MDE estimates."""

    metric_type: Literal["continuous", "proportion"]
    required_total_n: int
    control_n: int
    treatment_n: int
    mde_abs: float
    mde_rel: float | None = None
    cuped_rho: float = 0.0
    cuped_adjusted_n: int
    sample_savings_pct: float
    alpha: float
    target_power: float
    bootstrap_power: float | None = None
    bootstrap_power_ci: tuple[float, float] | None = None


class SequentialSRMPoint(BaseModel):
    """Daily cumulative sequential SRM martingale checkpoint."""

    day: int
    n_control: int
    n_treatment: int
    total_n: int
    treatment_share: float
    log_martingale: float
    always_valid_p: float
    flagged: bool


class SRMResult(BaseModel):
    """Fixed-horizon Chi-square and sequential martingale SRM diagnostics."""

    observed_counts: dict[str, int]
    expected_counts: dict[str, float]
    chi2_stat: float
    p_value: float
    alpha: float
    passed: bool
    sequential_passed: bool
    first_flagged_day: int | None = None
    sequential_trajectory: list[SequentialSRMPoint] = Field(default_factory=list)


class BalanceCheckResult(BaseModel):
    """Standardized Mean Difference covariate balance summary."""

    covariate_smds: dict[str, float]
    flagged_covariates: list[str]
    max_abs_smd: float
    threshold: float
    passed: bool


class WinsorizationPoint(BaseModel):
    """Treatment effect estimate at a single pooled winsorization quantile."""

    label: str
    quantile: float | None
    threshold_value: float | None
    ate: float
    se: float
    p_value: float
    ci_low: float
    ci_high: float
    ate_shift_pct: float
    se_reduction_pct: float


class WinsorizationSensitivityResult(BaseModel):
    """Comparison of raw vs pooled-winsorized treatment effects."""

    raw_ate: float
    raw_se: float
    points: list[WinsorizationPoint]
    significance_flipped: bool
    sign_flipped: bool


class VarianceReductionResult(BaseModel):
    """Raw vs CUPED/CUPAC variance reduction comparison."""

    method: VarianceReductionMethod
    n_control: int
    n_treatment: int
    raw_ate: float
    raw_se: float
    raw_ci: tuple[float, float]
    raw_p_value: float
    adjusted_ate: float
    adjusted_se: float
    adjusted_ci: tuple[float, float]
    adjusted_p_value: float
    theta: float
    variance_reduction_pct: float
    effective_sample_multiplier: float
    estimated_days_saved_pct: float
    fit_time_ms: float


class RatioMetricResult(BaseModel):
    """Clustered ratio metric comparison: Multivariate Delta Method vs naive event z-test."""

    n_control_users: int
    n_treatment_users: int
    control_denominator_sum: float
    treatment_denominator_sum: float
    control_ratio: float
    treatment_ratio: float
    diff: float
    rel_lift: float
    delta_se: float
    delta_ci: tuple[float, float]
    delta_z_stat: float
    delta_p_value: float
    naive_se: float
    naive_z_stat: float
    naive_p_value: float
    se_inflation_factor: float


class SequentialStep(BaseModel):
    """Single interim / daily look along a sequential experiment trajectory."""

    step: int
    calendar_day: int
    n_control: int
    n_treatment: int
    estimate: float
    raw_se: float
    naive_p_value: float
    naive_ci_low: float
    naive_ci_high: float
    always_valid_p: float
    cs_low: float
    cs_high: float
    gst_z_stat: float | None = None
    gst_boundary: float | None = None
    crossed: bool


class SequentialResult(BaseModel):
    """Full sequential trajectory and final inference summary."""

    method: SequentialMethod
    alpha: float
    significant: bool
    direction: Literal["positive", "negative", "neutral"]
    first_crossing_day: int | None = None
    naive_first_crossing_day: int | None = None
    final_estimate: float
    final_ci: tuple[float, float]
    final_p_value: float
    trajectory: list[SequentialStep]


class NoveltyDayPoint(BaseModel):
    """Per-exposure-day treatment lift estimate."""

    exposure_day: int
    n_control: int
    n_treatment: int
    lift: float
    se: float
    ci_low: float
    ci_high: float


class NoveltyResult(BaseModel):
    """Exponential decay fit and novelty stabilization verdict."""

    enabled: bool
    n_exposure_days: int
    tau_inf: float
    delta_0: float
    decay_lambda: float
    half_life_days: float | None = None
    delta_0_p_value: float
    early_lift: float
    late_lift: float
    remaining_transient_ratio: float
    novelty_detected: bool
    is_stabilized: bool
    fit_method: Literal["exponential_curve", "linear_fallback", "insufficient_days"]
    trajectory: list[NoveltyDayPoint] = Field(default_factory=list)


class SubgroupEffect(BaseModel):
    """Subgroup treatment effect with raw, BH-FDR, and Holm-Bonferroni p-values."""

    segment_col: str
    segment_value: str
    n_control: int
    n_treatment: int
    ate: float
    se: float
    ci_low: float
    ci_high: float
    p_raw: float
    q_bh_fdr: float
    p_holm: float
    significant_raw: bool
    significant_bh_fdr: bool
    significant_holm: bool
    dr_cate_mean: float | None = None


class BLPTestResult(BaseModel):
    """Chernozhukov Best Linear Predictor (BLP) omnibus test for real heterogeneity."""

    beta_ate: float
    ate_se: float
    ate_p_value: float
    beta_het: float
    het_se: float
    het_p_value: float
    heterogeneity_detected: bool


class HTEResult(BaseModel):
    """Subgroup slicing multiplicity audit and DR-Learner CATE summary."""

    enabled: bool
    subgroups: list[SubgroupEffect] = Field(default_factory=list)
    blp_test: BLPTestResult | None = None
    dr_backend: str | None = None
    cate_summary: dict[str, float] = Field(default_factory=dict)


class GuardrailResult(BaseModel):
    """Non-inferiority test result for a single guardrail metric."""

    name: str
    column: str
    direction: GuardrailDirection
    margin: float
    diff: float
    se: float
    ci_low: float
    ci_high: float
    non_inferiority_p_value: float
    passed: bool


class DecisionReport(BaseModel):
    """Top-level audit output combining diagnostics, inference, novelty, HTE, and Ship/Hold/Kill."""

    experiment_name: str
    decision: DecisionStatus
    reasons: list[str]
    recommended_actions: list[str]
    srm: SRMResult
    balance: BalanceCheckResult
    winsorization: WinsorizationSensitivityResult | None = None
    variance_reduction: VarianceReductionResult | None = None
    ratio_metric: RatioMetricResult | None = None
    sequential: SequentialResult
    novelty: NoveltyResult | None = None
    hte: HTEResult | None = None
    guardrails: list[GuardrailResult] = Field(default_factory=list)
