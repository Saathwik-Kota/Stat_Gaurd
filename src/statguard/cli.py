"""Typer CLI for StatGuard data preparation, experiment audits, and Monte Carlo benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from statguard.core.decision import render_decision_markdown, run_experiment_audit
from statguard.data.loader import prepare_data
from statguard.schemas import DGPConfig, ExperimentConfig
from statguard.simulation.benchmarks import run_all_benchmarks

app = typer.Typer(
    name="statguard",
    help="StatGuard: Sequential A/B Testing, Variance Reduction & Causal Diagnostics CLI.",
    add_completion=False,
)
console = Console()


@app.command("prepare-data")
def prepare_data_cmd(
    raw_dir: Annotated[
        Path, typer.Option("--raw-dir", help="Directory containing raw Retailrocket/Criteo files.")
    ] = Path("data/raw"),
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Output directory for Parquet panels.")
    ] = Path("data/processed"),
    n_users: Annotated[
        int, typer.Option("--n-users", help="Synthetic DGP user count if events.csv is absent.")
    ] = 100_000,
    n_days: Annotated[
        int, typer.Option("--n-days", help="Experiment window duration in days.")
    ] = 21,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for synthetic DGP.")] = 42,
    force_synthetic: Annotated[
        bool,
        typer.Option("--force-synthetic", help="Ignore raw logs and generate synthetic panel."),
    ] = False,
) -> None:
    """Ingest Retailrocket/Criteo logs via DuckDB or generate calibrated synthetic panels."""
    dgp_cfg = DGPConfig(n_users=n_users, n_days=n_days, seed=seed)
    summary, message = prepare_data(
        raw_dir=raw_dir,
        out_dir=out_dir,
        dgp_config=dgp_cfg,
        force_synthetic=force_synthetic,
    )
    console.print(Panel(message, title=f"StatGuard Data Prep ({summary.source})", expand=False))
    console.print(
        f"[green]Saved[/green] users={summary.users_path} ({summary.n_users:,} rows) | "
        f"daily={summary.daily_path} ({summary.n_daily_rows:,} rows)"
    )


@app.command("run")
def run_cmd(
    config: Annotated[
        Path, typer.Option("--config", help="Path to experiment YAML configuration.")
    ],
    output: Annotated[
        Path, typer.Option("--output", help="Output directory for JSON and Markdown audit reports.")
    ] = Path("reports"),
    data_path: Annotated[
        Path | None, typer.Option("--data-path", help="Override user-level Parquet path.")
    ] = None,
    daily_data_path: Annotated[
        Path | None, typer.Option("--daily-data-path", help="Override daily Parquet path.")
    ] = None,
) -> None:
    """Execute full statistical and causal experiment audit from a YAML configuration."""
    if not config.exists():
        console.print(f"[red]Config not found:[/red] {config}")
        raise typer.Exit(code=1)

    raw_yaml = yaml.safe_load(config.read_text(encoding="utf-8"))
    exp_cfg = ExperimentConfig.model_validate(raw_yaml)

    users_file = data_path or Path(exp_cfg.data_path)
    daily_file = daily_data_path or Path(exp_cfg.daily_data_path)
    if not users_file.exists():
        console.print(
            f"[red]Users Parquet not found:[/red] {users_file}. Run `statguard prepare-data` first."
        )
        raise typer.Exit(code=1)

    users_df = pd.read_parquet(users_file)
    daily_df = pd.read_parquet(daily_file) if daily_file.exists() else None

    report = run_experiment_audit(exp_cfg, users_df, daily_df=daily_df)

    output.mkdir(parents=True, exist_ok=True)
    json_out = output / f"{exp_cfg.name}_report.json"
    md_out = output / f"{exp_cfg.name}_report.md"
    json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_out.write_text(render_decision_markdown(report), encoding="utf-8")

    badge_color = {
        "SHIP": "green",
        "HOLD": "yellow",
        "KILL": "red",
        "INVALID_SRM": "magenta",
    }[report.decision]

    table = Table(title=f"StatGuard Audit: {report.experiment_name}")
    table.add_column("Check", style="bold")
    table.add_column("Outcome")
    table.add_row("Decision", f"[{badge_color}]{report.decision}[/{badge_color}]")
    table.add_row(
        "Fixed / Seq SRM", f"p={report.srm.p_value:.4g} | seq_ok={report.srm.sequential_passed}"
    )
    table.add_row(
        "Covariate Balance",
        f"max |SMD|={report.balance.max_abs_smd:.4f} (passed={report.balance.passed})",
    )
    if report.variance_reduction is not None:
        vr = report.variance_reduction
        table.add_row(
            f"Variance ({vr.method})",
            (
                f"ATE={vr.adjusted_ate:.5f} "
                f"(SE={vr.adjusted_se:.5f}, VR={vr.variance_reduction_pct:.2f}%)"
            ),
        )
    if report.ratio_metric is not None:
        rm = report.ratio_metric
        table.add_row(
            "Ratio (Delta Method)",
            f"diff={rm.diff:.5f} (SE={rm.delta_se:.5f}, p={rm.delta_p_value:.4g}, "
            f"inflation={rm.se_inflation_factor:.2f}x)",
        )
    table.add_row(
        f"Sequential ({report.sequential.method})",
        f"sig={report.sequential.significant}, est={report.sequential.final_estimate:.5f}, "
        f"p={report.sequential.final_p_value:.4g}",
    )
    console.print(table)
    console.print(f"Reports saved -> {json_out} | {md_out}")


@app.command("benchmark")
def benchmark_cmd(
    n_sims: Annotated[
        int, typer.Option("--n-sims", help="Monte Carlo replications per audit.")
    ] = 10_000,
    fast: Annotated[
        bool, typer.Option("--fast", help="Run fast 500-replication validation suite.")
    ] = False,
    output: Annotated[
        Path, typer.Option("--output", help="Directory for benchmark JSON, Markdown, and charts.")
    ] = Path("reports/benchmarks"),
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 42,
    no_charts: Annotated[
        bool, typer.Option("--no-charts", help="Skip PNG chart generation.")
    ] = False,
) -> None:
    """Run all 5 StatGuard Monte Carlo and causal validation benchmarks."""
    sims = 500 if fast else n_sims
    summary = run_all_benchmarks(
        n_sims=sims,
        out_dir=output,
        seed=seed,
        render_charts=not no_charts,
    )
    b1 = summary["benchmark_1_peeking_fpr"]["aa_fpr"]
    b3 = summary["benchmark_3_ratio_calibration"]
    b5 = summary["benchmark_5_hte_recovery"]

    table = Table(title=f"StatGuard Benchmarks (n_sims={sims:,})")
    table.add_column("Benchmark", style="bold")
    table.add_column("Key Result")
    table.add_row(
        "1. Peeking FPR",
        f"Naive={b1['naive'] * 100:.2f}% | mSPRT={b1['msprt'] * 100:.2f}% | "
        f"OBF={b1['gst_obf'] * 100:.2f}% | Pocock={b1['gst_pocock'] * 100:.2f}%",
    )
    table.add_row(
        "3. Ratio Calibration",
        f"Naive FPR={b3['naive_fpr'] * 100:.2f}% | Delta FPR={b3['delta_method_fpr'] * 100:.2f}% "
        f"(SE {b3['se_inflation_factor']:.2f}x)",
    )
    table.add_row(
        "5. HTE Recovery",
        f"Global p={b5['global_p_value']:.3f} | BLP het_p={b5['blp_test']['het_p_value']:.2e} | "
        f"Noise FWER: raw={b5['noise_slicing_fwer']['naive_raw_fwer'] * 100:.1f}% vs "
        f"BH={b5['noise_slicing_fwer']['bh_fdr_fwer'] * 100:.1f}%",
    )
    console.print(table)
    console.print(f"Benchmark artifacts saved to {output} in {summary['total_runtime_sec']:.2f}s")
