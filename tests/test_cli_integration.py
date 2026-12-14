"""End-to-end integration tests for the Typer CLI and YAML experiment configs."""

from __future__ import annotations

import runpy
import socket
import threading
from pathlib import Path

from typer.testing import CliRunner

from statguard.cli import app
from statguard.schemas import DecisionReport

runner = CliRunner()


def test_cli_prepare_run_configs_and_benchmark(tmp_path: Path) -> None:
    proc_dir = tmp_path / "processed"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. prepare-data fallback generates Parquet panels cleanly.
    res_prep = runner.invoke(
        app,
        [
            "prepare-data",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(proc_dir),
            "--n-users",
            "2500",
            "--n-days",
            "10",
            "--seed",
            "42",
            "--force-synthetic",
        ],
    )
    assert res_prep.exit_code == 0, res_prep.output
    users_p = proc_dir / "users.parquet"
    daily_p = proc_dir / "daily_exposure.parquet"
    assert users_p.exists()
    assert daily_p.exists()

    # 2. Execute `statguard run` on all 3 YAML presets against the generated panels.
    reports_dir = tmp_path / "reports"
    configs = [
        ("configs/retailrocket_cupac.yaml", "retailrocket_cupac"),
        ("configs/ratio_metric_ctr.yaml", "ratio_metric_ctr"),
        ("configs/hte_segment_audit.yaml", "hte_segment_audit"),
    ]
    for cfg_path, exp_name in configs:
        res_run = runner.invoke(
            app,
            [
                "run",
                "--config",
                cfg_path,
                "--output",
                str(reports_dir),
                "--data-path",
                str(users_p),
                "--daily-data-path",
                str(daily_p),
            ],
        )
        assert res_run.exit_code == 0, f"{cfg_path} failed: {res_run.output}"
        json_out = reports_dir / f"{exp_name}_report.json"
        md_out = reports_dir / f"{exp_name}_report.md"
        assert json_out.exists()
        assert md_out.exists()
        parsed = DecisionReport.model_validate_json(json_out.read_text(encoding="utf-8"))
        assert parsed.decision in {"SHIP", "HOLD", "KILL", "INVALID_SRM"}

    # 3. Execute `statguard benchmark` with bounded fast simulations.
    bench_dir = tmp_path / "benchmarks"
    res_bench = runner.invoke(
        app,
        [
            "benchmark",
            "--n-sims",
            "60",
            "--output",
            str(bench_dir),
            "--no-charts",
        ],
    )
    assert res_bench.exit_code == 0, res_bench.output
    assert (bench_dir / "benchmark_summary.json").exists()
    assert (bench_dir / "benchmark_report.md").exists()


def _loopback_sockets_available() -> bool:
    """Check quickly whether asyncio loopback socketpair is allowed in the runtime."""
    ok = False

    def _probe() -> None:
        nonlocal ok
        try:
            s1, s2 = socket.socketpair()
            s1.close()
            s2.close()
            ok = True
        except OSError:
            ok = False

    t = threading.Thread(target=_probe, daemon=True)
    t.start()
    t.join(timeout=0.5)
    return ok


def test_dashboard_apptest_smoke() -> None:
    dash_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    if not _loopback_sockets_available():
        # Restricted Windows sandbox blocks asyncio socketpair; validate top-to-bottom execution.
        runpy.run_path(str(dash_path), run_name="__main__")
        return

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(dash_path, default_timeout=45).run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.tabs) == 5

    # Switch simulation users down and re-run to verify reactive controls without error.
    at.slider(key="sim_n").set_value(2_000).run()
    assert not at.exception
    assert "N=2,000" in at.metric[3].value

    # Switch to YAML preset mode using default YAML config settings (no silent override).
    at.segmented_control(key="source_mode").set_value("YAML preset").run()
    assert not at.exception
    assert at.selectbox(key="yaml_vr").value == "Use YAML setting"
    assert at.selectbox(key="yaml_seq").value == "Use YAML setting"
    at.selectbox(key="yaml_config").set_value("ratio_metric_ctr.yaml").run()
    assert not at.exception
    assert "gst_obf" in at.metric[1].label
