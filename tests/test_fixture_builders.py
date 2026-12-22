"""CLI behaviour of the fixture builder scripts.

The builders are run by hand when the committed fixture needs regenerating. They
must stay quiet on stdout by default, send progress to stderr only when asked with
``--verbose``/``-v``, keep reporting real errors on stderr with a non-zero exit code,
and keep writing byte-identical outputs.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from anomaly_decay.io import write_csv_canonical

REPO_ROOT = Path(__file__).parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def _load_builder(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, FIXTURES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_repo(root: Path) -> None:
    """A minimal repository tree the fixture-data builder can read."""
    raw = root / "data" / "raw" / "202510"
    pinned = root / "data" / "pinned"
    raw.mkdir(parents=True)
    pinned.mkdir(parents=True)
    predictors = (
        "Mom12m",
        "Size",
        "BM",
        "Accruals",
        "AM",
        "AssetGrowth",
        "GP",
        "IdioVol3F",
        "STreversal",
        "EP",
        "Beta",
        "BetaFP",
        "TrendFactor",
        "dVolPut",
        "MaxRet",
    )
    doc = pl.DataFrame(
        {
            "Acronym": list(predictors),
            "Cat.Signal": ["Predictor"] * len(predictors),
            "Predictability in OP": ["1_clear"] * len(predictors),
            "Authors": ["A. Author"] * len(predictors),
            "Year": [1990] * len(predictors),
            "Journal": ["J"] * len(predictors),
            "Cat.Economic": ["x"] * len(predictors),
            "Cat.Data": ["y"] * len(predictors),
            "SampleStartYear": [1990] * len(predictors),
            "SampleEndYear": [1992] * len(predictors),
        }
    )
    write_csv_canonical(doc, raw / "signal_doc.csv", ["Acronym"])

    def port_frame(names: tuple[str, ...]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "signalname": list(names),
                "port": ["LS"] * len(names),
                "date": ["1990-01-31"] * len(names),
                "ret": [1.0] * len(names),
                "signallag": [0] * len(names),
                "Nlong": [100] * len(names),
                "Nshort": [100] * len(names),
            }
        )

    write_csv_canonical(port_frame(predictors), raw / "port_op.csv", ["signalname", "port", "date"])
    for name in ("deciles_ew", "deciles_vw"):
        write_csv_canonical(
            port_frame(("AM",)), raw / f"port_{name}.csv", ["signalname", "port", "date"]
        )
    write_csv_canonical(
        pl.DataFrame({"yyyymm": [199001], "mkt_rf": [0.5]}),
        pinned / "ff5_monthly.csv",
        ["yyyymm"],
    )
    write_csv_canonical(
        pl.DataFrame({"yyyymm": [199001], "umd": [-0.5]}),
        pinned / "umd_monthly.csv",
        ["yyyymm"],
    )


def test_make_fixture_data_is_silent_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = _load_builder("make_fixture_data")
    _write_fake_repo(tmp_path / "repo")
    monkeypatch.setattr(builder, "_repo_root", lambda: tmp_path / "repo")
    out_dir = tmp_path / "repo" / "fixtures"
    assert builder.main(["--fixtures-dir", str(out_dir)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert (out_dir / "manifest.lock").is_file()
    assert (out_dir / "data" / "FIXTURE_SOURCE.txt").is_file()


def test_make_fixture_data_logs_progress_to_stderr_when_verbose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = _load_builder("make_fixture_data")
    _write_fake_repo(tmp_path / "repo")
    monkeypatch.setattr(builder, "_repo_root", lambda: tmp_path / "repo")
    out_dir = tmp_path / "repo" / "fixtures"
    assert builder.main(["--fixtures-dir", str(out_dir), "--verbose"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "fixture source: osap-202510" in captured.err
    assert "no LS rows" in captured.err


def test_make_fixture_data_reports_missing_cache_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = _load_builder("make_fixture_data")
    (tmp_path / "repo").mkdir()
    monkeypatch.setattr(builder, "_repo_root", lambda: tmp_path / "repo")
    assert builder.main(["--fixtures-dir", str(tmp_path / "fixtures")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "incomplete" in captured.err


def test_build_fixture_panel_is_silent_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = _load_builder("build_fixture_panel")
    out = tmp_path / "panel_fixture.parquet"
    assert builder.main(["--fixtures-dir", str(FIXTURES), "--out", str(out)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert out.read_bytes() == (FIXTURES / "panel_fixture.parquet").read_bytes()


def test_build_fixture_panel_logs_progress_to_stderr_when_verbose(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = _load_builder("build_fixture_panel")
    out = tmp_path / "panel_fixture.parquet"
    assert builder.main(["--fixtures-dir", str(FIXTURES), "--out", str(out), "-v"]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "panel rows:" in captured.err
    assert f"wrote {out}" in captured.err


def test_build_fixture_panel_reports_missing_inputs_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    builder = _load_builder("build_fixture_panel")
    assert builder.main(["--fixtures-dir", str(tmp_path / "missing")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "fixture data missing" in captured.err


def test_make_results_fixture_is_silent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    builder = _load_builder("make_results_fixture")
    assert builder.main(["--out-dir", str(tmp_path / "results")]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
