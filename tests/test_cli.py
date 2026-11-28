import re

import pytest
from typer.testing import CliRunner

from pantryload.cli import app

runner = CliRunner()


def _plain(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"[ \t]+", " ", text)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("cli") / "data"
    result = runner.invoke(app, ["generate", "--seed", "13", "--out", str(out)])
    assert result.exit_code == 0, result.output
    return out


def test_generate_writes_the_five_files(data):
    names = sorted(p.name for p in data.iterdir())
    assert names == ["fees.csv", "retailers.csv", "skus.csv", "truth.json", "weekly.csv"]


def test_generate_reports_the_row_count(tmp_path):
    result = runner.invoke(app, ["generate", "--out", str(tmp_path / "d")])
    assert "wrote 2,808 weekly rows" in _plain(result.output)


def test_events_lists_overlaps(data):
    result = runner.invoke(app, ["events", "--data", str(data), "--top", "0"])
    out = _plain(result.output)
    assert result.exit_code == 0
    assert re.search(r"170 events, 4 overlap", out)
    assert len(re.findall(r"^E\d+ .* overlap$", out, flags=re.M)) == 4


def test_fit_prints_pooled_coefficients_with_truth(data):
    result = runner.invoke(app, ["fit", "--data", str(data)])
    out = _plain(result.output)
    assert result.exit_code == 0
    assert "seasonality: on" in out
    assert re.search(r"lag1 0\.8\d\d", out)
    assert re.search(r"cross 0\.4\d\d", out)


def test_fit_without_seasonality_says_so(data):
    result = runner.invoke(app, ["fit", "--data", str(data), "--no-seasonality"])
    assert "seasonality: off" in _plain(result.output)


def test_roi_prints_ranking_and_depth_bands(data):
    result = runner.invoke(app, ["roi", "--data", str(data), "--top", "5", "--truth"])
    out = _plain(result.output)
    assert result.exit_code == 0
    assert "ranked events" in out
    assert "naive ROI" in out and "true ROI" in out
    for band in ("10-19%", "20-29%", "30-39%", "40%+"):
        assert band in out


def test_report_writes_markdown_and_chart(data, tmp_path):
    result = runner.invoke(app, ["report", "--data", str(data), "--out", str(tmp_path / "out")])
    assert result.exit_code == 0
    md = (tmp_path / "out" / "report.md").read_text()
    assert "## ROI ranking" in md and "## Naive vs model by depth band" in md
    assert (tmp_path / "out" / "dip_profile.png").read_bytes()[:4] == b"\x89PNG"
