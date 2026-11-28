"""Command line interface: generate, fit, events, roi, report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from .data import Dataset, load_dataset
from .decompose import Decomposition, decompose_fit
from .events import derive_events
from .model import FitResult, fit_panel
from .render import fmt_int, fmt_num, fmt_pct, fmt_roi, fmt_str, text_table
from .report import write_report
from .roi import analyse, band_summary, rank
from .score import with_truth
from .simulate import simulate, write_simulation

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Net each trade-promotion event's lift of the post-event dip and cannibalisation.",
)

DataOpt = typer.Option("data", "--data", help="Directory written by `generate`.")
NoSeasonOpt = typer.Option(
    False, "--no-seasonality", help="Drop Fourier and holiday terms (confound demonstration)."
)


def _analysis(
    data: Path, seasonality: bool
) -> tuple[Dataset, FitResult, pd.DataFrame, Decomposition, pd.DataFrame]:
    ds = load_dataset(data)
    events = derive_events(ds.panel)
    fit = fit_panel(ds.panel, seasonality=seasonality)
    decomp = decompose_fit(fit, events)
    table = analyse(ds.panel, events, decomp, ds.fees)
    return ds, fit, events, decomp, table


@app.command()
def generate(
    seed: int = typer.Option(13, help="Random seed."),
    out: Path = typer.Option(Path("data"), help="Output directory."),
) -> None:
    """Write the synthetic scan data and the true model to a directory."""
    sim = simulate(seed)
    write_simulation(sim, out)
    n_events = len(sim.truth["events"])
    typer.echo(f"wrote {len(sim.weekly):,} weekly rows and {n_events} events to {out}")


@app.command()
def fit(data: Path = DataOpt, no_seasonality: bool = NoSeasonOpt) -> None:
    """Fit the per-series models and print own elasticities and pooled coefficients."""
    ds = load_dataset(data)
    result = fit_panel(ds.panel, seasonality=not no_seasonality)
    el = result.elasticities()
    own_true = (ds.truth or {}).get("params", {}).get("own_elasticity", {})
    el["true"] = [
        own_true.get(f"{r}|{s}", float("nan")) for r, s in zip(el.retailer, el.sku, strict=True)
    ]
    typer.echo(f"seasonality: {'off' if no_seasonality else 'on'}")
    typer.echo(
        text_table(
            el,
            [
                ("retailer", "retailer", fmt_str),
                ("sku", "sku", fmt_str),
                ("own", "own", fmt_num(3)),
                ("se", "se", fmt_num(3)),
                ("true", "true", fmt_num(2)),
                ("smear", "smear", fmt_num(4)),
            ],
        )
    )
    typer.echo("")
    params = (ds.truth or {}).get("params", {})
    rows = []
    for term in ("lag1", "lag2", "cross", "feature", "display"):
        p = result.pooled(term)
        rows.append(
            {
                "term": term,
                "estimate": p.estimate,
                "lo": p.lo,
                "hi": p.hi,
                "true": params.get(term, float("nan")),
            }
        )
    typer.echo(
        text_table(
            pd.DataFrame(rows),
            [
                ("pooled", "term", fmt_str),
                ("estimate", "estimate", fmt_num(3)),
                ("ci low", "lo", fmt_num(3)),
                ("ci high", "hi", fmt_num(3)),
                ("true", "true", fmt_num(2)),
            ],
        )
    )


@app.command()
def events(
    data: Path = DataOpt, top: int = typer.Option(15, help="Rows to print; 0 for all.")
) -> None:
    """List the promotion events and mark the ones that overlap a sibling's promotion."""
    ds = load_dataset(data)
    ev = derive_events(ds.panel)
    ev = ev.assign(flag=ev["overlap"].map({True: "overlap", False: ""}))
    typer.echo(f"{len(ev)} events, {int(ev['overlap'].sum())} overlap")
    shown = ev if top == 0 else ev.head(top)
    typer.echo(
        text_table(
            shown,
            [
                ("event", "event_id", fmt_str),
                ("retailer", "retailer", fmt_str),
                ("sku", "sku", fmt_str),
                ("start", "start_date", fmt_str),
                ("weeks", "n_weeks", fmt_int),
                ("depth", "depth", fmt_pct),
                ("feature", "feature_weeks", fmt_int),
                ("display", "display_weeks", fmt_int),
                ("flag", "flag", fmt_str),
            ],
        )
    )


@app.command()
def roi(
    data: Path = DataOpt,
    no_seasonality: bool = NoSeasonOpt,
    top: int = typer.Option(12, help="Ranked rows to print; 0 for all."),
    show_truth: bool = typer.Option(False, "--truth", help="Add the simulator's true net and ROI."),
) -> None:
    """Rank events by ROI (overlap events excluded) next to the naive method."""
    ds, _, _, _, table = _analysis(data, seasonality=not no_seasonality)
    ranked = rank(table)
    columns = [
        ("event", "event_id", fmt_str),
        ("ret", "retailer", fmt_str),
        ("sku", "sku", fmt_str),
        ("depth", "depth", fmt_pct),
        ("baseline", "baseline", fmt_int),
        ("gross", "gross", fmt_int),
        ("dip", "dip", fmt_int),
        ("cannib", "cannibalisation", fmt_int),
        ("net", "net", fmt_int),
        ("ROI", "roi", fmt_roi),
        ("naive ROI", "naive_roi", fmt_roi),
    ]
    if show_truth:
        if ds.truth is None:
            raise typer.BadParameter("no truth.json next to the data")
        ranked = with_truth(ranked, ds.truth)
        columns += [("true net", "true_net", fmt_int), ("true ROI", "true_roi", fmt_roi)]
    typer.echo(
        f"{len(ranked)} ranked events ({int(table['overlap'].sum())} overlap events excluded)"
    )
    typer.echo(text_table(ranked if top == 0 else ranked.head(top), columns))
    typer.echo("")
    typer.echo("naive vs model by depth band (non-overlap events)")
    typer.echo(
        text_table(
            band_summary(table),
            [
                ("band", "band", fmt_str),
                ("events", "events", fmt_int),
                ("naive lift", "naive_lift", fmt_int),
                ("net lift", "net_lift", fmt_int),
                ("naive ROI", "naive_roi", fmt_roi),
                ("model ROI", "model_roi", fmt_roi),
                ("naive +", "naive_profitable", fmt_int),
                ("model +", "model_profitable", fmt_int),
            ],
        )
    )


@app.command()
def report(
    data: Path = DataOpt,
    out: Path = typer.Option(Path("out"), help="Output directory."),
    no_seasonality: bool = NoSeasonOpt,
) -> None:
    """Write report.md and dip_profile.png."""
    ds, result, ev, decomp, table = _analysis(data, seasonality=not no_seasonality)
    md, png = write_report(out, result, ev, table, decomp, ds.truth)
    typer.echo(f"wrote {md} and {png}")


if __name__ == "__main__":
    app()
