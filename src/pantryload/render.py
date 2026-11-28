"""Plain-text and markdown tables."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

Column = tuple[str, str, Callable[[object], str]]  # (header, frame column, formatter)


def fmt_int(v: object) -> str:
    return f"{float(v):,.0f}"  # type: ignore[arg-type]


def fmt_pct(v: object) -> str:
    return f"{float(v) * 100:.0f}%"  # type: ignore[arg-type]


def fmt_roi(v: object) -> str:
    return f"{float(v):+.2f}"  # type: ignore[arg-type]


def fmt_str(v: object) -> str:
    return str(v)


def fmt_num(places: int) -> Callable[[object], str]:
    return lambda v: f"{float(v):.{places}f}"  # type: ignore[arg-type]


def _cells(frame: pd.DataFrame, columns: Sequence[Column]) -> list[list[str]]:
    return [[fmt(row[col]) for _, col, fmt in columns] for _, row in frame.iterrows()]


def text_table(frame: pd.DataFrame, columns: Sequence[Column]) -> str:
    """Right-aligned fixed-width table; strings are left-aligned."""
    headers = [h for h, _, _ in columns]
    body = _cells(frame, columns)
    widths = [
        max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(headers)
    ]
    left = [fmt is fmt_str for _, _, fmt in columns]

    def line(cells: Sequence[str]) -> str:
        parts = [
            c.ljust(w) if left[i] else c.rjust(w)
            for i, (c, w) in enumerate(zip(cells, widths, strict=True))
        ]
        return "  ".join(parts).rstrip()

    return "\n".join([line(headers), line(["-" * w for w in widths]), *(line(r) for r in body)])


def markdown_table(frame: pd.DataFrame, columns: Sequence[Column]) -> str:
    headers = [h for h, _, _ in columns]
    align = [":--" if fmt is fmt_str else "--:" for _, _, fmt in columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in _cells(frame, columns)]
    return "\n".join(lines)
