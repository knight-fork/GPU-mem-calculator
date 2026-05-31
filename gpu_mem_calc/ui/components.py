"""Reusable HTML components rendered via st.markdown(unsafe_allow_html=True).

Keep these pure: take primitive inputs, return HTML strings (or call st.markdown).
No estimator logic here.
"""
from __future__ import annotations

import html
from typing import Iterable

import streamlit as st


# Color palette for memory buckets — keyed by bucket name fragments so we can
# stay stable as the estimator tweaks bucket labels.
BUCKET_COLORS: list[tuple[str, str]] = [
    ("weights",    "#7c9cff"),  # blue
    ("kv",         "#a78bfa"),  # purple
    ("gradients",  "#ff9f6b"),  # orange
    ("optimizer",  "#ffcc66"),  # yellow
    ("master",     "#ff7eb6"),  # pink
    ("activations","#3ddc97"),  # green
    ("adapter",    "#5fdde5"),  # cyan
    ("cuda",       "#5c6675"),  # gray
    ("runtime",    "#5c6675"),
    ("serving",    "#9aa3b1"),
    ("offload",    "#6ec1ff"),
    ("default",    "#7c9cff"),
]


def _color_for(label: str) -> str:
    low = label.lower()
    for needle, color in BUCKET_COLORS:
        if needle in low:
            return color
    return BUCKET_COLORS[-1][1]


def badge(text: str, value: str | None = None, kind: str = "") -> str:
    """Return HTML for a single badge. kind: '', 'accent', 'purple', 'green', 'yellow', 'orange'."""
    cls = "badge"
    if kind:
        cls += f" badge-{kind}"
    if value is not None:
        inner = f"{html.escape(text)} <b>{html.escape(value)}</b>"
    else:
        inner = html.escape(text)
    return f'<span class="{cls}">{inner}</span>'


def badge_row(badges_html: Iterable[str]) -> None:
    st.markdown(f'<div class="badge-row">{"".join(badges_html)}</div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "") -> str:
    cls = "pill"
    if kind:
        cls += f" pill-{kind}"
    return f'<span class="{cls}">{html.escape(text)}</span>'


def card_open(title: str | None = None, right_html: str | None = None) -> None:
    head = ""
    if title is not None:
        if right_html:
            head = (
                f'<div class="card-title-row">'
                f'<div class="card-title">{html.escape(title)}</div>'
                f'<div>{right_html}</div>'
                f'</div>'
            )
        else:
            head = f'<div class="card-title">{html.escape(title)}</div>'
    st.markdown(f'<div class="card">{head}', unsafe_allow_html=True)


def card_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def metric_block(label: str, value: str, sub: str | None = None, color: str = "") -> str:
    color_cls = f" {color}" if color in ("green", "red", "yellow") else ""
    sub_html = f'<div class="metric-sub">{html.escape(sub)}</div>' if sub else ""
    return (
        f'<div class="metric">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value{color_cls}">{html.escape(value)}</div>'
        f'{sub_html}'
        f'</div>'
    )


def stacked_bar(buckets: dict[str, int], capacity_bytes: int) -> None:
    """Stacked horizontal bar showing memory buckets vs GPU capacity.

    Buckets are bytes. Bar width is scaled so the GPU capacity = 100% of the
    bar; segments overflowing capacity are shown in a separate hatched
    'overflow' row underneath.
    """
    GIB = 1024 ** 3
    total_used = sum(buckets.values())
    cap = max(1, capacity_bytes)

    # Build segments — each segment width is bucket_bytes / cap * 100%, clipped to 100% total.
    # Anything past 100% goes into the overflow row.
    items = list(buckets.items())
    seg_html: list[str] = []
    overflow_bytes = 0
    consumed_pct = 0.0

    for label, b in items:
        pct = b / cap * 100
        if consumed_pct >= 100:
            overflow_bytes += b
            continue
        if consumed_pct + pct > 100:
            visible_pct = 100 - consumed_pct
            overflow_bytes += int(b * (1 - visible_pct / max(pct, 1e-9)))
            pct = visible_pct
        if pct > 0.5:  # don't render hairline segments
            color = _color_for(label)
            gib = b / GIB
            tip = f"{label}: {gib:.2f} GiB"
            label_in = label if pct > 8 else ""
            seg_html.append(
                f'<div class="stack-seg" style="width:{pct:.4f}%; background:{color};" title="{html.escape(tip)}">'
                f'{html.escape(label_in)}</div>'
            )
        consumed_pct += pct

    # Free space segment
    free_pct = max(0.0, 100 - consumed_pct)
    if free_pct > 0.5:
        seg_html.append(
            f'<div class="stack-seg" style="width:{free_pct:.4f}%; background:transparent; color:#5c6675; border-right: none;" '
            f'title="Free: {(cap - total_used)/GIB:.2f} GiB">'
            f'{"" if free_pct < 12 else "free"}</div>'
        )

    bar = f'<div class="stack-bar">{"".join(seg_html)}</div>'

    overflow_html = ""
    if overflow_bytes > 0:
        overflow_pct = overflow_bytes / cap * 100
        overflow_html = (
            f'<div class="stack-overflow">'
            f'OVER BUDGET BY {overflow_bytes / GIB:.2f} GiB &nbsp;·&nbsp; '
            f'{overflow_pct:.0f}% past capacity'
            f'</div>'
        )

    cap_label = f'<div class="faint mono" style="font-size:11px; margin-top:8px; display:flex; justify-content:space-between;">' \
                f'<span>0</span><span>capacity: {cap / GIB:.0f} GiB</span></div>'

    # Legend
    legend_html = ['<div class="legend">']
    for label, b in items:
        color = _color_for(label)
        legend_html.append(
            f'<div class="legend-item">'
            f'<div class="legend-swatch" style="background:{color};"></div>'
            f'<span>{html.escape(label)}</span>'
            f'<span class="legend-val">{b / GIB:.2f} GiB</span>'
            f'</div>'
        )
    legend_html.append('</div>')

    st.markdown(
        f'<div class="stack-wrap">{bar}{overflow_html}{cap_label}{"".join(legend_html)}</div>',
        unsafe_allow_html=True,
    )


def verdict_card(
    *,
    fits: bool,
    tight: bool,
    required_gib: float,
    capacity_gib: float,
    headroom_gib: float,
    min_gpus_needed: int,
    explanation: str,
) -> None:
    """Top-level fit verdict card."""
    if not fits:
        kind = "fail"
        label = "Does not fit"
    elif tight:
        kind = "tight"
        label = "Fits — tight"
    else:
        kind = "fits"
        label = "Fits"

    headroom_color = "green" if (fits and not tight) else ("yellow" if tight else "red")
    headroom_label = "Headroom" if headroom_gib >= 0 else "Deficit"
    headroom_value = f"{abs(headroom_gib):+.2f} GiB" if headroom_gib < 0 else f"+{headroom_gib:.2f} GiB"

    metrics = "".join([
        metric_block("Required / GPU", f"{required_gib:.2f} GiB"),
        metric_block("Available / GPU", f"{capacity_gib:.0f} GiB"),
        metric_block(headroom_label, headroom_value, color=headroom_color),
        metric_block("Min GPUs needed", f"{min_gpus_needed}", sub="for this config"),
    ])

    st.markdown(
        f'<div class="verdict verdict-{kind}">'
        f'<div class="verdict-label">{label}</div>'
        f'<div class="verdict-headline">{required_gib:.2f} GiB <span class="dim mono" style="font-size:18px;">/ {capacity_gib:.0f} GiB</span></div>'
        f'<div class="verdict-explain">{html.escape(explanation)}</div>'
        f'<div class="metric-row">{metrics}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def fit_matrix_table(rows: list[dict]) -> None:
    """rows: list of {gpu, vram, columns: {n_gpus: cell}} where cell is dict with
    keys: status ('ok'|'tight'|'fail'), gib, capacity_gib.
    """
    if not rows:
        st.info("No comparison data.")
        return
    counts = sorted({c for r in rows for c in r["columns"].keys()})
    head = "<tr><th>GPU</th>" + "".join(f"<th>{n} GPU{'s' if n>1 else ''}</th>" for n in counts) + "</tr>"

    body_rows = []
    for r in rows:
        cells = []
        for n in counts:
            c = r["columns"].get(n)
            if c is None:
                cells.append("<td class='faint'>—</td>")
                continue
            status = c["status"]
            cls = {"ok": "cell-ok", "tight": "cell-tight", "fail": "cell-fail"}[status]
            mark = {"ok": "✓", "tight": "▲", "fail": "✕"}[status]
            cells.append(
                f'<td class="{cls}" title="{c["gib"]:.1f} / {c["capacity_gib"]:.0f} GiB">'
                f'{mark} <span class="dim mono">{c["gib"]:.1f}</span></td>'
            )
        body_rows.append(
            f"<tr><td>{html.escape(r['gpu'])} <span class='faint'>· {r['vram']} GiB</span></td>"
            f"{''.join(cells)}</tr>"
        )

    st.markdown(
        f'<table class="matrix"><thead>{head}</thead><tbody>{"".join(body_rows)}</tbody></table>',
        unsafe_allow_html=True,
    )


def recommendations_render(recs: list[dict]) -> None:
    """recs: list of {icon, title, description, savings_gib?: float}."""
    if not recs:
        st.markdown(
            '<div class="rec-item"><div class="rec-icon" style="background:rgba(61,220,151,0.15); color:#3ddc97; border-color:rgba(61,220,151,0.4);">✓</div>'
            '<div class="rec-body"><div class="rec-title">Configuration looks good.</div>'
            '<div class="rec-desc">No changes needed — fits comfortably.</div></div></div>',
            unsafe_allow_html=True,
        )
        return
    for r in recs:
        sav = ""
        if r.get("savings_gib"):
            sav = f'<div class="rec-savings">~{r["savings_gib"]:.1f} GiB saved</div>'
        st.markdown(
            f'<div class="rec-item">'
            f'<div class="rec-icon">{html.escape(r["icon"])}</div>'
            f'<div class="rec-body">'
            f'<div class="rec-title">{html.escape(r["title"])}</div>'
            f'<div class="rec-desc">{html.escape(r["description"])}</div>'
            f'{sav}'
            f'</div></div>',
            unsafe_allow_html=True,
        )
