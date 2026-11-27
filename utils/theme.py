"""Shared Streamlit theming helpers so every page looks like one system."""
from __future__ import annotations

# Dark navy / charcoal palette with subtle blue accents.
COLORS = {
    "bg": "#0e1420",
    "panel": "#161d2b",
    "panel_alt": "#1d2638",
    "text": "#e6ecf5",
    "muted": "#8a97ab",
    "accent": "#3d7bd9",
    "accent_soft": "#5b8fe0",
    "good": "#2ea36b",
    "warn": "#d9a441",
    "bad": "#d95757",
    "grid": "#243049",
}

# Plotly template reused by every chart.
PLOTLY_LAYOUT = dict(
    paper_bgcolor=COLORS["panel"],
    plot_bgcolor=COLORS["panel"],
    font=dict(color=COLORS["text"], family="Inter, Segoe UI, sans-serif", size=13),
    margin=dict(l=50, r=25, t=45, b=40),
    xaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    yaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    colorway=[COLORS["accent"], COLORS["good"], COLORS["warn"],
              COLORS["bad"], COLORS["accent_soft"]],
)

_CSS = """
<style>
  .stApp { background-color: %(bg)s; }
  section[data-testid="stSidebar"] { background-color: %(panel)s; }
  h1, h2, h3, h4 { color: %(text)s; letter-spacing: .2px; }
  .iais-card {
      background: %(panel)s; border: 1px solid %(grid)s; border-radius: 12px;
      padding: 16px 18px; margin-bottom: 14px;
  }
  .iais-metric-label { color: %(muted)s; font-size: 12px; text-transform: uppercase;
      letter-spacing: .6px; }
  .iais-metric-value { color: %(text)s; font-size: 26px; font-weight: 600; }
  .iais-pill { display:inline-block; padding:3px 10px; border-radius:999px;
      font-size:12px; font-weight:600; }
  .iais-good { background:rgba(46,163,107,.15); color:%(good)s; border:1px solid %(good)s;}
  .iais-bad  { background:rgba(217,87,87,.15);  color:%(bad)s;  border:1px solid %(bad)s;}
  .iais-warn { background:rgba(217,164,65,.15); color:%(warn)s; border:1px solid %(warn)s;}
  .iais-muted{ background:rgba(138,151,171,.12);color:%(muted)s;border:1px solid %(muted)s;}
</style>
""" % COLORS


def inject(st) -> None:
    """Apply global CSS. Call once at the top of every page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def metric_card(st, label: str, value, help_text: str | None = None) -> None:
    html = (
        f'<div class="iais-card"><div class="iais-metric-label">{label}</div>'
        f'<div class="iais-metric-value">{value}</div>'
    )
    if help_text:
        html += f'<div class="iais-metric-label" style="margin-top:4px">{help_text}</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def pill(text: str, kind: str = "muted") -> str:
    """Return an HTML status pill. kind in {good,bad,warn,muted}."""
    return f'<span class="iais-pill iais-{kind}">{text}</span>'
