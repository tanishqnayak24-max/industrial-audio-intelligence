"""Reusable Plotly / Matplotlib figures, themed consistently."""
from __future__ import annotations

import numpy as np

from utils.theme import COLORS, PLOTLY_LAYOUT


def _apply(fig, height=320, title=None):
    fig.update_layout(**PLOTLY_LAYOUT, height=height, showlegend=True)
    if title:
        fig.update_layout(title=title)
    return fig


def waveform_fig(y: np.ndarray, sr: int):
    import plotly.graph_objects as go
    t = np.arange(len(y)) / sr
    fig = go.Figure(go.Scatter(x=t, y=y, mode="lines",
                               line=dict(color=COLORS["accent"], width=1)))
    fig.update_xaxes(title="Time (s)")
    fig.update_yaxes(title="Amplitude")
    return _apply(fig, height=240, title="Waveform")


def mel_fig(mel_db: np.ndarray):
    """mel_db: (n_mels, frames) already scaled 0..1."""
    import plotly.graph_objects as go
    fig = go.Figure(go.Heatmap(z=mel_db, colorscale="Viridis", showscale=True))
    fig.update_xaxes(title="Frame")
    fig.update_yaxes(title="Mel bin")
    return _apply(fig, height=260, title="Mel spectrogram")


def prob_bar(probs: dict):
    import plotly.graph_objects as go
    items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h",
                           marker_color=COLORS["accent"]))
    fig.update_xaxes(title="Probability", range=[0, 1])
    fig.update_layout(**PLOTLY_LAYOUT, height=max(220, 40 * len(labels)),
                      showlegend=False)
    return fig


def confusion_fig(cm, labels):
    import plotly.graph_objects as go
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, colorscale="Blues",
        text=cm, texttemplate="%{text}", showscale=True))
    fig.update_xaxes(title="Predicted")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return _apply(fig, height=380, title="Confusion matrix")


def roc_fig(curves: dict):
    """curves: {model_name: {'fpr': [...], 'tpr': [...]}}"""
    import plotly.graph_objects as go
    fig = go.Figure()
    for name, c in curves.items():
        if c:
            fig.add_trace(go.Scatter(x=c["fpr"], y=c["tpr"], mode="lines", name=name))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(dash="dash", color=COLORS["muted"]),
                             name="chance"))
    fig.update_xaxes(title="False positive rate")
    fig.update_yaxes(title="True positive rate")
    return _apply(fig, height=360, title="ROC curves")


def pr_fig(curves: dict):
    import plotly.graph_objects as go
    fig = go.Figure()
    for name, c in curves.items():
        if c:
            fig.add_trace(go.Scatter(x=c["recall"], y=c["precision"],
                                     mode="lines", name=name))
    fig.update_xaxes(title="Recall")
    fig.update_yaxes(title="Precision")
    return _apply(fig, height=360, title="Precision–Recall curves")


def score_timeline(log: list[dict]):
    import plotly.graph_objects as go
    if not log:
        return None
    t = [d["t"] for d in log]
    s = [d["score"] for d in log]
    thr = [d["threshold"] for d in log]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=s, mode="lines+markers", name="anomaly score",
                             line=dict(color=COLORS["accent"])))
    fig.add_trace(go.Scatter(x=t, y=thr, mode="lines", name="threshold",
                             line=dict(color=COLORS["bad"], dash="dash")))
    fig.update_xaxes(title="Segment #")
    fig.update_yaxes(title="Anomaly score")
    return _apply(fig, height=300, title="Anomaly score over time")


def metric_bars(data: dict, metric: str, title: str):
    """data: {model_name: value}"""
    import plotly.graph_objects as go
    names = list(data.keys())
    vals = [data[n] for n in names]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=COLORS["accent"]))
    fig.update_yaxes(title=metric, range=[0, 1])
    return _apply(fig, height=320, title=title)
