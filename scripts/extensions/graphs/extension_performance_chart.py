import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import argparse


def main():
    parser = argparse.ArgumentParser(description="Generate extension performance comparison chart")
    parser.add_argument(
        "--save_path",
        type=str,
        default="extension_performance_comparison.png",
        help="Path where the chart image will be saved (default: extension_performance_comparison.png)",
    )
    args = parser.parse_args()

    methods = [
        "Self-distill<br>(baseline)",
        "External teacher<br>(raw)",
        "Temp. opt.<br>(τₜ=2.0, τₛ=0.05)",
        "Adaptive temp.",
        "Filtered data<br>(τₜ=2.0, τₛ=0.05)",
        "MarginMSE",
    ]

    methods_short = ["Self-distill", "Ext. teacher", "Temp. opt.", "Adaptive", "Filtered", "MarginMSE"]

    bengali = [60.636, 61.057, 62.127, 62.050, 61.206, 55.324]
    swahili = [55.152, 57.419, 57.647, 57.486, 56.094, 51.003]
    telugu = [73.832, 74.170, 76.001, 75.939, 75.549, 68.666]
    averages = [63.207, 64.215, 65.258, 65.158, 64.283, 58.331]

    baseline_avg = averages[0]

    fig = make_subplots(rows=1, cols=2, column_widths=[0.65, 0.35], horizontal_spacing=0.12)

    fig.add_trace(
        go.Bar(
            name="Bengali (bn)",
            x=methods,
            y=bengali,
            marker=dict(color="#2E86AB", line=dict(color="black", width=0.5)),
            opacity=0.85,
            offsetgroup=0,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            name="Swahili (sw)",
            x=methods,
            y=swahili,
            marker=dict(color="#A23B72", line=dict(color="black", width=0.5)),
            opacity=0.85,
            offsetgroup=1,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            name="Telugu (te)",
            x=methods,
            y=telugu,
            marker=dict(color="#F18F01", line=dict(color="black", width=0.5)),
            opacity=0.85,
            offsetgroup=2,
        ),
        row=1,
        col=1,
    )

    colors = ["#06A77D" if i != 5 else "#C73E1D" for i in range(len(methods))]

    text_annotations = []
    for i, val in enumerate(averages):
        improvement = val - baseline_avg
        if i == 0:
            text_annotations.append(f"{val:.1f}")
        else:
            text_annotations.append(f"{val:.1f}<br>(+{improvement:.1f})")

    fig.add_trace(
        go.Bar(
            x=methods_short,
            y=averages,
            marker=dict(color=colors, line=dict(color="black", width=0.5)),
            opacity=0.85,
            showlegend=False,
            text=text_annotations,
            textposition="outside",
            textfont=dict(size=14, family="serif"),
            hovertemplate="<b>%{x}</b><br>Average nDCG@10: %{y:.1f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=[methods_short[0], methods_short[-1]],
            y=[baseline_avg, baseline_avg],
            mode="lines",
            line=dict(color="#555555", width=2, dash="dot"),
            opacity=0.8,
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    fig.add_annotation(
        x=5.5,
        y=baseline_avg,
        text="Baseline",
        showarrow=False,
        xshift=0,
        yshift=0,
        font=dict(size=14, color="#555555", family="serif", weight="bold"),
        xref="x2",
        yref="y2",
    )

    fig.update_layout(
        height=500,
        width=1400,
        font=dict(family="serif", size=14),
        plot_bgcolor="white",
        paper_bgcolor="white",
        barmode="group",
        bargap=0.15,
        bargroupgap=0.1,
        legend=dict(
            orientation="h",
            x=0.5,
            y=1.02,
            xanchor="center",
            yanchor="bottom",
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="black",
            borderwidth=1,
            font=dict(size=14),
        ),
        margin=dict(t=60, b=100, l=60, r=60),
    )

    fig.update_xaxes(
        title_text="<b>Fine-tuning Method</b>",
        title_font=dict(size=24),
        tickfont=dict(size=18),
        showgrid=False,
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=False,
        row=1,
        col=1,
    )

    fig.update_xaxes(
        tickfont=dict(size=18),
        showgrid=False,
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=False,
        row=1,
        col=2,
    )

    fig.update_yaxes(
        title_text="<b>nDCG@10</b>",
        title_font=dict(size=24),
        tickfont=dict(size=18),
        range=[45, 80],
        showgrid=True,
        gridwidth=0.5,
        gridcolor="lightgray",
        griddash="dash",
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=False,
        row=1,
        col=1,
    )

    fig.update_yaxes(
        title_text="<b>Average nDCG@10</b>",
        title_font=dict(size=24),
        tickfont=dict(size=18),
        range=[45, 82],
        showgrid=True,
        gridwidth=0.5,
        gridcolor="lightgray",
        griddash="dash",
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=False,
        row=1,
        col=2,
    )

    fig.write_image(args.save_path, width=1600, height=600, scale=2)
    print(f"Chart saved to {args.save_path}")


if __name__ == "__main__":
    main()
