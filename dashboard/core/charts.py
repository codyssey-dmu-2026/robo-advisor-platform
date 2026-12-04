"""Plotly 차트 공통 스타일 (Blueprint 디자인 토큰 기반).

색 규칙 (데이터 시각화 가이드):
- 범주(전략·자산군)는 Blueprint 확장 색상에서 고른 팔레트를 정해진 순서로 사용하고, 같은 대상은 같은 색
  (라이트·다크 모두 색각 이상 구분 검증 통과. 라이트의 금색만 흰 배경 대비 3:1 미만이라 '표로 보기'로 보완)
- 상태(정상/주의/위험)는 범주 팔레트와 겹치지 않는 Blueprint intent 단계만 쓰고 항상 아이콘·문구와 함께 표시
- 양수/음수(SHAP 기여도)는 파랑↔빨강 발산 팔레트
- 선 2px, 격자는 옅은 실선, 막대 끝은 Blueprint처럼 거의 각지게(2px), 모든 차트는 '표로 보기'를 함께 제공
"""

from dataclasses import dataclass, field

import plotly.graph_objects as go
import streamlit as st

# 고정폭 글꼴은 영문만 있는 라벨(상태 태그 등)에만 쓴다. 한글이 섞이면 고정폭 공백 때문에 간격이 벌어짐
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace"
# 차트 글자(축 눈금·범례·값 라벨)는 한글이 섞이므로 본문과 같은 Pretendard
SANS = "'Pretendard Variable', Pretendard, 'Malgun Gothic', system-ui, sans-serif"


@dataclass(frozen=True)
class Palette:
    series: tuple[str, ...]
    surface: str
    ink: str
    ink_secondary: str
    muted: str
    grid: str
    axis: str
    positive: str
    negative: str
    neutral: str
    status: dict[str, str] = field(default_factory=dict)
    # 이 색 위에 올리는 글씨는 흰색 대신 어두운 색 (밝은 노랑 계열)
    light_fills: tuple[str, ...] = ()


LIGHT = Palette(
    series=(
        "#2d72d2",  # blue3
        "#c87619",  # orange3
        "#00a396",  # turquoise3
        "#cd4246",  # red3
        "#d1980b",  # gold3
        "#db2c6f",  # rose3
        "#7961db",  # indigo3
        "#29a634",  # forest3
    ),
    surface="#ffffff",
    ink="#1c2127",
    ink_secondary="#404854",
    muted="#5f6b7c",
    grid="#e5e8eb",
    axis="#c5cbd3",
    positive="#2d72d2",
    negative="#cd4246",
    neutral="#c5cbd3",
    status={
        "good": "#1c6e42",  # green2
        "warning": "#935610",  # orange2
        "serious": "#b83211",  # vermilion2
        "critical": "#ac2f33",  # red2
    },
    light_fills=("#d1980b",),
)
DARK = Palette(
    series=(
        "#4c90f0",  # blue4
        "#c87619",  # orange3
        "#00a396",  # turquoise3
        "#d65a5e",  # red3~4 사이 (다크 밝기 범위 맞춤)
        "#c99000",  # gold3를 다크 밝기 범위로 조정
        "#f5498b",  # rose4
        "#9881f3",  # indigo4
        "#29a634",  # forest3
    ),
    surface="#252a31",
    ink="#f6f7f9",
    ink_secondary="#d3d8de",
    muted="#abb3bf",
    grid="#2f343c",
    axis="#404854",
    positive="#4c90f0",
    negative="#e76a6e",
    neutral="#404854",
    status={
        "good": "#32a467",  # green4
        "warning": "#fbb360",  # orange5
        "serious": "#eb6847",  # vermilion4
        "critical": "#fa999c",  # red5
    },
    light_fills=("#c99000",),
)


def status_color(level: str) -> str:
    """상태색 (good/warning/serious/critical). 테마에 맞는 단계를 돌려준다."""
    return palette().status[level]


def palette() -> Palette:
    """현재 사용자가 보고 있는 테마(라이트/다크)에 맞는 팔레트."""
    try:
        return DARK if st.context.theme.type == "dark" else LIGHT
    except Exception:
        return LIGHT


def color_map(categories: list[str]) -> dict[str, str]:
    """범주 → 색. 순서가 고정된 목록을 받아 같은 범주는 항상 같은 색이 되게 한다."""
    p = palette()
    return {c: p.series[i % len(p.series)] for i, c in enumerate(categories)}


def style(
    fig: go.Figure,
    *,
    height: int = 360,
    percent_y: bool = False,
    hover: str = "x unified",
) -> go.Figure:
    p = palette()
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, color=p.ink_secondary, size=12),
        hovermode=hover,
        hoverlabel=dict(
            bgcolor=p.surface,
            bordercolor=p.axis,
            font=dict(family=SANS, color=p.ink, size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
        ),
    )
    # automargin: 축 라벨 길이에 맞춰 여백을 자동 확보 (라벨 잘림 방지)
    fig.update_xaxes(
        showgrid=False,
        linecolor=p.axis,
        tickfont=dict(family=SANS, color=p.muted, size=11),
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=p.grid,
        gridwidth=1,
        linecolor=p.axis,
        tickfont=dict(family=SANS, color=p.muted, size=11),
        zeroline=False,
        automargin=True,
    )
    if percent_y:
        fig.update_yaxes(tickformat=".1%")
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(
        fig, width="stretch", theme=None, key=key, config={"displaylogo": False}
    )


def line(
    series: dict[str, tuple[list, list]],
    *,
    colors: dict[str, str],
    percent_y: bool = True,
    height: int = 360,
):
    """여러 시계열 선 차트. 끝점에만 값 라벨을 달아 색에만 의존하지 않게 한다."""
    p = palette()
    fig = go.Figure()
    for name, (x, y) in series.items():
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=name,
                mode="lines",
                line=dict(width=2, color=colors[name]),
                hovertemplate="%{y:.2%}" if percent_y else "%{y:,.2f}",
            )
        )
    # 끝점 값 라벨: 값이 가까우면 위아래로 벌려 겹치지 않게 한다
    ends = sorted(
        ((x[-1], y[-1]) for x, y in series.values() if x and y[-1] is not None),
        key=lambda end: end[1],
    )
    values = [v for x, y in series.values() for v in y if v is not None]
    low = min(values) if values else 0.0
    span = (max(values) - low) if values else 0.0
    # 값의 화면 위치(픽셀 근사)를 아래부터 차례로 쌓아, 앞 라벨과 14px 이상 떨어뜨린다
    pixels = max(height - 120, 60) / span if span > 0 else 0.0
    shifts, previous = [], None
    for _, value in ends:
        position = (value - low) * pixels
        placed = position if previous is None else max(position, previous + 14)
        shifts.append(placed - position)
        previous = placed
    for (end_x, end_y), shift in zip(ends, shifts):
        fig.add_annotation(
            x=end_x,
            y=end_y,
            text=f"{end_y:+.1%}" if percent_y else f"{end_y:,.2f}",
            showarrow=False,
            xanchor="left",
            xshift=6,
            yshift=shift,
            font=dict(color=p.ink, size=12),
        )
    style(fig, height=height, percent_y=percent_y)
    fig.update_layout(margin=dict(r=56))
    return fig


def underwater(x: list, drawdown: list, *, limit: float = 0.15, height: int = 300):
    """낙폭(underwater) 차트. 0 아래로 내려가며, Safe-Guard 한도선을 라벨과 함께 표시."""
    p = palette()
    neg = [-d if d is not None else None for d in drawdown]
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=neg,
            mode="lines",
            fill="tozeroy",
            name="낙폭",
            line=dict(width=2, color=p.series[0]),
            fillcolor=_alpha(p.series[0], 0.18),
            hovertemplate="낙폭 %{y:.2%}<extra></extra>",
        )
    )
    fig.add_hline(
        y=-limit,
        line=dict(color=status_color("critical"), width=1.5),
        annotation_text=f"⚠ Safe-Guard 한도 -{limit:.0%}",
        annotation_position="bottom left",
        annotation_font=dict(color=status_color("critical"), size=12),
    )
    style(fig, height=height, percent_y=True)
    lowest = min([v for v in neg if v is not None] + [-limit])
    fig.update_yaxes(range=[lowest * 1.15, 0.005])
    fig.update_layout(showlegend=False)
    return fig


def stacked_area(
    x: list, groups: dict[str, list], *, colors: dict[str, str], height: int = 320
):
    fig = go.Figure()
    for name, y in groups.items():
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=name,
                mode="lines",
                stackgroup="w",
                line=dict(width=0.5, color=colors[name]),
                fillcolor=_alpha(colors[name], 0.85),
                hovertemplate="%{y:.1%}",
            )
        )
    style(fig, height=height, percent_y=True)
    fig.update_yaxes(range=[0, 1])
    return fig


def hbar(
    labels: list[str],
    values: list[float],
    *,
    height: int | None = None,
    percent: bool = True,
    digits: int = 2,
):
    """정렬된 가로 막대 (단일 계열이라 한 가지 색). 값은 막대 끝 바깥에 표시."""
    p = palette()
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=p.series[0], cornerradius=2),
            text=[f"{v:.1%}" if percent else f"{v:,.{digits}f}" for v in values],
            textposition="outside",
            textfont=dict(color=p.ink),
            cliponaxis=False,
            hovertemplate=(
                "%{y}: %{x:.2%}<extra></extra>"
                if percent
                else f"%{{y}}: %{{x:,.{digits + 1 if digits else 0}f}}<extra></extra>"
            ),
        )
    )
    style(fig, height=height or max(220, 30 * len(labels) + 60), hover="closest")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_layout(bargap=0.35, margin=dict(r=48), showlegend=False)
    return fig


def date_bars(x: list, values: list[float], *, name: str, height: int = 260):
    """날짜별 세로 막대 (단일 계열이라 한 가지 색). 값이 있는 날만 막대가 선다."""
    p = palette()
    fig = go.Figure(
        go.Bar(
            x=x,
            y=values,
            name=name,
            marker=dict(color=p.series[0], cornerradius=2),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{name} %{{y:.1%}}<extra></extra>",
        )
    )
    style(fig, height=height, percent_y=True, hover="closest")
    fig.update_xaxes(type="date")
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(showlegend=False, bargap=0.2)
    return fig


def grouped_bar(
    x: list[str],
    groups: dict[str, list[float | None]],
    *,
    colors: dict[str, str],
    percent: bool,
    height: int = 340,
):
    """구간(x)별로 전략을 나란히 비교. 막대 사이 2px 간격, 끝 모서리 4px."""
    p = palette()
    fig = go.Figure()
    for name, values in groups.items():
        fig.add_trace(
            go.Bar(
                x=x,
                y=values,
                name=name,
                marker=dict(
                    color=colors[name],
                    cornerradius=2,
                    line=dict(color=p.surface, width=2),
                ),
                hovertemplate=f"{name} %{{x}}: "
                + ("%{y:.2%}" if percent else "%{y:.3f}")
                + "<extra></extra>",
            )
        )
    style(fig, height=height, percent_y=percent, hover="closest")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
    fig.add_hline(y=0, line=dict(color=p.axis, width=1))
    return fig


def donut(
    labels: list[str],
    values: list[float],
    *,
    colors: dict[str, str],
    center: str = "",
    height: int = 300,
):
    """구성비 도넛 (6개 이하 범주에서만 사용)."""
    p = palette()
    fills = [colors[label] for label in labels]
    # 노란 계열 위에는 흰 글씨 대비가 부족하므로 검정 글씨
    ink = ["#1c2127" if f in p.light_fills else "#ffffff" for f in fills]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            sort=False,
            direction="clockwise",
            marker=dict(colors=fills, line=dict(color=p.surface, width=2)),
            textinfo="percent",
            textfont=dict(color=ink),
            hovertemplate="%{label}: %{percent}<extra></extra>",
        )
    )
    fig.add_annotation(text=center, showarrow=False, font=dict(size=15, color=p.ink))
    style(fig, height=height, hover="closest")
    fig.update_layout(
        legend=dict(orientation="v", y=0.5, yanchor="middle", x=1.02, xanchor="left"),
        margin=dict(t=8),
    )
    return fig


def waterfall(
    base: float, labels: list[str], contributions: list[float], *, height: int = 360
):
    """SHAP 기여도: 기준 비중 → 피처 그룹별 기여 → 예측 비중."""
    p = palette()
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["absolute", *["relative"] * len(contributions), "total"],
            x=["기준 비중", *labels, "예측 비중"],
            y=[base, *contributions, 0],
            text=[
                f"{base:.2%}",
                *[f"{c:+.2%}" for c in contributions],
                f"{base + sum(contributions):.2%}",
            ],
            textposition="outside",
            textfont=dict(color=p.ink),
            connector=dict(line=dict(color=p.axis, width=1)),
            increasing=dict(marker=dict(color=p.positive)),
            decreasing=dict(marker=dict(color=p.negative)),
            totals=dict(marker=dict(color=p.muted)),
            hovertemplate="%{x}: %{y:+.3%}<extra></extra>",
            cliponaxis=False,
        )
    )
    style(fig, height=height, percent_y=True, hover="closest")
    fig.update_yaxes(tickformat=".1%")
    fig.update_layout(showlegend=False)
    return fig


def gauge(value: float, *, limit: float, title: str, height: int = 220):
    """한도 대비 현재 수준 게이지. 색은 상태색(정상/주의/위험)으로만 쓰고 제목에 상태 문구를 함께 둔다."""
    p = palette()
    ratio = value / limit if limit else 0
    color = (
        status_color("good")
        if ratio < 0.6
        else status_color("warning") if ratio < 1 else status_color("critical")
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value * 100,
            number=dict(suffix="%", valueformat=".2f", font=dict(color=p.ink, size=30)),
            title=dict(text=title, font=dict(color=p.ink_secondary, size=14)),
            gauge=dict(
                axis=dict(
                    range=[0, max(limit * 100 * 1.25, value * 100 * 1.1)],
                    ticksuffix="%",
                    tickcolor=p.muted,
                    tickfont=dict(family=SANS, color=p.muted, size=11),
                ),
                bar=dict(color=color, thickness=0.28),
                bgcolor=p.grid,
                borderwidth=0,
                threshold=dict(
                    line=dict(color=status_color("critical"), width=3),
                    thickness=0.85,
                    value=limit * 100,
                ),
            ),
        )
    )
    fig.update_layout(
        height=height, margin=dict(l=18, r=18, t=48, b=8), paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def forest(
    labels: list[str],
    means: list[float],
    lows: list[float],
    highs: list[float],
    *,
    height: int = 260,
):
    """평균 차이와 95% 신뢰구간. 0선을 기준으로 유의성을 읽는다."""
    p = palette()
    fig = go.Figure(
        go.Scatter(
            x=means,
            y=labels,
            mode="markers",
            marker=dict(
                size=10, color=p.series[0], line=dict(color=p.surface, width=2)
            ),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[h - m for h, m in zip(highs, means)],
                arrayminus=[m - lo for m, lo in zip(means, lows)],
                color=p.series[0],
                thickness=2,
                width=6,
            ),
            hovertemplate="%{y}<br>평균 차이 %{x:.3%}<extra></extra>",
        )
    )
    # 구간이 0을 포함하는지가 핵심이므로 0이 항상 축 안쪽에 보이도록 범위를 잡는다
    lo, hi = min(0.0, *lows), max(0.0, *highs)
    pad = (hi - lo) * 0.12 or 0.001
    fig.add_vline(
        x=0,
        line=dict(color=p.axis, width=1, dash="dot"),
        annotation_text="0 (차이 없음)",
        annotation_position="top",
        annotation_font=dict(size=11, color=p.muted),
    )
    style(fig, height=height, hover="closest")
    fig.update_xaxes(
        tickformat=".2%", showgrid=True, gridcolor=p.grid, range=[lo - pad, hi + pad]
    )
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_layout(showlegend=False)
    return fig


def _alpha(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
