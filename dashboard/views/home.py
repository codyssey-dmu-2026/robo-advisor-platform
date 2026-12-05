"""개요: 현재 모델의 핵심 성과와 추천 비중을 한 화면에."""

from collections import defaultdict

import pandas as pd
import streamlit as st

from core import api, charts
from core.assets import ASSET_CLASSES, DEFAULT_TICKERS, asset_class
from core.ui import (
    comparison_series,
    flow,
    load,
    num,
    page_header,
    panel,
    pct,
    perf_entries,
    props,
    strategy_label,
    table_view,
    window_label,
)

perf = load(api.performance)
page_header(
    "포트폴리오 개요",
    "강화학습 자산배분 · 에이전트 리서치 · 설명 가능성(XAI)을 한눈에",
    data_mode=perf.get("data_mode") if perf else None,
)


def delta(value: float | None, base: float | None, *, percent: bool) -> str | None:
    """동일가중 대비 차이 문구 (비교할 수 없으면 표시하지 않음)."""
    if value is None or base is None:
        return None
    diff = value - base
    return f"{diff * 100:+.1f}%p" if percent else f"{diff:+.2f}"


if perf:
    entries = perf_entries(perf)
    model, base = entries["model"]["total"], entries["baseline"]["total"]
    series = perf["series"]
    period = f"{perf['windows'][0]['start']} ~ {perf['windows'][-1]['end']}"
    st.caption(
        f"현재 모델 `{perf['model_name']}` · Walk-Forward 테스트 {period} "
        "(구간마다 재학습, 거래비용 차감 후) · 아래 작은 숫자는 동일가중 대비 차이"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "누적 수익률 (4년)",
        pct(model["cumulative_return"], 1),
        delta(model["cumulative_return"], base["cumulative_return"], percent=True),
        icon=":material/trending_up:",
        border=True,
        chart_data=series["model"]["cumulative_return"][::5],
        chart_type="area",
        help="테스트 구간 4년을 이어 붙인 out-of-sample 누적 수익률",
    )
    k2.metric(
        "샤프 비율",
        num(model["sharpe"]),
        delta(model["sharpe"], base["sharpe"], percent=False),
        icon=":material/speed:",
        border=True,
        height="stretch",
        help="변동성 1단위당 수익. 높을수록 위험 대비 성과가 좋음",
    )
    k3.metric(
        "최대 낙폭 (MDD)",
        pct(-(model["mdd"] or 0), 1),
        delta(model["mdd"], base["mdd"], percent=True),
        delta_color="inverse",
        icon=":material/south_east:",
        border=True,
        chart_data=[-d for d in series["model"]["drawdown"][::5]],
        chart_type="area",
        help="고점 대비 최대 하락폭. Safe-Guard 한도는 -15%",
    )
    k4.metric(
        "VaR 95% (일간)",
        pct(-(model["var_95"] or 0), 2),
        delta(model["var_95"], base["var_95"], percent=True),
        delta_color="inverse",
        icon=":material/shield:",
        border=True,
        height="stretch",
        help="하루 동안 95% 확률로 이보다 크게 잃지 않는 손실 한도",
    )


# 시스템 처리 흐름: 각 단계의 실시간 상태 (Gateway /health)
try:
    services = api.health().get("services", {})
except api.ApiError:
    services = {}
agent = services.get("agentic_research", {})
rl = services.get("rl_engine", {})
evx = services.get("evaluation_xai", {})


def _state(info: dict) -> str:
    if not info:
        return "none"
    return "ok" if info.get("status") == "ok" else "bad"


def _count(info: dict, key: str, unit: str) -> str:
    value = info.get(key)
    return f"{value:,}{unit}" if isinstance(value, int) else "상태 확인 불가"


mdd_limit = rl.get("safeguard_mdd_limit")
flow(
    "AUTONOMY ACROSS THE INVESTMENT VALUE CHAIN",
    [
        ("데이터 수집", "가격·뉴스·공시 · 12개 자산", "none"),
        (
            "리서치 에이전트",
            f"RAG 문서 {_count(agent, 'vector_store_documents', '건')}",
            _state(agent),
        ),
        (
            "리스크 태그",
            f"위험 이벤트 {_count(agent, 'risk_tag_count', '건')}",
            _state(agent),
        ),
        ("PPO 자산배분", rl.get("model_name") or "모델 상태 확인 불가", _state(rl)),
        (
            "Safe-Guard",
            (
                f"MDD 한도 {mdd_limit:.0%} · 리스크 태그 축소"
                if isinstance(mdd_limit, (int, float))
                else "MDD 한도 · 리스크 태그 축소"
            ),
            _state(rl),
        ),
        ("평가 · XAI", "백테스트 · SHAP · ANOVA", _state(evx)),
    ],
)

left, right = st.columns([3, 2], gap="medium")
if perf:
    with (
        left,
        panel(
            "누적 수익률 비교 · 4년 연결",
            icon="show_chart",
            note="현재 모델 · 동일가중 · S&P500, 거래비용 차감 후",
            accent=True,
        ),
    ):
        lines = comparison_series(perf, "cumulative_return")
        colors = charts.color_map(list(lines))
        # 오른쪽 열(모델 프로필 + 자산군 비중)과 높이를 맞춘다
        charts.show(charts.line(lines, colors=colors, height=462), key="home_line")
        table_view(
            pd.DataFrame(
                [{"전략": name, "누적 수익률": y[-1]} for name, (_, y) in lines.items()]
            ),
            column_config={
                "누적 수익률": st.column_config.NumberColumn(format="percent")
            },
        )

with right, panel("모델 프로필", icon="memory", tone="gray", note="서빙 중인 PPO 정책"):
    source = rl.get("model_source") or {}
    origin = (
        f"MLflow v{source['version']}"
        if source.get("source") == "mlflow" and source.get("version")
        else (source.get("source") or "-")
    )
    props(
        [
            ("모델", (perf or {}).get("model_name") or rl.get("model_name") or "-"),
            ("출처", origin),
            ("보상 함수", strategy_label((perf or {}).get("strategy"))),
            ("시드", (perf or {}).get("seed") or "-"),
            ("벤치마크", (perf or {}).get("benchmark") or "-"),
            ("데이터 기준일", str(rl.get("as_of_max") or "-")[:10]),
        ],
        cols=3,
    )

with (
    right,
    panel(
        "현재 추천 비중 · 자산군",
        icon="donut_large",
        tone="green",
        count=f"{len(DEFAULT_TICKERS)}개 자산",
    ),
):
    opt = load(api.optimize, tuple(DEFAULT_TICKERS), True, None)
    if opt:
        by_class = defaultdict(float)
        for ticker, w in opt.get("weights", {}).items():
            by_class[asset_class(ticker)] += w
        labels = [c for c in ASSET_CLASSES if c in by_class]
        charts.show(
            charts.donut(
                labels,
                [by_class[c] for c in labels],
                colors=charts.color_map(ASSET_CLASSES),
                center="12개 자산",
                height=290,
            ),
            key="home_donut",
        )
        if opt.get("status") != "ok":
            st.caption(":material/info: RL 서버 장애로 동일 비중을 표시 중입니다.")
        elif opt.get("decision_date"):
            note = f"{opt['decision_date']} 장 마감 후 결정"
            if opt.get("risk_override_applied"):
                cut = len(opt["risk_guard"]["adjustments"])
                note += f" · 리스크 태그 Safe-Guard가 {cut}개 자산 비중 축소"
            st.caption(note)

# 2행: 현재 모델의 낙폭 추이와 연도별(Walk-Forward 구간별) 성과
if perf:
    left, right = st.columns([3, 2], gap="medium")
    with left, panel("낙폭 추이 · 현재 모델", icon="south_east", tone="orange"):
        limit = perf.get("mdd_limit") or 0.15
        charts.show(
            charts.underwater(
                series["dates"], series["model"]["drawdown"], limit=limit, height=260
            ),
            key="home_underwater",
        )
        st.caption(
            f"고점 대비 하락률. 빨간 선은 MDD Safe-Guard 한도(-{limit:.0%})입니다."
        )
    with (
        right,
        panel(
            "연도별 성과 · 현재 모델",
            icon="calendar_month",
            tone="violet",
            count=f"{len(entries['model'].get('windows', []))}개 구간",
        ),
    ):
        rows = []
        for w in entries["model"].get("windows", []):
            m = w.get("metrics", {})
            rows.append(
                {
                    "테스트 연도": window_label(perf, w["window"]),
                    "누적 수익률": m.get("cumulative_return"),
                    "샤프": m.get("sharpe"),
                    "MDD": -(m.get("mdd") or 0),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "누적 수익률": st.column_config.NumberColumn(format="percent"),
                "샤프": st.column_config.NumberColumn(format="%.2f"),
                "MDD": st.column_config.NumberColumn(format="percent"),
            },
        )
        st.caption("구간마다 그 이전 데이터로만 재학습한 out-of-sample 결과입니다.")
