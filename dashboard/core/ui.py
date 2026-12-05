"""화면 공통 부품: 페이지 머리말, 패널, 상태 배지, 오류·빈 상태 카드, 숫자 형식, 면책 조항."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from core.api import ApiError
from core.assets import asset_name

DISCLAIMER = (
    "본 시스템은 교육 목적으로 개발되었으며 실제 투자 조언이나 자문에 사용할 수 없습니다. "
    "백테스팅 및 시뮬레이션 성과는 미래의 수익을 보장하지 않습니다."
)

SERVICE_LABELS = {
    "evaluation_xai": ("평가·XAI", "백테스트 · SHAP · ANOVA"),
    "agentic_research": ("에이전트 리서치", "LangGraph RAG"),
    "rl_engine": ("강화학습 엔진", "PPO 포트폴리오"),
}

METRIC_LABELS = {
    "cumulative_return": ("누적 수익률", "pct"),
    "cagr": ("CAGR", "pct"),
    "annualized_volatility": ("연환산 변동성", "pct"),
    "var_95": ("VaR 95%", "pct"),
    "cvar_95": ("CVaR 95%", "pct"),
    "mdd": ("MDD", "pct"),
    "sharpe": ("샤프", "num"),
    "sortino": ("소르티노", "num"),
    "calmar": ("칼마", "num"),
    "alpha": ("알파", "pct"),
    "beta": ("베타", "num"),
    "information_ratio": ("정보비율", "num"),
}

STRATEGY_LABELS = {
    "equal_weight": "동일가중",
    "mvo": "MVO (평균-분산)",
    "ppo": "PPO 강화학습",
    # rl-engine 실제 백테스트 전략 이름
    "EqualWeight": "동일가중",
    "SPY": "S&P500 (SPY)",
    "PPO-simple": "PPO · 단순 수익률",
    "PPO-sharpe": "PPO · 샤프",
    "PPO-mdd_l0.5": "PPO · MDD 페널티 λ0.5",
    "PPO-mdd_l1.0": "PPO · MDD 페널티 λ1.0",
    "PPO-mdd_l5.0": "PPO · MDD 페널티 λ5.0",
}


# agentic-research RiskTag의 위험 유형 (risk/taxonomy.py의 RiskType)
RISK_TYPE_LABELS = {
    "price_shock": "급등락",
    "earnings_shock": "실적 쇼크",
    "regulation": "규제 변경",
    "litigation": "소송",
    "geopolitical": "지정학",
    "macro_rate": "금리·거시",
}


def risk_type_label(risk_type: str | None) -> str:
    return RISK_TYPE_LABELS.get(risk_type or "", risk_type or "-")


def risk_tag_table(tags: list[dict]) -> None:
    """리스크 태그 목록 표. 위험 점수 = 심각도 × 신뢰도, 출처는 원문 링크.

    Safe-Guard 응답의 태그(applied 포함)와 리서치 응답의 태그를 모두 받는다.
    """
    rows = []
    for t in tags:
        row = {
            "자산": asset_name(t["asset_id"]),
            "유형": risk_type_label(t.get("risk_type")),
            "위험 점수": float(t["severity"]) * float(t["confidence"]),
            "심각도": t["severity"],
            "신뢰도": t["confidence"],
            "유효 기간": f"{str(t['available_at'])[:10]} ~ {str(t['expires_at'])[:10]}",
            "출처": t["source_url"],
        }
        if "applied" in t:
            row["비중 반영"] = "반영" if t["applied"] else "기준 미만"
        rows.append(row)
    bar = st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "위험 점수": bar,
            "심각도": bar,
            "신뢰도": bar,
            "출처": st.column_config.LinkColumn(display_text="원문"),
        },
    )


def perf_label(entry: dict) -> str:
    """성과 비교용 이름. 현재 모델은 시드를, 다른 보상 함수는 시드 평균임을 표시."""
    name = strategy_label(entry["strategy"])
    if entry["kind"] == "model":
        return f"{name} (현재 모델)"
    if entry["kind"] == "variant":
        return f"{name} (시드 평균)"
    return name


def perf_entries(perf: dict) -> dict[str, dict]:
    """현재 모델(model)·동일가중(baseline)·벤치마크(benchmark) 항목."""
    return {e["kind"]: e for e in perf["strategies"] if e["kind"] != "variant"}


def comparison_series(perf: dict, field: str) -> dict[str, tuple[list, list]]:
    """현재 모델·동일가중·벤치마크의 4년 연결 시계열 (field: cumulative_return/drawdown)."""
    entries = perf_entries(perf)
    keys = {"model": "model", "equal_weight": "baseline", "benchmark": "benchmark"}
    series = perf["series"]
    return {
        perf_label(entries[kind]): (series["dates"], series[key][field])
        for key, kind in keys.items()
    }


def window_label(perf: dict, window: int) -> str:
    """Walk-Forward 구간 번호를 테스트 연도로 표시."""
    for w in perf.get("windows", []):
        if w["window"] == window:
            return f"{w['start'][:4]}년"
    return f"구간 {window}"


def _crumb_class(i: int, n: int) -> str:
    """경로 조각의 CSS 클래스: 첫 조각(영문 루트)은 고정폭, 마지막은 현재 페이지."""
    return "bp-root" if i == 0 else ("bp-here" if i == n - 1 else "")


def page_header(title: str, subtitle: str, *, data_mode: str | None = None) -> None:
    """1px 줄 + 경로(브레드크럼) + 큰 얇은 제목, 오른쪽에 설명과 데이터 출처 배지.

    경로의 메뉴 그룹 이름은 app.py가 st.session_state["nav_section"]에 넣어 둔다.
    """
    section = st.session_state.get("nav_section") or ""
    crumbs = ["ROBO-ADVISOR", *([section] if section else []), title]
    crumb_html = '<span class="bp-sep">/</span>'.join(
        f'<span class="{_crumb_class(i, len(crumbs))}">{escape(c)}</span>'
        for i, c in enumerate(crumbs)
    )
    # 왼쪽: 경로 + 큰 얇은 제목, 오른쪽: 설명 + 데이터 출처 배지 (둘 다 위쪽 1px 줄)
    # 제목·설명은 코드에 고정된 문자열이지만 HTML로 넣으므로 이스케이프한다
    left, right = st.columns(2, gap="large")
    left.html(
        f'<div class="bp-hero"><div class="bp-crumbs">{crumb_html}</div>'
        '<div class="bp-title" role="heading" aria-level="1">'
        f"{escape(title)}</div></div>"
    )
    right.html(
        f'<div class="bp-hero"><div class="bp-subtitle">{escape(subtitle)}</div></div>'
    )
    with right:
        badge_row(data_mode)


def badge_row(data_mode: str | None) -> None:
    """데이터 출처 배지 (실데이터·잠정·DEMO)."""
    with st.container(horizontal=True, horizontal_alignment="right"):
        if data_mode == "synthetic":
            st.badge(
                "DEMO · 합성 데이터",
                icon=":material/science:",
                color="orange",
                help="실제 시장 데이터·학습된 PPO 모델 결과가 아닌 평가 파이프라인 검증용 합성 데이터입니다.",
            )
        elif data_mode == "real":
            st.badge("실데이터", icon=":material/verified:", color="green")
        elif data_mode == "imported_unverified":
            st.badge(
                "실데이터 · 잠정",
                icon=":material/pending_actions:",
                color="blue",
                help="rl-engine의 실제 결과를 evaluation-xai가 분석한 잠정 결과입니다. "
                "가격·환율·무위험수익률·시장별 시각 등 최종 평가 조건 검증이 남아 있습니다.",
            )


@contextmanager
def panel(
    title: str,
    *,
    icon: str = "insights",
    tone: str = "blue",
    count: int | str | None = None,
    note: str | None = None,
    accent: bool = False,
) -> Iterator[None]:
    """관제실 스타일 패널: 색 아이콘 타일 + 제목 + 개수 배지 + 한 줄 설명이 있는 머리 막대.

    icon은 Material Symbols 이름(예: "monitoring"), tone은 blue·orange·green·violet·gray.
    accent=True면 위쪽에 주황 테두리를 둘러 핵심 패널임을 표시한다.
    제목은 st.markdown으로 그려서 화면 텍스트로도 남긴다 (테스트·스크린리더가 읽을 수 있게).
    """
    badge = (
        f'<span class="bp-count">{escape(str(count))}</span>'
        if count is not None
        else ""
    )
    sub = f'<div class="bp-panel-note">{escape(note)}</div>' if note else ""
    with st.container(border=True):
        st.markdown(
            f'<div class="bp-panel-head{" accent" if accent else ""}">'
            f'<span class="bp-tile {escape(tone)}" aria-hidden="true">'
            f"{escape(icon)}</span>"
            f'<div><div class="bp-panel-title">{escape(title)}</div>{sub}</div>'
            f"{badge}</div>",
            unsafe_allow_html=True,
        )
        yield


def props(items: list[tuple[str, str]], *, cols: int = 3) -> None:
    """ "라벨 · 값" 속성 표. 값은 API 응답일 수 있으므로 이스케이프한다."""
    cells = "".join(
        f'<div class="bp-prop"><div class="bp-prop-key">{escape(k)}</div>'
        f'<div class="bp-prop-val">{escape(str(v))}</div></div>'
        for k, v in items
    )
    st.html(f'<div class="bp-props" style="--cols:{int(cols)}">{cells}</div>')


def flow(title: str, steps: list[tuple[str, str, str]]) -> None:
    """화살표로 이은 처리 흐름 띠. steps는 (이름, 설명, 상태 ok·bad·none) 목록."""
    parts = []
    for i, (name, desc, state) in enumerate(steps):
        if i:
            parts.append('<div class="bp-arrow" aria-hidden="true">→</div>')
        parts.append(
            f'<div class="bp-step"><div class="bp-step-name">'
            f'<span class="bp-step-dot {escape(state)}"></span>{escape(name)}</div>'
            f'<div class="bp-step-desc">{escape(desc)}</div></div>'
        )
    st.html(
        f'<div class="bp-flow-title">← {escape(title)} →</div>'
        f'<div class="bp-flow" role="list">{"".join(parts)}</div>'
    )


def load(fn: Callable[..., Any], *args, spinner: str = "불러오는 중…") -> Any | None:
    """API 호출을 감싸 실패 시 안내 카드를 보여주고 None을 돌려준다."""
    try:
        with st.spinner(spinner):
            return fn(*args)
    except ApiError as error:
        error_card(error)
        return None


def error_card(error: ApiError) -> None:
    with st.container(border=True):
        st.markdown(f"**:material/cloud_off: {error.message}**")
        if error.hint:
            st.caption(error.hint)


def empty_state(
    title: str, body: str, icon: str = ":material/hourglass_empty:"
) -> None:
    with st.container(border=True):
        st.markdown(f"**{icon} {title}**")
        st.caption(body)


def table_view(df: pd.DataFrame, *, label: str = "표로 보기", **kwargs) -> None:
    """차트와 같은 값을 표로도 제공 (색만으로 값을 읽지 않도록)."""
    with st.expander(label, icon=":material/table_view:"):
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)


def pct(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}%}" if signed else f"{value:.{digits}%}"


def num(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def metric_value(run: dict, key: str) -> float | None:
    """evaluation-xai 지표는 {value, status, reason} 형태. 계산 불가 값은 None으로 둔다(0으로 바꾸지 않음)."""
    item = run.get("metrics", {}).get(key)
    if isinstance(item, dict):
        return item.get("value")
    return item


def strategy_label(strategy: str | None) -> str:
    return STRATEGY_LABELS.get(strategy or "", strategy or "-")


def run_label(bt: dict, run_id: str) -> str:
    """백테스트 실행 ID를 '전략 · 구간' 형태로 표시."""
    run = bt["runs"][run_id]
    return f"{strategy_label(run.get('strategy'))} · {run.get('fold_id', '-')}"


def evaluated_runs(bt: dict) -> list[tuple[str, dict]]:
    """지표가 계산된 백테스트 실행만 (전략, 구간) 순으로."""
    runs = [(k, v) for k, v in bt.get("runs", {}).items() if v.get("metrics")]
    return sorted(
        runs, key=lambda kv: (kv[1].get("strategy", ""), kv[1].get("fold_id", ""))
    )


def footer() -> None:
    st.divider()
    st.html(
        '<div class="bp-callout" role="note">'
        f"<b>금융 면책 조항</b> · {escape(DISCLAIMER)}</div>"
    )
