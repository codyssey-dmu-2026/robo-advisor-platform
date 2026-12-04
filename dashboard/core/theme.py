"""Blueprint 스타일 화면 장식 (CSS 주입).

.streamlit/config.toml이 색·글꼴·모서리 같은 기본 토큰을 정하고, 여기서는 Streamlit 옵션으로는
바꿀 수 없는 부분만 다룬다.
- 페이지 머리말: 경로(브레드크럼) + 제목·설명 한 줄
- KPI(st.metric): 간격 없이 이어 붙인 띠, 작은 라벨, 같은 너비 숫자(tabular-nums)
- 상단 메뉴 막대, 상태 띠(서비스·모델·기준일), 패널 머리 막대, KPI 띠
- 본문 배경의 옅은 격자무늬, 탭·익스팬더·구분선 정리

색은 사용자가 보고 있는 테마(라이트/다크)에 맞춰 Blueprint 회색 단계에서 고른다.
CSS 선택자는 Streamlit 1.66의 data-testid 기준이다. 버전을 올리면 화면을 다시 확인해야 한다.
"""

from dataclasses import dataclass

import streamlit as st

from core.charts import MONO, palette

PRETENDARD_CSS = (
    "https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/"
    "dist/web/variable/pretendardvariable-dynamic-subset.min.css"
)
MONO_CSS = (
    "https://fonts.googleapis.com/css2?"
    "family=JetBrains+Mono:wght@400;500;600&display=swap"
)


# 패널(core.ui.panel) 상자: 머리 막대를 가진 세로 블록
PANEL_BOX = (
    '[data-testid="stVerticalBlock"]'
    ':has(> [data-testid="stElementContainer"] .bp-panel-head)'
)
# KPI 띠: st.metric이 들어 있는 가로 블록
KPI_ROW = (
    '[data-testid="stHorizontalBlock"]'
    ':has(> [data-testid="stColumn"] [data-testid="stMetric"])'
)


@dataclass(frozen=True)
class Surface:
    page: str  # 본문 배경
    panel: str  # 카드·KPI 배경
    panel_hover: str
    border: str
    border_strong: str
    ink: str
    muted: str
    accent: str  # 강조선 (Blueprint blue3/blue4)
    accent_bg: str  # 선택된 메뉴 배경
    grid_line: str  # 배경 격자


LIGHT_SURFACE = Surface(
    page="#ffffff",
    panel="#f6f7f9",  # light-gray5
    panel_hover="#edeff2",  # light-gray4
    border="#dce0e5",  # light-gray2
    border_strong="#c5cbd3",  # gray5
    ink="#1c2127",
    muted="#5f6b7c",  # gray1
    accent="#2d72d2",
    accent_bg="rgba(45, 114, 210, 0.10)",
    grid_line="rgba(17, 20, 24, 0.035)",
)
DARK_SURFACE = Surface(
    page="#1c2127",  # dark-gray1
    panel="#252a31",  # dark-gray2
    panel_hover="#2f343c",  # dark-gray3
    border="#383e47",  # dark-gray4
    border_strong="#404854",  # dark-gray5
    ink="#f6f7f9",
    muted="#abb3bf",  # gray4
    accent="#4c90f0",
    accent_bg="rgba(76, 144, 240, 0.16)",
    grid_line="rgba(255, 255, 255, 0.03)",
)


def surface() -> Surface:
    try:
        return DARK_SURFACE if st.context.theme.type == "dark" else LIGHT_SURFACE
    except Exception:
        return LIGHT_SURFACE


def _css(s: Surface) -> str:
    status = palette().status
    return f"""
<style>
/* 웹 글꼴: 한글 Pretendard, 숫자·라벨용 고정폭 JetBrains Mono (불러오지 못하면 시스템 글꼴) */
@import url("{PRETENDARD_CSS}");
@import url("{MONO_CSS}");
/* ── 본문: 옅은 격자무늬 배경, 위쪽 여백 축소 ───────────────────────── */
[data-testid="stAppViewContainer"] > [data-testid="stMain"] {{
  background-image:
    linear-gradient({s.grid_line} 1px, transparent 1px),
    linear-gradient(90deg, {s.grid_line} 1px, transparent 1px);
  background-size: 24px 24px;
}}
[data-testid="stMainBlockContainer"] {{
  /* 상단 메뉴 막대(약 3.75rem) 바로 아래부터. 화면 너비 전체를 쓰는 관제실 배치 */
  padding: 4.5rem 1.5rem 3rem;
  max-width: none;
}}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{
  gap: 0.75rem;
}}
[data-testid="stDecoration"] {{ display: none; }}

/* ── 상단 메뉴 막대 (st.navigation position="top") ──────────────────── */
[data-testid="stHeader"] {{
  background: {s.panel};
  border-bottom: 1px solid {s.border};
}}
[data-testid="stTopNavLink"] {{
  border-radius: 0 !important;
  border-bottom: 2px solid transparent;
  font-size: 0.88rem;
}}
[data-testid="stTopNavLink"][aria-current="page"] {{
  border-bottom-color: {s.accent};
  color: {s.accent};
  background: transparent;
}}

/* 상태 띠 (app.status_bar) */
.bp-statusbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem 1.25rem;
  font-size: 0.8rem;
  color: {s.ink};
  padding: 0.15rem 0;
}}
.bp-sb-item {{ display: inline-flex; align-items: center; gap: 0.4rem; }}
.bp-sb-item + .bp-sb-item {{
  border-left: 1px solid {s.border};
  padding-left: 1.25rem;
}}
.bp-sb-key {{
  font-family: {MONO};
  font-size: 0.66rem;
  letter-spacing: 0.08em;
  color: {s.muted};
}}
.bp-dot {{ width: 8px; height: 8px; display: inline-block; }}
.bp-dot.ok {{ background: {status["good"]}; }}
.bp-dot.bad {{ background: {status["critical"]}; }}

/* ── 제목: 작고 단단하게. 소제목은 아래 구분선 ───────────────────────── */
[data-testid="stMain"] h1 {{ letter-spacing: -0.01em; padding-bottom: 0.1rem; }}
[data-testid="stMain"] h2, [data-testid="stMain"] h3 {{
  border-bottom: 1px solid {s.border};
  padding-bottom: 0.45rem;
  margin-top: 0.6rem;
}}

/* 페이지 머리말 (core.ui.page_header) */
.bp-header {{ padding: 0.25rem 0 0; }}
.bp-crumbs {{
  font-size: 0.75rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: {s.muted};
  display: flex;
  gap: 0.5rem;
  align-items: center;
}}
.bp-crumbs .bp-sep {{ opacity: 0.5; }}
.bp-crumbs .bp-here {{ color: {s.accent}; }}
.bp-title-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.25rem 0.9rem;
  margin-top: 0.2rem;
}}
.bp-title {{ font-size: 1.4rem; font-weight: 600; color: {s.ink}; line-height: 1.25; }}
.bp-subtitle {{ color: {s.muted}; font-size: 0.85rem; }}

/* ── 패널 (core.ui.panel): 테두리 상자 맨 위를 가로지르는 머리 막대 ──── */
{PANEL_BOX} {{
  background: {s.page};
}}
.bp-panel-head {{
  display: flex;
  align-items: center;
  gap: 0.6rem;
  /* 상자 안쪽 여백(1rem)만큼 바깥으로 넓혀 테두리에 붙인다 */
  margin: calc(-1rem + 1px) calc(-1rem + 1px) 0.25rem;
  padding: 0.45rem 1rem;
  background: {s.panel};
  border-bottom: 1px solid {s.border};
  border-top: 2px solid {s.accent};
  font-size: 0.85rem;
  font-weight: 600;
  color: {s.ink};
}}
.bp-panel-id {{
  font-family: {MONO};
  font-size: 0.66rem;
  font-weight: 500;
  letter-spacing: 0.06em;
  color: {s.accent};
}}

/* ── KPI 카드 (st.metric) ─────────────────────────────────────────── */
[data-testid="stMetric"] {{
  background: {s.panel};
  padding: 0.7rem 0.9rem !important;
}}
/* 테두리 있는 KPI가 한 줄에 여러 개면 간격을 없애 주식 시세판 같은 띠로 잇는다 */
{KPI_ROW} {{
  gap: 0 !important;
  border-top: 2px solid {s.accent};
}}
{KPI_ROW}
  > [data-testid="stColumn"] + [data-testid="stColumn"] [data-testid="stMetric"] {{
  margin-left: -1px;
}}
/* 라벨은 한글이라 고정폭·자간 확대 대신 작은 굵은 글씨로 (영문 약어만 대문자 유지) */
[data-testid="stMetricLabel"] p {{
  font-size: 0.78rem !important;
  font-weight: 600;
  color: {s.muted};
}}
/* 숫자는 고정폭 대신 같은 너비 숫자(tabular-nums)로 자릿수를 맞춘다 (한글 단위가 섞여도 간격 유지) */
[data-testid="stMetricValue"] {{
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.01em;
}}
[data-testid="stMetricDelta"] {{
  font-variant-numeric: tabular-nums;
  font-size: 0.8rem;
}}

/* ── 탭: Blueprint처럼 밑줄형, 촘촘하게 ─────────────────────────────── */
[data-testid="stTabs"] [data-testid="stTab"] {{
  font-size: 0.85rem;
  padding: 0 0.25rem;
}}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {{
  color: {s.accent};
}}

/* ── 익스팬더·표: 평평한 패널 ───────────────────────────────────────── */
[data-testid="stExpander"] details {{ background: {s.panel}; }}
[data-testid="stExpander"] summary {{ font-size: 0.85rem; }}
[data-testid="stCaptionContainer"] code, .bp-mono {{ font-family: {MONO}; }}

.bp-tag {{
  /* 영문(UNKNOWN 등)은 고정폭, 한글(정상)은 Pretendard로 대체. 자간을 벌리지 않음 */
  font-family: {MONO}, 'Pretendard Variable', Pretendard, sans-serif;
  font-size: 0.68rem;
  text-transform: uppercase;
  padding: 0.05rem 0.4rem;
  border: 1px solid {s.border_strong};
  color: {s.muted};
}}
.bp-tag.ok {{ color: {status["good"]}; border-color: {status["good"]}; }}
.bp-tag.bad {{ color: {status["critical"]}; border-color: {status["critical"]}; }}

/* 면책 조항: 주의 콜아웃 */
.bp-callout {{
  border-left: 3px solid {status["warning"]};
  background: {s.panel};
  padding: 0.7rem 0.9rem;
  font-size: 0.8rem;
  color: {s.muted};
}}
.bp-callout b {{ color: {s.ink}; }}

@media print {{
  [data-testid="stAppViewContainer"] > [data-testid="stMain"] {{
    background-image: none;
  }}
}}
</style>
"""


def apply_theme() -> None:
    """페이지마다 한 번 호출. 테마(라이트/다크)가 바뀌면 다시 그려지며 색도 따라 바뀐다."""
    # 직접 작성한 고정 CSS만 넣는다 (사용자 입력 없음)
    st.html(_css(surface()))
