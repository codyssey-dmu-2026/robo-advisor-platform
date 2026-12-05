"""관제실(커맨드센터) 스타일 화면 장식 (CSS 주입). 다크 전용.

.streamlit/config.toml이 색·글꼴·모서리 같은 기본 토큰을 정하고, 여기서는 Streamlit 옵션으로는
바꿀 수 없는 부분을 다룬다. 참고한 디자인 방식(이름·로고·사진은 쓰지 않음):
- 중립 차콜 배경, 흰·회색 글자, 강조색은 파랑과 주황 한 가지씩만
- 큰 얇은 제목 + 오른쪽 설명, 위쪽 1px 가로줄로 구역을 나누는 머리말
- 패널 머리: 색 아이콘 타일 + 제목 + 개수 배지 + 한 줄 설명, 핵심 패널은 위쪽 주황 테두리
- KPI: 아이콘 타일 + 작은 라벨 + 큰 숫자, 간격 없이 이어 붙인 띠
- "라벨 · 값" 속성 표, 테두리만 있는 상태 태그, 화살표로 이은 처리 흐름 띠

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
    page: str  # 본문 배경 (중립 차콜)
    panel: str  # 패널 본문
    raised: str  # 패널 머리·떠 있는 카드
    border: str
    rule: str  # 구역 구분 가로줄 (밝은 선)
    ink: str
    ink2: str
    muted: str
    blue: str
    orange: str


S = Surface(
    page="#1e2124",
    panel="#252a31",  # dark-gray2
    raised="#2f343c",  # dark-gray3
    border="#383e47",  # dark-gray4
    rule="rgba(246, 247, 249, 0.22)",
    ink="#f6f7f9",
    ink2="#d3d8de",
    muted="#abb3bf",  # gray4
    blue="#4c90f0",  # blue4
    orange="#ec9a3c",  # orange4
)


def _css(s: Surface) -> str:
    status = palette().status
    return f"""
<style>
/* 웹 글꼴: 한글 Pretendard, 영문 라벨용 고정폭 JetBrains Mono (못 불러오면 시스템 글꼴) */
@import url("{PRETENDARD_CSS}");
@import url("{MONO_CSS}");

/* ── 바탕 ─────────────────────────────────────────────────────────── */
[data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background: {s.page}; }}
[data-testid="stMainBlockContainer"] {{
  /* 상단 메뉴 막대(약 3.75rem) 바로 아래부터, 화면 너비 전체 */
  padding: 4.25rem 2rem 3rem;
  max-width: none;
}}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{
  gap: 0.9rem;
}}
[data-testid="stDecoration"] {{ display: none; }}

/* ── 상단 메뉴 막대 (st.navigation position="top") ──────────────────── */
[data-testid="stHeader"] {{
  background: {s.page};
  border-bottom: 1px solid {s.border};
}}
[data-testid="stTopNavLink"] {{
  border-radius: 0 !important;
  border-bottom: 2px solid transparent;
  font-size: 0.88rem;
  color: {s.ink2};
}}
[data-testid="stTopNavLink"][aria-current="page"] {{
  border-bottom-color: {s.ink};
  color: {s.ink};
  background: transparent;
}}

/* ── 상태 띠 (app.status_bar) ─────────────────────────────────────── */
.bp-statusbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem 1.1rem;
  font-size: 0.78rem;
  color: {s.ink2};
}}
.bp-sb-item {{ display: inline-flex; align-items: center; gap: 0.4rem; }}
.bp-sb-item + .bp-sb-item {{
  border-left: 1px solid {s.border};
  padding-left: 1.1rem;
}}
.bp-sb-key {{
  font-family: {MONO};
  font-size: 0.64rem;
  letter-spacing: 0.1em;
  color: {s.muted};
}}
.bp-dot {{ width: 7px; height: 7px; display: inline-block; border-radius: 50%; }}
.bp-dot.ok {{ background: {status["good"]}; box-shadow: 0 0 6px {status["good"]}; }}
.bp-dot.bad {{ background: {status["critical"]}; }}

/* ── 페이지 머리말 (core.ui.page_header): 1px 줄 + 큰 얇은 제목 + 오른쪽 설명 ─ */
.bp-hero {{ border-top: 1px solid {s.rule}; padding-top: 1.1rem; }}
.bp-crumbs {{
  font-size: 0.74rem;
  text-transform: uppercase;
  color: {s.muted};
  display: flex;
  gap: 0.6rem;
  align-items: center;
  margin-bottom: 0.55rem;
}}
.bp-crumbs .bp-root {{
  font-family: {MONO};
  font-size: 0.66rem;
  letter-spacing: 0.12em;
}}
.bp-crumbs .bp-sep {{ opacity: 0.45; }}
.bp-crumbs .bp-here {{ color: {s.ink}; }}
.bp-title {{
  font-size: 2.6rem;
  font-weight: 300;
  letter-spacing: -0.025em;
  line-height: 1.08;
  color: {s.ink};
}}
.bp-subtitle {{
  font-size: 1.02rem;
  line-height: 1.55;
  color: {s.ink2};
  padding-top: 1.45rem;
}}

/* 구역 소제목 (#### …): 1px 줄 + 얇은 큰 글씨 */
[data-testid="stMain"] h4 {{
  border-top: 1px solid {s.rule};
  padding-top: 0.9rem;
  margin-top: 0.6rem;
  font-weight: 400;
  font-size: 1.35rem;
  letter-spacing: -0.01em;
}}

/* ── 패널 (core.ui.panel) ─────────────────────────────────────────── */
{PANEL_BOX} {{
  background: {s.panel};
}}
.bp-panel-head {{
  display: grid;
  grid-template-columns: auto 1fr auto;
  column-gap: 0.65rem;
  align-items: center;
  /* 상자 안쪽 여백(1rem)만큼 바깥으로 넓혀 테두리에 붙인다 */
  margin: calc(-1rem + 1px) calc(-1rem + 1px) 0.35rem;
  padding: 0.6rem 1rem;
  background: {s.raised};
  border-bottom: 1px solid {s.border};
}}
/* 핵심 패널: 머리 막대 위쪽 주황 테두리 */
.bp-panel-head.accent {{ border-top: 2px solid {s.orange}; }}
.bp-tile {{
  width: 26px;
  height: 26px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 3px;
  font-family: 'Material Symbols Rounded';
  font-size: 17px;
  line-height: 1;
}}
.bp-tile.blue {{ background: rgba(76, 144, 240, 0.18); color: {s.blue}; }}
.bp-tile.orange {{ background: rgba(236, 154, 60, 0.18); color: {s.orange}; }}
.bp-tile.green {{ background: rgba(50, 164, 103, 0.18); color: {status["good"]}; }}
.bp-tile.violet {{ background: rgba(152, 129, 243, 0.18); color: #9881f3; }}
.bp-tile.gray {{ background: {s.border}; color: {s.ink2}; }}
.bp-panel-title {{ font-size: 0.92rem; font-weight: 600; color: {s.ink}; }}
.bp-panel-note {{ font-size: 0.74rem; color: {s.muted}; margin-top: 0.1rem; }}
.bp-count {{
  font-size: 0.7rem;
  font-variant-numeric: tabular-nums;
  padding: 0.1rem 0.45rem;
  border-radius: 999px;
  background: {s.border};
  color: {s.ink2};
}}

/* ── KPI (st.metric): 아이콘 타일 + 라벨 + 큰 숫자, 간격 없는 띠 ───── */
[data-testid="stMetric"] {{
  background: {s.panel};
  padding: 0.85rem 1rem !important;
}}
{KPI_ROW} {{
  gap: 0 !important;
}}
{KPI_ROW} > [data-testid="stColumn"]
  + [data-testid="stColumn"] [data-testid="stMetric"] {{
  margin-left: -1px;
}}
[data-testid="stMetricIcon"] {{
  background: rgba(76, 144, 240, 0.18);
  color: {s.blue};
  border-radius: 3px;
  padding: 3px;
}}
[data-testid="stMetricLabel"] p {{
  font-size: 0.76rem !important;
  font-weight: 500;
  color: {s.muted};
}}
/* 숫자는 같은 너비 숫자(tabular-nums)로 자릿수를 맞춘다 */
[data-testid="stMetricValue"] {{
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.015em;
  color: {s.ink};
}}
[data-testid="stMetricDelta"] {{
  font-variant-numeric: tabular-nums;
  font-size: 0.78rem;
}}

/* ── 속성 표 (core.ui.props): "라벨 · 값" 칸 ──────────────────────── */
.bp-props {{
  display: grid;
  grid-template-columns: repeat(var(--cols, 3), minmax(0, 1fr));
  background: {s.border};
  gap: 1px;
  border: 1px solid {s.border};
}}
.bp-prop {{ background: {s.raised}; padding: 0.6rem 0.8rem; min-width: 0; }}
.bp-prop-key {{ font-size: 0.72rem; color: {s.muted}; }}
.bp-prop-val {{
  font-size: 0.88rem;
  font-weight: 600;
  color: {s.ink};
  margin-top: 0.15rem;
  overflow-wrap: anywhere;
}}

/* ── 처리 흐름 띠 (core.ui.flow) ─────────────────────────────────── */
.bp-flow-title {{
  font-family: {MONO};
  font-size: 0.66rem;
  letter-spacing: 0.14em;
  color: {s.muted};
  text-align: center;
  margin-bottom: 0.6rem;
}}
.bp-flow {{
  display: flex;
  align-items: stretch;
  gap: 0;
  overflow-x: auto;
}}
.bp-step {{
  flex: 1 1 0;
  min-width: 130px;
  border: 1px solid {s.border};
  background: {s.panel};
  padding: 0.55rem 0.75rem;
}}
.bp-step-name {{
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.86rem;
  font-weight: 600;
  color: {s.ink};
  white-space: nowrap;
}}
.bp-step-desc {{ font-size: 0.72rem; color: {s.muted}; margin-top: 0.2rem; }}
.bp-step-dot {{ width: 9px; height: 9px; border-radius: 50%; background: {s.ink}; }}
.bp-step-dot.ok {{ background: {status["good"]}; }}
.bp-step-dot.bad {{ background: {status["critical"]}; }}
.bp-arrow {{
  flex: 0 0 26px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: {s.muted};
  font-size: 0.9rem;
}}

/* ── 태그: 테두리만 있는 상태 표시 ────────────────────────────────── */
.bp-tag {{
  /* 한글(정상)이 섞이므로 본문 글꼴. 영문(UNKNOWN)은 대문자 */
  font-size: 0.68rem;
  font-weight: 600;
  text-transform: uppercase;
  padding: 0.05rem 0.4rem;
  border: 1px solid {s.border};
  border-radius: 2px;
  color: {s.muted};
}}
.bp-tag.ok {{ color: {status["good"]}; border-color: {status["good"]}; }}
.bp-tag.bad {{ color: {status["critical"]}; border-color: {status["critical"]}; }}
.bp-tag.warn {{ color: {s.orange}; border-color: {s.orange}; }}

/* ── 탭·익스팬더·표 ───────────────────────────────────────────────── */
[data-testid="stTabs"] [data-testid="stTab"] {{
  font-size: 0.86rem;
  padding: 0 0.3rem;
}}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {{
  color: {s.ink};
}}
[data-testid="stExpander"] details {{
  background: {s.raised};
  border-color: {s.border};
}}
[data-testid="stExpander"] summary {{ font-size: 0.84rem; }}
[data-testid="stCaptionContainer"] {{ color: {s.muted}; }}
[data-testid="stCaptionContainer"] code, .bp-mono {{ font-family: {MONO}; }}

/* ── 면책 조항: 1px 줄 + 주황 제목 ────────────────────────────────── */
.bp-callout {{
  border-top: 1px solid {s.rule};
  padding: 0.9rem 0 0;
  font-size: 0.78rem;
  color: {s.muted};
}}
.bp-callout b {{ color: {s.orange}; font-weight: 600; }}
</style>
"""


def apply_theme() -> None:
    """페이지마다 한 번 호출. 직접 작성한 고정 CSS만 넣는다 (사용자 입력 없음)."""
    st.html(_css(S))
