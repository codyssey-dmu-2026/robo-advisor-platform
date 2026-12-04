"""통합 자율 로보어드바이저 대시보드 진입점.

    streamlit run dashboard/app.py

대시보드는 모델 파일을 직접 로드하지 않고 API Gateway와 HTTP로만 통신한다 (MSA 제약).
"""

from html import escape
from pathlib import Path

import streamlit as st

from core import api
from core.print_support import enable_print_layout
from core.theme import apply_theme
from core.ui import SERVICE_LABELS, footer

st.set_page_config(
    page_title="Robo-Advisor | 통합 자율 로보어드바이저",
    page_icon=":material/insights:",
    layout="wide",
)

PAGES = {
    "": [
        st.Page(
            "views/home.py",
            title="개요",
            icon=":material/space_dashboard:",
            default=True,
        )
    ],
    "투자": [
        st.Page(
            "views/portfolio.py",
            title="포트폴리오 현황",
            icon=":material/donut_large:",
            url_path="portfolio",
        ),
        st.Page(
            "views/risk.py",
            title="리스크 모니터링",
            icon=":material/shield:",
            url_path="risk",
        ),
    ],
    "분석": [
        st.Page(
            "views/performance.py",
            title="강화학습 성과",
            icon=":material/monitoring:",
            url_path="performance",
        ),
        st.Page(
            "views/shap.py",
            title="SHAP 해석",
            icon=":material/account_tree:",
            url_path="shap",
        ),
        st.Page(
            "views/anova.py",
            title="ANOVA 검증 결과",
            icon=":material/functions:",
            url_path="anova",
        ),
    ],
    "리서치": [
        st.Page(
            "views/research.py",
            title="에이전트 리서치",
            icon=":material/travel_explore:",
            url_path="research",
        ),
    ],
}


def _model_label(rl: dict) -> str:
    """서빙 중인 RL 모델 이름과 출처 (MLflow 버전 또는 파일)."""
    name = rl.get("model_name") or "-"
    src = rl.get("model_source") or {}
    if src.get("source") == "mlflow" and src.get("version"):
        return f"{name} · MLflow v{src['version']}"
    return f"{name} · {src.get('source', 'file')}"


def status_bar() -> None:
    """상단 메뉴 아래 상태 띠: 하위 서비스 상태 · 서빙 모델 · 데이터 기준일 · 새로고침."""
    info_col, button_col = st.columns([12, 1], vertical_alignment="center")
    with info_col:
        try:
            services = api.health().get("services", {})
        except api.ApiError as error:
            st.error(
                f"API Gateway 오프라인 · {error.hint or ''}",
                icon=":material/cloud_off:",
            )
            services = None
        if services is not None:
            items = []
            for key, (name, desc) in SERVICE_LABELS.items():
                info = services.get(key, {})
                ok = info.get("status") == "ok"
                state = "ok" if ok else "bad"
                label = "정상" if ok else str(info.get("status", "unknown"))
                # 상태 문자열은 Gateway 응답이므로 이스케이프. 색만이 아니라 글자 태그로도 표시
                items.append(
                    f'<span class="bp-sb-item" title="{escape(desc)}">'
                    f'<span class="bp-dot {state}"></span>{escape(name)}'
                    f'<span class="bp-tag {state}">{escape(label)}</span></span>'
                )
            rl = services.get("rl_engine", {})
            if rl.get("status") == "ok":
                items.append(
                    '<span class="bp-sb-item"><span class="bp-sb-key">MODEL</span>'
                    f"{escape(_model_label(rl))}</span>"
                )
                if rl.get("as_of_max"):
                    items.append(
                        '<span class="bp-sb-item"><span class="bp-sb-key">AS OF</span>'
                        f"{escape(str(rl['as_of_max'])[:10])}</span>"
                    )
            st.html(f'<div class="bp-statusbar">{"".join(items)}</div>')
    with button_col:
        if st.button(
            "",
            icon=":material/refresh:",
            help="서비스 상태 새로고침 · 테마 변경은 우측 상단 ⋮ 메뉴의 System·Light·Dark",
            key="refresh_health",
        ):
            api.health.clear()
            st.rerun()


# 로고는 상단 메뉴 막대 왼쪽에 표시
STATIC = Path(__file__).resolve().parent / "static"
st.logo(
    str(STATIC / "logo.svg"), size="large", icon_image=str(STATIC / "logo_icon.svg")
)

# 왼쪽 사이드바 대신 상단 가로 메뉴 (그룹은 드롭다운). 본문이 화면 너비 전체를 쓴다
page = st.navigation(PAGES, position="top")

# 페이지 머리말의 경로 표시용: 현재 페이지가 속한 메뉴 그룹 이름 (core.ui.page_header)
st.session_state["nav_section"] = next(
    (group for group, pages in PAGES.items() if page in pages), ""
)
apply_theme()
status_bar()

page.run()
footer()
enable_print_layout()
