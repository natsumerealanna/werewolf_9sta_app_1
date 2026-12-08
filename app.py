from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import streamlit as st

from werewolf_9sta_ui import (
    UIDraftState,
    create_default_draft_state,
)
from werewolf_9sta_ui.components import (
    render_board_input,
    render_dashboard,
    render_sidebar,
)


def _init_session_state() -> tuple[UIDraftState, int]:
    if "draft_state" not in st.session_state:
        st.session_state["draft_state"] = create_default_draft_state()
    if "ui_state_version" not in st.session_state:
        st.session_state["ui_state_version"] = 0
    return st.session_state["draft_state"], int(st.session_state["ui_state_version"])


def main() -> None:
    st.set_page_config(page_title="9スタ厳密確率計算ツール", layout="wide")
    draft, ver = _init_session_state()

    render_sidebar(draft, ver)

    col_input, col_result = st.columns([0.44, 0.56], gap="large")
    with col_input:
        render_board_input(draft, ver)
    with col_result:
        render_dashboard(draft)


if __name__ == "__main__":
    main()
