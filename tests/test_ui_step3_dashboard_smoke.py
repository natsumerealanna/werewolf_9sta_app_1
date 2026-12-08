from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from werewolf_9sta import PerspectiveType

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _ver(at: AppTest) -> int:
    return int(at.session_state["ui_state_version"])


def test_dashboard_bm5_renders_two_layer_comparison_tables() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    ver = _ver(at)
    at.selectbox(key=f"v{ver}_preset_select").select("bm5").run()
    at.button(key=f"v{ver}_load_preset_btn").click().run()

    assert not at.exception
    assert not at.error
    assert not at.warning

    # 未確定盤面（BM5）: 9名表 + 全体2w + 2LW前提 + 1LW前提 + CO内訳 = 計5つのDataFrame
    assert len(at.dataframe) == 5
    df_columns = [list(df.value.columns) for df in at.dataframe]
    assert ["2wペア", "区分", "確率 (%)"] in df_columns
    assert ["生者2wペア", "条件付き確率 (%)"] in df_columns
    assert ["生存者", "条件付き1LW確率 (%)"] in df_columns
    assert ["CO内訳パターン", "確率 (%)"] in df_columns

    # 全体2wペアは BM5 v1.2 の3組
    all_pairs_df = next(
        df.value for df in at.dataframe if list(df.value.columns) == ["2wペア", "区分", "確率 (%)"]
    )
    assert list(all_pairs_df["2wペア"]) == ["P3 - P6", "P4 - P8", "P4 - P9"]

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["判定陣形"] == "2-2"
    assert metrics["2LW 確率"] == "63.94%"
    assert metrics["1LW 確率"] == "36.06%"


def test_dashboard_bm4_renders_determined_board_without_conditional_tables() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    ver = _ver(at)
    at.selectbox(key=f"v{ver}_preset_select").select("bm4").run()
    at.button(key=f"v{ver}_load_preset_btn").click().run()

    assert not at.exception
    assert not at.error
    assert not at.warning

    # 2LW確定盤面（BM4）: 9名表 + 全体2w + CO内訳 = 計3つのDataFrame（条件付き2層表は非表示）
    assert len(at.dataframe) == 3
    df_columns = [list(df.value.columns) for df in at.dataframe]
    assert ["2wペア", "区分", "確率 (%)"] in df_columns
    assert ["生者2wペア", "条件付き確率 (%)"] not in df_columns
    assert ["生存者", "条件付き1LW確率 (%)"] not in df_columns

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["判定陣形"] == "2-1"
    assert metrics["2LW 確率"] == "100.00%"
    assert metrics["1LW 確率"] == "0.00%"


def test_dashboard_displays_distinct_banners_for_invalid_input_and_contradiction() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    ver = _ver(at)

    # 1. InvalidInputError（市民視点に切り替えて self_player 未選択）-> クラッシュせず警告バナー表示
    at.radio(key=f"v{ver}_perspective_radio").set_value(PerspectiveType.VILLAGER).run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert "入力エラー" in at.warning[0].value

    # 2. BoardContradictionError（BM1の2-1盤面で確定霊能P3=2を市民視点の自プレイヤーに選択）-> 赤エラーバナー表示
    at.selectbox(key=f"v{ver}_persp_self_player").select(2).run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "盤面破綻" in at.error[0].value
    assert "観測者視点" in at.error[0].value
