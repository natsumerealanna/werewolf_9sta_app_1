from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest
from test_ui_real_games import REAL_GAME_SCENARIOS

from werewolf_9sta import PerspectiveType
from werewolf_9sta_ui import draft_from_json, draft_to_json

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _ver(at: AppTest) -> int:
    return int(at.session_state["ui_state_version"])


def _import_draft_via_json_paste(at: AppTest, raw_json: str) -> None:
    ver = _ver(at)
    at.text_area(key=f"v{ver}_json_paste_area").set_value(raw_json).run()
    at.button(key=f"v{ver}_json_paste_btn").click().run()


def test_e2e_json_paste_import_real_games_and_reset() -> None:
    by_id = {s.scenario_id: s for s in REAL_GAME_SCENARIOS}
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # 1. 狩人視点の実戦ログ（g07）をJSON貼り付けで読込 → 例外なくダッシュボード描画
    _import_draft_via_json_paste(
        at, draft_to_json(by_id["g07_2_1_gj_and_bodyguard_death_night"].draft)
    )
    assert not at.exception
    assert not at.error
    assert not at.warning
    assert {m.label: m.value for m in at.metric}["判定陣形"] == "2-1"

    # 2. 人狼視点GJの実戦ログ（g08）をJSON貼り付けで読込 → 例外なくダッシュボード描画
    _import_draft_via_json_paste(
        at, draft_to_json(by_id["g08_2_1_gj_werewolf_perspective"].draft)
    )
    assert not at.exception
    assert not at.error
    assert not at.warning

    # 3. 2-2未確定盤面の実戦ログ（g14）をJSON貼り付けで読込 → 2層比較テーブル（計5DataFrame）描画
    _import_draft_via_json_paste(
        at, draft_to_json(by_id["g14_2_2_medium_split_undetermined_god"].draft)
    )
    assert not at.exception
    assert not at.error
    assert not at.warning
    assert len(at.dataframe) == 5

    # 4. 盤面初期化ボタンでデフォルト状態（BM1: 2-1, 100/100）へ復帰
    ver = _ver(at)
    at.button(key=f"v{ver}_reset_btn").click().run()
    assert not at.exception
    assert not at.error
    assert len(at.session_state["draft_state"].days) == 0
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["判定陣形"] == "2-1"
    assert metrics["有効配役数 (pub / view)"] == "100 / 100"


def test_e2e_sweep_all_seven_perspectives_without_crash() -> None:
    by_id = {s.scenario_id: s for s in REAL_GAME_SCENARIOS}
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    # 未確定盤面（g05）をロードした上で全7視点を順番に切替
    _import_draft_via_json_paste(
        at, draft_to_json(by_id["g05_2_1_medium_attacked_undetermined_god"].draft)
    )
    assert not at.exception
    assert not at.error

    for ptype in PerspectiveType:
        ver = _ver(at)
        at.radio(key=f"v{ver}_perspective_radio").set_value(ptype).run()
        # どの視点でもアプリがクラッシュしない（入力不足視点は警告バナー等で安全に案内）
        assert not at.exception
        if ptype is not PerspectiveType.GOD:
            assert len(at.warning) >= 1 or len(at.error) >= 1 or len(at.dataframe) >= 1

    # GOD へ戻すと正常なダッシュボードが再描画される
    ver = _ver(at)
    at.radio(key=f"v{ver}_perspective_radio").set_value(PerspectiveType.GOD).run()
    assert not at.exception
    assert not at.error
    assert not at.warning
    assert len(at.dataframe) == 5


def test_e2e_toggle_continue_flag_off_for_terminal_post_game_review() -> None:
    by_id = {s.scenario_id: s for s in REAL_GAME_SCENARIOS}
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    # g03（3日目市民勝利決着）を「継続フラグON」の状態でインポート -> 盤面破綻エラーバナー
    terminal_on = draft_from_json(
        draft_to_json(by_id["g03_1_1_terminal_village_win_continue_off_god"].draft)
    )
    terminal_on.days[-1].check_continue_after_execution = True
    _import_draft_via_json_paste(at, draft_to_json(terminal_on))

    assert not at.exception
    assert len(at.error) >= 1
    assert "盤面破綻" in at.error[0].value

    # UI上の「処刑後：ゲーム継続中」チェックボックスを OFF に切り替え -> 決着ターンが正常評価される
    ver = _ver(at)
    at.checkbox(key=f"v{ver}_d3_cont_exec").set_value(False).run()
    assert not at.exception
    assert not at.error
    assert not at.warning

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["判定陣形"] == "1-1"
    assert metrics["2LW 確率"] == "0.00%"
    assert metrics["1LW 確率"] == "0.00%"
