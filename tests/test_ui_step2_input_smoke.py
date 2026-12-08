from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from werewolf_9sta import Formation, PerspectiveType

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _ver(at: AppTest) -> int:
    return int(at.session_state["ui_state_version"])


def test_app_initial_launch_renders_default_bm1_without_errors() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert not at.error
    assert _ver(at) == 0

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["判定陣形"] == "2-1"
    assert metric_values["有効配役数 (pub / view)"] == "100 / 100"
    assert metric_values["2LW 確率"] == "100.00%"
    assert metric_values["1LW 確率"] == "0.00%"
    assert len(at.dataframe) >= 1
    assert len(at.dataframe[0].value) == 9


def test_app_sidebar_preset_loading_bm3_and_bm5() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # BM3-a（神視点）を読み込む
    ver0 = _ver(at)
    at.selectbox(key=f"v{ver0}_preset_select").select("bm3_god").run()
    at.button(key=f"v{ver0}_load_preset_btn").click().run()

    assert not at.exception
    assert not at.error
    assert _ver(at) == ver0 + 1
    assert len(at.session_state["draft_state"].days) == 2
    metrics_bm3 = {m.label: m.value for m in at.metric}
    assert metrics_bm3["判定陣形"] == "2-1"
    assert metrics_bm3["2LW 確率"] == "60.49%"  # 49/81
    assert metrics_bm3["1LW 確率"] == "39.51%"  # 32/81

    # BM5（2-2陣形・v1.2厳密解）へ切替
    ver1 = _ver(at)
    at.selectbox(key=f"v{ver1}_preset_select").select("bm5").run()
    at.button(key=f"v{ver1}_load_preset_btn").click().run()

    assert not at.exception
    assert not at.error
    assert _ver(at) == ver1 + 1
    metrics_bm5 = {m.label: m.value for m in at.metric}
    assert metrics_bm5["判定陣形"] == "2-2"
    assert metrics_bm5["2LW 確率"] == "63.94%"  # 133/208
    assert metrics_bm5["1LW 確率"] == "36.06%"  # 75/208


def test_app_perspective_switching_dynamic_private_widgets() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    # BM4（2日目夜GJあり）を読み込んで各視点をテスト
    ver = _ver(at)
    at.selectbox(key=f"v{ver}_preset_select").select("bm4").run()
    at.button(key=f"v{ver}_load_preset_btn").click().run()
    assert not at.exception
    ver = _ver(at)

    # 1. VILLAGER へ切替: self_player のみ表示され、狩人/人狼ウィジェットは非表示
    at.radio(key=f"v{ver}_perspective_radio").set_value(PerspectiveType.VILLAGER).run()
    assert not at.exception
    at.selectbox(key=f"v{ver}_persp_self_player").select(3).run()
    assert not at.exception
    assert not at.error
    sb_keys = {sb.key for sb in at.selectbox}
    assert f"v{ver}_persp_self_player" in sb_keys
    assert f"v{ver}_bg_guard_2" not in sb_keys
    assert f"v{ver}_wolf_partner" not in sb_keys

    # 2. BODYGUARD へ切替: 2日目夜の護衛先セレクトボックスが動的出現し、自己護衛不可
    at.radio(key=f"v{ver}_perspective_radio").set_value(PerspectiveType.BODYGUARD).run()
    assert not at.exception
    at.selectbox(key=f"v{ver}_persp_self_player").select(6).run()
    assert not at.exception
    sb_keys = {sb.key for sb in at.selectbox}
    assert f"v{ver}_bg_guard_2" in sb_keys
    guard_sb = at.selectbox(key=f"v{ver}_bg_guard_2")
    assert 6 not in guard_sb.options
    guard_sb.select(2).run()
    assert not at.exception
    assert not at.error

    # 3. WEREWOLF へ切替: 相方人狼＆GJ夜襲撃先セレクトボックスが動的出現し正常推論
    at.radio(key=f"v{ver}_perspective_radio").set_value(PerspectiveType.WEREWOLF).run()
    assert not at.exception
    at.selectbox(key=f"v{ver}_persp_self_player").select(5).run()
    at.selectbox(key=f"v{ver}_wolf_partner").select(8).run()
    assert not at.exception
    attack_sb = at.selectbox(key=f"v{ver}_wolf_attack_2")
    assert 5 not in attack_sb.options
    assert 8 not in attack_sb.options
    attack_sb.select(2).run()
    assert not at.exception
    assert not at.error

    # 4. GOD へ戻す: 非公開手札はクレンジングされエラーなしで神視点推論へ復帰
    at.radio(key=f"v{ver}_perspective_radio").set_value(PerspectiveType.GOD).run()
    assert not at.exception
    assert not at.error


def test_app_add_and_delete_days_and_formation_switch() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.session_state["draft_state"].days) == 0

    # Day 2 を追加
    ver = _ver(at)
    at.button(key=f"v{ver}_add_day_btn").click().run()
    assert not at.exception
    assert len(at.session_state["draft_state"].days) == 1
    assert at.session_state["draft_state"].days[0].day == 2

    # Day 2 の処刑(P5=4)と夜結果(GJ)を入力し、Day 3 を追加
    ver = _ver(at)
    at.selectbox(key=f"v{ver}_d2_executed").select(4).run()
    assert not at.exception
    at.radio(key=f"v{ver}_d2_night_mode").set_value("gj").run()
    assert not at.exception
    at.button(key=f"v{ver}_add_day_btn").click().run()
    assert not at.exception
    assert len(at.session_state["draft_state"].days) == 2
    assert at.session_state["draft_state"].days[1].day == 3

    # 最終日を2回削除して 2日目280秒直後評価（days=[]）へ戻す
    ver = _ver(at)
    at.button(key=f"v{ver}_delete_day_btn").click().run()
    assert not at.exception
    assert len(at.session_state["draft_state"].days) == 1

    ver = _ver(at)
    at.button(key=f"v{ver}_delete_day_btn").click().run()
    assert not at.exception
    assert len(at.session_state["draft_state"].days) == 0
    assert not at.error

    # 陣形切替（2-1 -> 3-1 -> 1-1）も例外なく自動リサイズされる
    ver = _ver(at)
    at.radio(key=f"v{ver}_formation_radio").set_value(Formation.F3_1).run()
    assert not at.exception
    assert not at.error
    assert len(at.session_state["draft_state"].seer_claims) == 3
    assert len(at.session_state["draft_state"].medium_cos) == 1

    ver = _ver(at)
    at.radio(key=f"v{ver}_formation_radio").set_value(Formation.F1_1).run()
    assert not at.exception
    assert not at.error
    assert len(at.session_state["draft_state"].seer_claims) == 1
    assert len(at.session_state["draft_state"].medium_cos) == 1
