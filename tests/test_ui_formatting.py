from __future__ import annotations

import pytest

from werewolf_9sta import PLAYER_COUNT, run_inference
from werewolf_9sta_ui import (
    ROLE_COLUMNS,
    ROLE_LABELS,
    build_co_assignment_df,
    build_role_probability_df,
    build_two_wolf_tables,
    draft_to_game_state,
    format_perspective_summary,
    format_phase_summary,
    format_wolf_status_label,
    get_preset,
)

PCT_TOL: float = 1e-6


def test_formatting_bm3_god_undetermined_two_layer_tables() -> None:
    draft = get_preset("bm3_god")
    res = run_inference(draft_to_game_state(draft))

    assert format_phase_summary(draft) == "3日目 朝報告直後（処刑前）"
    assert format_perspective_summary(draft) == "神視点"
    assert "未確定" in format_wolf_status_label(res)

    tables = build_two_wolf_tables(res)
    assert tables.is_undetermined is True
    assert tables.conditional_alive_pairs_df is not None
    assert tables.conditional_1lw_df is not None

    # 全体2wペア（11組、降順、総和100%）
    all_df = tables.all_pairs_df
    assert len(all_df) == 11
    assert all_df["確率 (%)"].sum() == pytest.approx(100.0, abs=PCT_TOL)
    assert all_df["確率 (%)"].is_monotonic_decreasing
    # 先頭4件は死者込ペア 8/81 (9.8765..%) -> 区分「生者×死者」
    assert list(all_df["区分"].iloc[:4]) == ["生者×死者"] * 4
    assert list(all_df["区分"].iloc[4:]) == ["生者×生者"] * 7

    # 条件付き生者2wペア（7組、各1/7、総和100%）
    cond_pairs_df = tables.conditional_alive_pairs_df
    assert len(cond_pairs_df) == 7
    assert cond_pairs_df["条件付き確率 (%)"].sum() == pytest.approx(100.0, abs=PCT_TOL)
    assert cond_pairs_df["条件付き確率 (%)"].is_monotonic_decreasing

    # 条件付き1LW（生存者7名全員、降順、総和100%、P4/P1/P2 の 0.0% も含む）
    cond_1lw_df = tables.conditional_1lw_df
    assert len(cond_1lw_df) == len(res.alive_players) == 7
    assert cond_1lw_df["条件付き1LW確率 (%)"].sum() == pytest.approx(100.0, abs=PCT_TOL)
    assert cond_1lw_df["条件付き1LW確率 (%)"].is_monotonic_decreasing
    zero_players = set(cond_1lw_df.loc[cond_1lw_df["条件付き1LW確率 (%)"] == 0.0, "生存者"])
    assert zero_players == {"P1", "P2", "P4"}


def test_formatting_bm5_v1_2_exact_two_layer_tables() -> None:
    draft = get_preset("bm5")
    res = run_inference(draft_to_game_state(draft))

    tables = build_two_wolf_tables(res)
    assert tables.is_undetermined is True
    assert tables.conditional_alive_pairs_df is not None
    assert tables.conditional_1lw_df is not None

    # 全体2wペア（全3組: P3-P6=75/208, P4-P8=133/416, P4-P9=133/416）
    all_df = tables.all_pairs_df
    assert len(all_df) == 3
    assert list(all_df["2wペア"]) == ["P3 - P6", "P4 - P8", "P4 - P9"]
    assert all_df["確率 (%)"].iloc[0] == pytest.approx(75 / 208 * 100.0, abs=PCT_TOL)
    assert all_df["確率 (%)"].iloc[1] == pytest.approx(133 / 416 * 100.0, abs=PCT_TOL)
    assert all_df["確率 (%)"].iloc[2] == pytest.approx(133 / 416 * 100.0, abs=PCT_TOL)
    assert all_df["確率 (%)"].sum() == pytest.approx(100.0, abs=PCT_TOL)

    # 条件付き生者2wペア（2LW前提: P4-P8=50%, P4-P9=50%）
    cond_pairs_df = tables.conditional_alive_pairs_df
    assert list(cond_pairs_df["生者2wペア"]) == ["P4 - P8", "P4 - P9"]
    assert cond_pairs_df["条件付き確率 (%)"].iloc[0] == pytest.approx(50.0, abs=PCT_TOL)
    assert cond_pairs_df["条件付き確率 (%)"].iloc[1] == pytest.approx(50.0, abs=PCT_TOL)

    # 条件付き1LW（1LW前提: P3=100%、他生存者6名は0.0%）
    cond_1lw_df = tables.conditional_1lw_df
    assert len(cond_1lw_df) == len(res.alive_players) == 7
    assert cond_1lw_df["生存者"].iloc[0] == "P3"
    assert cond_1lw_df["条件付き1LW確率 (%)"].iloc[0] == pytest.approx(100.0, abs=PCT_TOL)
    assert cond_1lw_df["条件付き1LW確率 (%)"].sum() == pytest.approx(100.0, abs=PCT_TOL)


def test_formatting_determined_boards_return_none_conditional_tables() -> None:
    # BM4（2LW確定）
    d4 = get_preset("bm4")
    r4 = run_inference(draft_to_game_state(d4))
    t4 = build_two_wolf_tables(r4)
    assert t4.is_undetermined is False
    assert t4.conditional_alive_pairs_df is None
    assert t4.conditional_1lw_df is None
    assert t4.all_pairs_df["確率 (%)"].sum() == pytest.approx(100.0, abs=PCT_TOL)
    assert "2LW 確定" in format_wolf_status_label(r4)

    # BM3 真霊能P3白視点（2LW確定）
    d3w = get_preset("bm3_medium_white")
    r3w = run_inference(draft_to_game_state(d3w))
    t3w = build_two_wolf_tables(r3w)
    assert t3w.is_undetermined is False
    assert t3w.conditional_alive_pairs_df is None
    assert t3w.conditional_1lw_df is None
    assert format_perspective_summary(d3w) == "真霊能視点 (P3)"


def test_formatting_role_probability_df_and_co_assignment_df() -> None:
    draft = get_preset("bm3_god")
    res = run_inference(draft_to_game_state(draft))

    role_df = build_role_probability_df(res, draft)
    assert len(role_df) == PLAYER_COUNT
    role_col_names = [ROLE_LABELS[r] for r in ROLE_COLUMNS]
    assert list(role_df.columns) == ["プレイヤー", "状態", "CO", *role_col_names]

    # 各行の6役職合計は 100%
    row_sums = role_df[role_col_names].sum(axis=1)
    for val in row_sums:
        assert float(val) == pytest.approx(100.0, abs=PCT_TOL)

    # 状態・COラベルの正確性確認（BM3: P1/P2 占いCO, P3 霊能CO・襲撃死(2d夜), P5 無CO・処刑(2d)）
    status_by_p = dict(zip(role_df["プレイヤー"], role_df["状態"]))
    co_by_p = dict(zip(role_df["プレイヤー"], role_df["CO"]))
    assert status_by_p["P1"] == "生存"
    assert status_by_p["P3"] == "襲撃死(2d夜)"
    assert status_by_p["P5"] == "処刑(2d)"
    assert co_by_p["P1"] == "占いCO"
    assert co_by_p["P2"] == "占いCO"
    assert co_by_p["P3"] == "霊能CO"
    assert co_by_p["P5"] == "無CO"

    # CO内訳パターンテーブル: 降順・総和100%
    co_df = build_co_assignment_df(res)
    assert list(co_df.columns) == ["CO内訳パターン", "確率 (%)"]
    assert len(co_df) == 2
    assert co_df["確率 (%)"].sum() == pytest.approx(100.0, abs=PCT_TOL)
    assert co_df["確率 (%)"].is_monotonic_decreasing
    # BM3神視点は P2真 (5/9) > P1真 (4/9)
    assert co_df["CO内訳パターン"].iloc[0] == "P1:狂 / P2:占 / P3:霊"
    assert co_df["確率 (%)"].iloc[0] == pytest.approx(5 / 9 * 100.0, abs=PCT_TOL)
