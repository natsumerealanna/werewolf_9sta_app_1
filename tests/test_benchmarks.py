from __future__ import annotations

import pytest
from test_invariants import TOL, assert_mathematical_invariants

from werewolf_9sta import (
    Color,
    DayEvent,
    Formation,
    GameStateInput,
    InitialCO,
    InitialSeerClaim,
    MediumReport,
    NightOutcome,
    PerspectiveContext,
    PerspectiveType,
    Role,
    SeerReport,
    run_inference,
)


def _bm1_initial_co() -> InitialCO:
    # 占いCO = P1(P3白), P2(P4白)、霊能CO = P3
    return InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )


def _bm3_days() -> tuple[DayEvent, ...]:
    # 2日目: 無COで P5(4) 処刑、2日目夜: P3(2) 霊能襲撃死
    # 3日目朝: P1(0) が P6(5) 黒、P2(1) が P6(5) 白（処刑前）
    return (
        DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=2)),
        DayEvent(
            day=3,
            morning_seer_reports=(
                SeerReport(0, 5, Color.BLACK),
                SeerReport(1, 5, Color.WHITE),
            ),
            morning_medium_reports=(),
            executed_player=None,
            night_outcome=None,
        ),
    )


# =============================================================================
# ベンチマーク1: 2-1陣形・2日目280秒（神視点）
# =============================================================================


def test_benchmark_1_2_1_day2_initial_god() -> None:
    game = GameStateInput(initial_co=_bm1_initial_co())
    res = run_inference(game)
    assert_mathematical_invariants(res)

    assert res.formation is Formation.F2_1
    assert res.valid_state_count_pub == 100
    assert res.valid_state_count_view == 100

    assert res.role_probabilities[0][Role.SEER] == pytest.approx(3 / 5, abs=TOL)
    assert res.role_probabilities[1][Role.SEER] == pytest.approx(2 / 5, abs=TOL)
    assert res.role_probabilities[3][Role.WEREWOLF] == pytest.approx(1 / 5, abs=TOL)
    for pid in range(4, 9):  # P5〜P9
        assert res.role_probabilities[pid][Role.WEREWOLF] == pytest.approx(9 / 25, abs=TOL)


# =============================================================================
# ベンチマーク2: 3-1陣形・2日目280秒・白被り発生（神視点）
# =============================================================================


def test_benchmark_2_3_1_day2_white_overlap_god() -> None:
    # 占いCO = P1(P4白), P2(P5白), P3(P5白)、霊能CO = P4
    game = GameStateInput(
        initial_co=InitialCO(
            seer_claims=(
                InitialSeerClaim(0, 3),
                InitialSeerClaim(1, 4),
                InitialSeerClaim(2, 4),
            ),
            medium_cos=(3,),
        )
    )
    res = run_inference(game)
    assert_mathematical_invariants(res)

    assert res.formation is Formation.F3_1
    assert res.valid_state_count_pub == 104
    assert res.valid_state_count_view == 104

    # P1: 真=5/13, 狂=4/13, 狼=4/13
    assert res.role_probabilities[0][Role.SEER] == pytest.approx(5 / 13, abs=TOL)
    assert res.role_probabilities[0][Role.MADMAN] == pytest.approx(4 / 13, abs=TOL)
    assert res.role_probabilities[0][Role.WEREWOLF] == pytest.approx(4 / 13, abs=TOL)

    # P2・P3（完全対称）: 真=4/13, 狂=9/26, 狼=9/26
    for pid in (1, 2):
        assert res.role_probabilities[pid][Role.SEER] == pytest.approx(4 / 13, abs=TOL)
        assert res.role_probabilities[pid][Role.MADMAN] == pytest.approx(9 / 26, abs=TOL)
        assert res.role_probabilities[pid][Role.WEREWOLF] == pytest.approx(9 / 26, abs=TOL)

    # P5人狼 = 1/13, P6〜P9 各人狼 = 3/13
    assert res.role_probabilities[4][Role.WEREWOLF] == pytest.approx(1 / 13, abs=TOL)
    for pid in range(5, 9):
        assert res.role_probabilities[pid][Role.WEREWOLF] == pytest.approx(3 / 13, abs=TOL)


# =============================================================================
# ベンチマーク3: 2-1陣形・3日目朝・霊能襲撃死による未確定盤面（2層2w出力＆多視点）
# =============================================================================


def test_benchmark_3a_medium_dead_god_perspective() -> None:
    game = GameStateInput(initial_co=_bm1_initial_co(), days=_bm3_days())
    res = run_inference(game)
    assert_mathematical_invariants(res)

    assert res.role_probabilities[0][Role.SEER] == pytest.approx(4 / 9, abs=TOL)
    assert res.role_probabilities[1][Role.SEER] == pytest.approx(5 / 9, abs=TOL)
    assert res.prob_2lw == pytest.approx(49 / 81, abs=TOL)
    assert res.prob_1lw == pytest.approx(32 / 81, abs=TOL)

    # 全体2wペア（全11組）
    dead_pairs = {(4, 5), (4, 6), (4, 7), (4, 8)}
    alive_pairs = {(3, 5), (5, 6), (5, 7), (5, 8), (6, 7), (6, 8), (7, 8)}
    assert set(res.all_2w_pair_probabilities.keys()) == dead_pairs | alive_pairs
    for pair in dead_pairs:
        assert res.all_2w_pair_probabilities[pair] == pytest.approx(8 / 81, abs=TOL)
    for pair in alive_pairs:
        assert res.all_2w_pair_probabilities[pair] == pytest.approx(7 / 81, abs=TOL)

    # 条件付き生者のみ2wペア（2LW前提）: 生者7組が各 1/7
    assert res.conditional_alive_2w_pair_probabilities is not None
    assert set(res.conditional_alive_2w_pair_probabilities.keys()) == alive_pairs
    for pair in alive_pairs:
        assert res.conditional_alive_2w_pair_probabilities[pair] == pytest.approx(1 / 7, abs=TOL)

    # 条件付き1LW確率（1LW前提）: P6,P7,P8,P9 各 1/4、P4,P1,P2 は 0.0
    assert res.conditional_1lw_probabilities is not None
    assert set(res.conditional_1lw_probabilities.keys()) == {0, 1, 3, 5, 6, 7, 8}
    for pid in (5, 6, 7, 8):
        assert res.conditional_1lw_probabilities[pid] == pytest.approx(1 / 4, abs=TOL)
    for pid in (0, 1, 3):
        assert res.conditional_1lw_probabilities[pid] == pytest.approx(0.0, abs=TOL)


def test_benchmark_3b_true_medium_perspective_white_and_black() -> None:
    # 2日目処刑P5(4)が白
    game_white = GameStateInput(
        initial_co=_bm1_initial_co(),
        days=_bm3_days(),
        perspective=PerspectiveContext(
            perspective=PerspectiveType.TRUE_MEDIUM,
            self_player=2,
            private_medium_results={2: (4, Color.WHITE)},
        ),
    )
    res_w = run_inference(game_white)
    assert_mathematical_invariants(res_w)
    assert res_w.role_probabilities[0][Role.SEER] == pytest.approx(4 / 7, abs=TOL)
    assert res_w.role_probabilities[5][Role.WEREWOLF] == pytest.approx(4 / 7, abs=TOL)
    assert res_w.prob_2lw == pytest.approx(1.0, abs=TOL)
    assert res_w.prob_1lw == pytest.approx(0.0, abs=TOL)

    # 2日目処刑P5(4)が黒
    game_black = GameStateInput(
        initial_co=_bm1_initial_co(),
        days=_bm3_days(),
        perspective=PerspectiveContext(
            perspective=PerspectiveType.TRUE_MEDIUM,
            self_player=2,
            private_medium_results={2: (4, Color.BLACK)},
        ),
    )
    res_b = run_inference(game_black)
    assert_mathematical_invariants(res_b)
    assert res_b.role_probabilities[0][Role.SEER] == pytest.approx(1 / 4, abs=TOL)
    assert res_b.role_probabilities[5][Role.WEREWOLF] == pytest.approx(1 / 4, abs=TOL)
    assert res_b.prob_2lw == pytest.approx(0.0, abs=TOL)
    assert res_b.prob_1lw == pytest.approx(1.0, abs=TOL)


def test_benchmark_3c_villager_p6_misfire_black_two_stream_separation() -> None:
    # 市民P6(5)視点：P1から誤爆黒出しされても公開盤面 w_pub 基準で破綻せず厳密計算
    game = GameStateInput(
        initial_co=_bm1_initial_co(),
        days=_bm3_days(),
        perspective=PerspectiveContext(
            perspective=PerspectiveType.VILLAGER,
            self_player=5,
        ),
    )
    res = run_inference(game)
    assert_mathematical_invariants(res)

    assert res.valid_state_count_view == 15
    assert res.role_probabilities[0][Role.SEER] == pytest.approx(0.0, abs=TOL)
    assert res.role_probabilities[1][Role.SEER] == pytest.approx(1.0, abs=TOL)
    assert res.role_probabilities[4][Role.WEREWOLF] == pytest.approx(9 / 16, abs=TOL)
    assert res.prob_1lw == pytest.approx(9 / 16, abs=TOL)
    assert res.prob_2lw == pytest.approx(7 / 16, abs=TOL)


# =============================================================================
# ベンチマーク4: 2-1陣形・3日目朝・GJ発生（夜遷移確率＆狩人位置推定・神視点）
# =============================================================================


def test_benchmark_4_2_1_gj_night_transition_and_bg_estimation() -> None:
    game = GameStateInput(
        initial_co=_bm1_initial_co(),
        days=(
            DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=None)),
            DayEvent(
                day=3,
                morning_seer_reports=(
                    SeerReport(0, 5, Color.BLACK),
                    SeerReport(1, 5, Color.WHITE),
                ),
                morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
                executed_player=None,
                night_outcome=None,
            ),
        ),
    )
    res = run_inference(game)
    assert_mathematical_invariants(res)

    assert res.role_probabilities[0][Role.SEER] == pytest.approx(4 / 7, abs=TOL)
    assert res.role_probabilities[1][Role.SEER] == pytest.approx(3 / 7, abs=TOL)
    assert res.prob_2lw == pytest.approx(1.0, abs=TOL)
    assert res.prob_1lw == pytest.approx(0.0, abs=TOL)

    # 人狼確率: P4=1/7, P6=4/7, P7〜P9 各 3/7
    assert res.role_probabilities[3][Role.WEREWOLF] == pytest.approx(1 / 7, abs=TOL)
    assert res.role_probabilities[5][Role.WEREWOLF] == pytest.approx(4 / 7, abs=TOL)
    for pid in (6, 7, 8):
        assert res.role_probabilities[pid][Role.WEREWOLF] == pytest.approx(3 / 7, abs=TOL)

    # 狩人確率: P4=2/7, P6=1/7, P7〜P9 各 4/21, P5=0.0
    assert res.role_probabilities[3][Role.BODYGUARD] == pytest.approx(2 / 7, abs=TOL)
    assert res.role_probabilities[5][Role.BODYGUARD] == pytest.approx(1 / 7, abs=TOL)
    for pid in (6, 7, 8):
        assert res.role_probabilities[pid][Role.BODYGUARD] == pytest.approx(4 / 21, abs=TOL)
    assert res.role_probabilities[4][Role.BODYGUARD] == pytest.approx(0.0, abs=TOL)


# =============================================================================
# ベンチマーク5: 2-2陣形・3日目朝・霊能結果割れによる2層2w出力（神視点）
# =============================================================================


def test_benchmark_5_2_2_medium_split_two_layer_output() -> None:
    # 仕様訂正経緯:
    # 2-2陣形の当該盤面では未接触グレー P9 を含む {P4, P9}（P2真・P3真）も完全に合法であり、
    # 2日目夜(N=8, P7襲撃死)の厳密非正規化重みは
    #   {P4, P8} (2LW, 狩人候補3名): 1/6 + 2*(6/42) = 19/42 = 133/294
    #   {P4, P9} (2LW, 狩人候補3名): 1/6 + 2*(6/42) = 19/42 = 133/294
    #   {P3, P6} (1LW, 狩人候補4名): 1/7 + 3*(6/49) = 25/49 = 150/294
    # 総和 416/294 より、正規化後の厳密解は 133/416, 133/416, 75/208 となる。
    game = GameStateInput(
        initial_co=InitialCO(
            seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 4)),
            medium_cos=(2, 3),
        ),
        days=(
            DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=6)),
            DayEvent(
                day=3,
                morning_seer_reports=(
                    SeerReport(0, 7, Color.BLACK),
                    SeerReport(1, 7, Color.WHITE),
                ),
                morning_medium_reports=(
                    MediumReport(2, 5, Color.WHITE),
                    MediumReport(3, 5, Color.BLACK),
                ),
                executed_player=None,
                night_outcome=None,
            ),
        ),
    )
    res = run_inference(game)
    assert_mathematical_invariants(res)

    assert res.formation is Formation.F2_2
    assert res.role_probabilities[0][Role.SEER] == pytest.approx(133 / 416, abs=TOL)
    assert res.role_probabilities[1][Role.SEER] == pytest.approx(283 / 416, abs=TOL)
    assert res.prob_2lw == pytest.approx(133 / 208, abs=TOL)
    assert res.prob_1lw == pytest.approx(75 / 208, abs=TOL)

    # 全体2wペア（全3組）: {P4,P8}=(3,7)=133/416, {P4,P9}=(3,8)=133/416, {P3,P6}=(2,5)=75/208
    assert set(res.all_2w_pair_probabilities.keys()) == {(3, 7), (3, 8), (2, 5)}
    assert res.all_2w_pair_probabilities[(3, 7)] == pytest.approx(133 / 416, abs=TOL)
    assert res.all_2w_pair_probabilities[(3, 8)] == pytest.approx(133 / 416, abs=TOL)
    assert res.all_2w_pair_probabilities[(2, 5)] == pytest.approx(75 / 208, abs=TOL)

    # 条件付き生者のみ2wペア（2LW前提）: {P4,P8} == 1/2, {P4,P9} == 1/2
    assert res.conditional_alive_2w_pair_probabilities is not None
    assert set(res.conditional_alive_2w_pair_probabilities.keys()) == {(3, 7), (3, 8)}
    assert res.conditional_alive_2w_pair_probabilities[(3, 7)] == pytest.approx(1 / 2, abs=TOL)
    assert res.conditional_alive_2w_pair_probabilities[(3, 8)] == pytest.approx(1 / 2, abs=TOL)

    # 条件付き1LW確率（1LW前提）: P3(2) == 1.0、他の生存者は 0.0
    assert res.conditional_1lw_probabilities is not None
    assert set(res.conditional_1lw_probabilities.keys()) == set(res.alive_players)
    for pid in res.alive_players:
        expected = 1.0 if pid == 2 else 0.0
        assert res.conditional_1lw_probabilities[pid] == pytest.approx(expected, abs=TOL)
