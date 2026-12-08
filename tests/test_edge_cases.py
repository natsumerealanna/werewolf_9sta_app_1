from __future__ import annotations

import itertools

import numpy as np
import pytest
from test_invariants import TOL, assert_mathematical_invariants

from werewolf_9sta import (
    PLAYER_COUNT,
    BoardContradictionError,
    Color,
    DayEvent,
    GameStateInput,
    InferenceResult,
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

ORDER_TOL: float = 1e-12


def _assert_results_equal(a: InferenceResult, b: InferenceResult, *, tol: float = ORDER_TOL) -> None:
    assert a.formation is b.formation
    assert a.valid_state_count_pub == b.valid_state_count_pub
    assert a.valid_state_count_view == b.valid_state_count_view
    assert a.alive_players == b.alive_players
    assert a.executed_players == b.executed_players
    assert np.allclose(a.belief_pub, b.belief_pub, atol=tol, rtol=0.0)
    assert np.allclose(a.belief_view, b.belief_view, atol=tol, rtol=0.0)
    assert a.prob_2lw == pytest.approx(b.prob_2lw, abs=tol)
    assert a.prob_1lw == pytest.approx(b.prob_1lw, abs=tol)

    for pid in range(PLAYER_COUNT):
        for role in Role:
            assert a.role_probabilities[pid][role] == pytest.approx(
                b.role_probabilities[pid][role], abs=tol
            )

    assert set(a.co_assignment_probabilities.keys()) == set(b.co_assignment_probabilities.keys())
    for k, v in a.co_assignment_probabilities.items():
        assert v == pytest.approx(b.co_assignment_probabilities[k], abs=tol)

    assert set(a.all_2w_pair_probabilities.keys()) == set(b.all_2w_pair_probabilities.keys())
    for k, v in a.all_2w_pair_probabilities.items():
        assert v == pytest.approx(b.all_2w_pair_probabilities[k], abs=tol)

    if a.conditional_alive_2w_pair_probabilities is None:
        assert b.conditional_alive_2w_pair_probabilities is None
    else:
        assert b.conditional_alive_2w_pair_probabilities is not None
        assert set(a.conditional_alive_2w_pair_probabilities.keys()) == set(
            b.conditional_alive_2w_pair_probabilities.keys()
        )
        for k, v in a.conditional_alive_2w_pair_probabilities.items():
            assert v == pytest.approx(b.conditional_alive_2w_pair_probabilities[k], abs=tol)

    if a.conditional_1lw_probabilities is None:
        assert b.conditional_1lw_probabilities is None
    else:
        assert b.conditional_1lw_probabilities is not None
        assert set(a.conditional_1lw_probabilities.keys()) == set(
            b.conditional_1lw_probabilities.keys()
        )
        for k, v in a.conditional_1lw_probabilities.items():
            assert v == pytest.approx(b.conditional_1lw_probabilities[k], abs=tol)


# =============================================================================
# 1. 朝報告の入力順序非依存性（バグ2対策）
# =============================================================================


def test_morning_reports_order_independence_across_benchmarks_and_3_1() -> None:
    scenarios: list[
        tuple[InitialCO, DayEvent, tuple[SeerReport, ...], tuple[MediumReport, ...]]
    ] = [
        # BM3 (2-1, 霊能襲撃死, 占い2名報告)
        (
            InitialCO(
                seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
                medium_cos=(2,),
            ),
            DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=2)),
            (SeerReport(0, 5, Color.BLACK), SeerReport(1, 5, Color.WHITE)),
            (),
        ),
        # BM4 (2-1, GJ, 占い2名＋霊能1名)
        (
            InitialCO(
                seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
                medium_cos=(2,),
            ),
            DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=None)),
            (SeerReport(0, 5, Color.BLACK), SeerReport(1, 5, Color.WHITE)),
            (MediumReport(2, 4, Color.WHITE),),
        ),
        # BM5 (2-2, 占い2名＋霊能2名)
        (
            InitialCO(
                seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 4)),
                medium_cos=(2, 3),
            ),
            DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=6)),
            (SeerReport(0, 7, Color.BLACK), SeerReport(1, 7, Color.WHITE)),
            (MediumReport(2, 5, Color.WHITE), MediumReport(3, 5, Color.BLACK)),
        ),
        # 3-1 (占い3名＋霊能1名 -> 3! = 6 順列すべて検証)
        (
            InitialCO(
                seer_claims=(
                    InitialSeerClaim(0, 3),
                    InitialSeerClaim(1, 4),
                    InitialSeerClaim(2, 4),
                ),
                medium_cos=(3,),
            ),
            DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=6)),
            (
                SeerReport(0, 7, Color.BLACK),
                SeerReport(1, 7, Color.WHITE),
                SeerReport(2, 8, Color.BLACK),
            ),
            (MediumReport(3, 5, Color.WHITE),),
        ),
    ]

    for initial_co, day2, seer_reports, medium_reports in scenarios:
        ref = run_inference(
            GameStateInput(
                initial_co=initial_co,
                days=(
                    day2,
                    DayEvent(
                        day=3,
                        morning_seer_reports=seer_reports,
                        morning_medium_reports=medium_reports,
                    ),
                ),
            )
        )
        assert_mathematical_invariants(ref)

        for perm_s in itertools.permutations(seer_reports):
            for perm_m in itertools.permutations(medium_reports):
                res = run_inference(
                    GameStateInput(
                        initial_co=initial_co,
                        days=(
                            day2,
                            DayEvent(
                                day=3,
                                morning_seer_reports=perm_s,
                                morning_medium_reports=perm_m,
                            ),
                        ),
                    )
                )
                assert_mathematical_invariants(res)
                _assert_results_equal(ref, res, tol=ORDER_TOL)


# =============================================================================
# 2. 1-1陣形特例と他陣形の狩人CO分離（バグ4対策）
# =============================================================================


def test_1_1_special_bg_co_and_4bg_exclusion() -> None:
    co_1_1 = InitialCO(seer_claims=(InitialSeerClaim(0, 2),), medium_cos=(1,))

    # 1-1で3名狩人CO（真狩1＋狂1＋狼1 または 真狩1＋狼2）は正常成立し、狂人確率 > 0
    res_3bg = run_inference(
        GameStateInput(
            initial_co=co_1_1,
            days=(DayEvent(day=2, bodyguard_cos=(2, 3, 4)),),
        )
    )
    assert_mathematical_invariants(res_3bg)
    for pid in (2, 3, 4):
        assert res_3bg.role_probabilities[pid][Role.MADMAN] > 0.0
        assert res_3bg.role_probabilities[pid][Role.BODYGUARD] > 0.0

    # 1-1で4名狩人COは確実に除外される
    with pytest.raises(BoardContradictionError):
        run_inference(
            GameStateInput(
                initial_co=co_1_1,
                days=(DayEvent(day=2, bodyguard_cos=(2, 3, 4, 5)),),
            )
        )


def test_non_1_1_formations_forbid_madman_bg_co() -> None:
    # 2-1: 3名狩人CO（真狩1＋狼2）は成立するが、占いCO外の狂人確率はすべて 0.0
    res_2_1 = run_inference(
        GameStateInput(
            initial_co=InitialCO(
                seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
                medium_cos=(2,),
            ),
            days=(DayEvent(day=2, bodyguard_cos=(4, 5, 6)),),
        )
    )
    assert_mathematical_invariants(res_2_1)
    for pid in range(2, PLAYER_COUNT):
        assert res_2_1.role_probabilities[pid][Role.MADMAN] == pytest.approx(0.0, abs=TOL)

    # 3-1: 2名狩人CO（真狩1＋グレー狼1）は成立、占いCO外の狂人確率は 0.0（3名狩COは破綻）
    co_3_1 = InitialCO(
        seer_claims=(
            InitialSeerClaim(0, 3),
            InitialSeerClaim(1, 4),
            InitialSeerClaim(2, 4),
        ),
        medium_cos=(3,),
    )
    res_3_1 = run_inference(
        GameStateInput(
            initial_co=co_3_1,
            days=(DayEvent(day=2, bodyguard_cos=(5, 6)),),
        )
    )
    assert_mathematical_invariants(res_3_1)
    for pid in range(3, PLAYER_COUNT):
        assert res_3_1.role_probabilities[pid][Role.MADMAN] == pytest.approx(0.0, abs=TOL)
    with pytest.raises(BoardContradictionError):
        run_inference(
            GameStateInput(
                initial_co=co_3_1,
                days=(DayEvent(day=2, bodyguard_cos=(5, 6, 7)),),
            )
        )

    # 2-2: 2名狩人CO（真狩1＋グレー狼1）は成立、占いCO外の狂人確率は 0.0（3名狩COは破綻）
    co_2_2 = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 4)),
        medium_cos=(2, 3),
    )
    res_2_2 = run_inference(
        GameStateInput(
            initial_co=co_2_2,
            days=(DayEvent(day=2, bodyguard_cos=(5, 6)),),
        )
    )
    assert_mathematical_invariants(res_2_2)
    for pid in range(2, PLAYER_COUNT):
        assert res_2_2.role_probabilities[pid][Role.MADMAN] == pytest.approx(0.0, abs=TOL)
    with pytest.raises(BoardContradictionError):
        run_inference(
            GameStateInput(
                initial_co=co_2_2,
                days=(DayEvent(day=2, bodyguard_cos=(5, 6, 7)),),
            )
        )


def test_all_fake_bg_co_allowed_after_true_bg_death() -> None:
    # ケースA: 真狩人が2日目夜に襲撃死済み -> 3日目に確定人狼1名のみが偽狩人COしても正常計算
    co_1_1 = InitialCO(seer_claims=(InitialSeerClaim(0, 2),), medium_cos=(1,))
    res_attacked = run_inference(
        GameStateInput(
            initial_co=co_1_1,
            days=(
                DayEvent(day=2, executed_player=3, night_outcome=NightOutcome(attacked_player=4)),
                DayEvent(
                    day=3,
                    morning_seer_reports=(SeerReport(0, 5, Color.BLACK),),
                    morning_medium_reports=(MediumReport(1, 3, Color.WHITE),),
                    bodyguard_cos=(5,),
                ),
            ),
        )
    )
    assert_mathematical_invariants(res_attacked)
    # P5は真占いP0から黒出しで人狼確定 -> 生存狩人CO(P5)は100%偽物、真狩人は夜2襲撃死のP4で確定
    assert res_attacked.role_probabilities[5][Role.WEREWOLF] == pytest.approx(1.0, abs=TOL)
    assert res_attacked.role_probabilities[5][Role.BODYGUARD] == pytest.approx(0.0, abs=TOL)
    assert res_attacked.role_probabilities[4][Role.BODYGUARD] == pytest.approx(1.0, abs=TOL)

    # ケースB: 2日目昼にCO後処刑死したP4が真狩人 -> 3日目に残る2狼(P6, P7)が全員偽狩人COしても正常成立
    co_2_1 = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    res_executed = run_inference(
        GameStateInput(
            initial_co=co_2_1,
            days=(
                DayEvent(
                    day=2,
                    bodyguard_cos=(4,),
                    executed_player=4,
                    night_outcome=NightOutcome(attacked_player=5),
                ),
                DayEvent(
                    day=3,
                    morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
                    bodyguard_cos=(6, 7),
                ),
            ),
        )
    )
    assert_mathematical_invariants(res_executed)
    # P4(CO処刑)が真狩人確定、生存狩COのP6・P7が2人とも人狼（全偽狩CO）で確定
    assert res_executed.role_probabilities[4][Role.BODYGUARD] == pytest.approx(1.0, abs=TOL)
    assert res_executed.all_2w_pair_probabilities == {(6, 7): pytest.approx(1.0, abs=TOL)}


# =============================================================================
# 3. 人狼視点GJ時の襲撃先非狩人確定＆襲撃成功時の尤度比（バグ5対策）
# =============================================================================


def test_werewolf_perspective_gj_non_bg_and_kill_likelihood_ratio() -> None:
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    # 人狼ペア=(7,8), 2日目P4無CO処刑 -> 夜2開始時 N=8（生存: 0,1,2,3,5,6,7,8）
    # 襲撃先 a_2 = P6(5) で GJ -> 自己護衛不可により P6(5) の狩人確率は 0.0 確定
    res_gj = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=None)),
            ),
            perspective=PerspectiveContext(
                perspective=PerspectiveType.WEREWOLF,
                self_player=7,
                partner_wolf=8,
                attack_targets={2: 5},
            ),
        )
    )
    assert_mathematical_invariants(res_gj)
    assert res_gj.role_probabilities[5][Role.BODYGUARD] == pytest.approx(0.0, abs=TOL)
    # 残る狩人候補 P4(3), P7(6) が対称に各 1/2
    assert res_gj.role_probabilities[3][Role.BODYGUARD] == pytest.approx(0.5, abs=TOL)
    assert res_gj.role_probabilities[6][Role.BODYGUARD] == pytest.approx(0.5, abs=TOL)

    # 同盤面で a_2 = P6(5) 襲撃成功時：
    # 狩人候補 {3, 5, 6} のうち被襲撃者P6(5)が狩人の重みは 1.0、非狩人(3または6が狩人)の重みは (N-2)/(N-1) = 6/7
    # よって P(BG=5) : P(BG=6) = 1 : 6/7 = 7 : 6（厳密値 7/19 vs 6/19）
    res_kill = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=5)),
            ),
            perspective=PerspectiveContext(
                perspective=PerspectiveType.WEREWOLF,
                self_player=7,
                partner_wolf=8,
                attack_targets={2: 5},
            ),
        )
    )
    assert_mathematical_invariants(res_kill)
    bg_target = res_kill.role_probabilities[5][Role.BODYGUARD]
    bg_other = res_kill.role_probabilities[6][Role.BODYGUARD]
    assert bg_target == pytest.approx(7 / 19, abs=TOL)
    assert bg_other == pytest.approx(6 / 19, abs=TOL)
    assert bg_target / bg_other == pytest.approx(1.0 / (6.0 / 7.0), abs=TOL)


# =============================================================================
# 4. 狩人視点：襲撃死当夜の護衛有効＆翌夜以降の護衛なし遷移切替（バグ5対策）
# =============================================================================


def test_bodyguard_perspective_death_night_and_next_night_switch() -> None:
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    # 狩人 P6(5) が2日目夜に P7(6) を護衛し、自身が2日目夜に襲撃死
    day2_bg_dies = DayEvent(
        day=2,
        executed_player=4,
        night_outcome=NightOutcome(attacked_player=5),
    )
    res_night2 = run_inference(
        GameStateInput(
            initial_co=co,
            days=(day2_bg_dies,),
            perspective=PerspectiveContext(
                perspective=PerspectiveType.BODYGUARD,
                self_player=5,
                guard_targets={2: 6},
            ),
        )
    )
    assert_mathematical_invariants(res_night2)
    assert res_night2.role_probabilities[5][Role.BODYGUARD] == pytest.approx(1.0, abs=TOL)
    # 護衛先P7(6)は襲撃先ではないため人狼の可能性が残る
    assert res_night2.role_probabilities[6][Role.WEREWOLF] > 0.0

    # 比較: 同じ護衛先P7(6)で2日目夜にGJ発生なら、護衛先P7(6)は非狼確定
    res_night2_gj = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=None)),
            ),
            perspective=PerspectiveContext(
                perspective=PerspectiveType.BODYGUARD,
                self_player=5,
                guard_targets={2: 6},
            ),
        )
    )
    assert_mathematical_invariants(res_night2_gj)
    assert res_night2_gj.role_probabilities[6][Role.WEREWOLF] == pytest.approx(0.0, abs=TOL)

    # 翌夜（3日目夜）へ進行: 狩人死亡済みのため guard_targets に3日目は含めない
    # 3日目P6処刑（6->5生存ではない: P4処刑, P5襲撃死 -> 3日目7人生存 -> P6処刑でN=6）
    # 夜3にP2(霊能)襲撃死 -> 狩人死亡済みのため 1/(N-W) 遷移が適用される
    day3_kill = DayEvent(
        day=3,
        morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
        executed_player=6,
        night_outcome=NightOutcome(attacked_player=2),
    )
    res_night3 = run_inference(
        GameStateInput(
            initial_co=co,
            days=(day2_bg_dies, day3_kill),
            perspective=PerspectiveContext(
                perspective=PerspectiveType.BODYGUARD,
                self_player=5,
                guard_targets={2: 6},
            ),
        )
    )
    assert_mathematical_invariants(res_night3)
    # 3日目夜開始時 N=6: 2LW(P6非狼 -> non_wolf=4 -> 遷移1/4), 1LW(P6狼 -> non_wolf=5 -> 遷移1/5)
    # 2LW状態と1LW状態が存在し、護衛なし遷移 1/(N-W) で正常更新されていること
    assert res_night3.prob_2lw > 0.0
    assert res_night3.prob_1lw > 0.0
    # 厳密値検算: P4白・P5=BG・P2襲撃死。残りグレー {P4(3), P7(6), P8(7), P9(8)} から2狼。
    # 1) P0真(P1狂): 6ペア(C(4,2))すべて可 -> 2LWはP6非狼の {3,7},{3,8},{7,8}(3組, 各重み1/4)、1LWはP6狼の {3,6},{6,7},{6,8}(3組, 各重み1/5)
    # 2) P1真(P0狂, P3白): P3非狼 -> 2LWは {7,8}(1組, 重み1/4)、1LWは {6,7},{6,8}(2組, 各重み1/5)
    # 2LW総重み = 4 * (1/4) = 1.0, 1LW総重み = 5 * (1/5) = 1.0 -> prob_2lw == 1/2, prob_1lw == 1/2!
    assert res_night3.prob_2lw == pytest.approx(0.5, abs=TOL)
    assert res_night3.prob_1lw == pytest.approx(0.5, abs=TOL)

    # 3日目夜（狩人死亡済み）にGJが起きた場合は盤面破綻
    day3_gj = DayEvent(
        day=3,
        morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
        executed_player=6,
        night_outcome=NightOutcome(attacked_player=None),
    )
    with pytest.raises(BoardContradictionError):
        run_inference(
            GameStateInput(
                initial_co=co,
                days=(day2_bg_dies, day3_gj),
                perspective=PerspectiveContext(
                    perspective=PerspectiveType.BODYGUARD,
                    self_player=5,
                    guard_targets={2: 6},
                ),
            )
        )


# =============================================================================
# 5. ゲーム継続中フラグのON/OFF挙動（バグ3対策）
# =============================================================================


def test_game_continue_flag_4_alive_compression() -> None:
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    # 9 -> D2処刑P4(8) -> N2襲撃P2(7) -> D3処刑P5(6) -> N3襲撃P0(5) -> D4処刑P6(4生存: 1,3,7,8)
    base_days = (
        DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=2)),
        DayEvent(day=3, executed_player=5, night_outcome=NightOutcome(attacked_player=0)),
    )

    # 継続フラグON: 残り4人生存で 2LW は全除外され 1LW=1.0 に圧縮
    res_on = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                *base_days,
                DayEvent(day=4, executed_player=6, check_continue_after_execution=True),
            ),
        )
    )
    assert_mathematical_invariants(res_on, game_continuing=True)
    assert len(res_on.alive_players) == 4
    assert res_on.prob_2lw == pytest.approx(0.0, abs=TOL)
    assert res_on.prob_1lw == pytest.approx(1.0, abs=TOL)

    # 継続フラグOFF: 残り4人生存でも 2LW ({7,8}) が残る
    res_off = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                *base_days,
                DayEvent(day=4, executed_player=6, check_continue_after_execution=False),
            ),
        )
    )
    assert_mathematical_invariants(res_off, game_continuing=False)
    assert res_off.prob_2lw > 0.0
    assert res_off.prob_1lw > 0.0


def test_game_continue_flag_village_win_and_wolf_win_terminal_turns() -> None:
    # (a) 市民陣営勝利（全2狼処刑 -> W=0）
    co_1_1 = InitialCO(seer_claims=(InitialSeerClaim(0, 2),), medium_cos=(1,))
    day2_v = DayEvent(day=2, executed_player=3, night_outcome=NightOutcome(attacked_player=4))
    day3_reports = (SeerReport(0, 5, Color.BLACK),)
    day3_med = (MediumReport(1, 3, Color.BLACK),)

    # 継続フラグON -> W=0 なので BoardContradictionError
    with pytest.raises(BoardContradictionError):
        run_inference(
            GameStateInput(
                initial_co=co_1_1,
                days=(
                    day2_v,
                    DayEvent(
                        day=3,
                        morning_seer_reports=day3_reports,
                        morning_medium_reports=day3_med,
                        executed_player=5,
                        check_continue_after_execution=True,
                    ),
                ),
            )
        )

    # 継続フラグOFF -> 正常終了し W=0 (prob_2lw=0, prob_1lw=0), 全2wペアは {3,5}=1.0
    res_vwin = run_inference(
        GameStateInput(
            initial_co=co_1_1,
            days=(
                day2_v,
                DayEvent(
                    day=3,
                    morning_seer_reports=day3_reports,
                    morning_medium_reports=day3_med,
                    executed_player=5,
                    check_continue_after_execution=False,
                ),
            ),
        )
    )
    assert_mathematical_invariants(res_vwin, game_continuing=False)
    assert res_vwin.prob_2lw == pytest.approx(0.0, abs=TOL)
    assert res_vwin.prob_1lw == pytest.approx(0.0, abs=TOL)
    assert res_vwin.all_2w_pair_probabilities == {(3, 5): pytest.approx(1.0, abs=TOL)}

    # (b) 人狼陣営勝利（残り4人で確定2LW -> 2*W == N）
    co_2_1 = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    days_to_day3 = (
        DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=5)),
        DayEvent(
            day=3,
            morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
            executed_player=0,  # 占いCO(非狼確定)を処刑 -> 2LW維持
            night_outcome=NightOutcome(attacked_player=2),  # 5人生存
        ),
    )
    # 4日目に占いCO P1(非狼確定)を処刑 -> 4人生存・2LW確定で人狼勝利
    with pytest.raises(BoardContradictionError):
        run_inference(
            GameStateInput(
                initial_co=co_2_1,
                days=(
                    *days_to_day3,
                    DayEvent(day=4, executed_player=1, check_continue_after_execution=True),
                ),
            )
        )

    res_wwin = run_inference(
        GameStateInput(
            initial_co=co_2_1,
            days=(
                *days_to_day3,
                DayEvent(day=4, executed_player=1, check_continue_after_execution=False),
            ),
        )
    )
    assert_mathematical_invariants(res_wwin, game_continuing=False)
    assert len(res_wwin.alive_players) == 4
    assert res_wwin.prob_2lw == pytest.approx(1.0, abs=TOL)
    assert res_wwin.prob_1lw == pytest.approx(0.0, abs=TOL)


# =============================================================================
# 6. 当夜襲撃死への占い有効・事後破綻許容・既破綻偽役職の係数1（バグ6 & 3.5節）
# =============================================================================


def test_divining_night_killed_player_public_and_private() -> None:
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    day2 = DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=5))

    # 公開報告で前夜襲撃死(P5)を占う -> バリデータ通過＆正常計算
    res_pub = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                day2,
                DayEvent(
                    day=3,
                    morning_seer_reports=(
                        SeerReport(0, 5, Color.WHITE),
                        SeerReport(1, 6, Color.WHITE),
                    ),
                    morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
                ),
            ),
        )
    )
    assert_mathematical_invariants(res_pub)

    # 真占い師視点の private_seer_results でも当夜襲撃死(P5)への占いが正常成立
    res_priv = run_inference(
        GameStateInput(
            initial_co=co,
            days=(day2,),
            perspective=PerspectiveContext(
                perspective=PerspectiveType.TRUE_SEER,
                self_player=0,
                private_seer_results={2: (5, Color.WHITE)},
            ),
        )
    )
    assert_mathematical_invariants(res_priv)
    assert res_priv.role_probabilities[0][Role.SEER] == pytest.approx(1.0, abs=TOL)


def test_post_hoc_contradiction_and_already_broken_fake_factor_one() -> None:
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    # 2日目P4処刑、夜2にGJ（真狩人確定生存）
    day2_gj = DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=None))

    # 3日目朝: P0がP6黒（朝時点では公開盤面上で整合・|R_valid|=2）、P1がP6白、P2がP4白
    # 3日目昼: P6が単独狩人CO -> GJ後なのでP6真狩人確定（非狼確定）となり、P0の黒出しが事後破綻
    day3_post_hoc = DayEvent(
        day=3,
        morning_seer_reports=(
            SeerReport(0, 6, Color.BLACK),
            SeerReport(1, 6, Color.WHITE),
        ),
        morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
        bodyguard_cos=(6,),
        executed_player=None,
    )
    res_day3 = run_inference(GameStateInput(initial_co=co, days=(day2_gj, day3_post_hoc)))
    assert_mathematical_invariants(res_day3)
    assert res_day3.role_probabilities[6][Role.BODYGUARD] == pytest.approx(1.0, abs=TOL)
    assert res_day3.role_probabilities[0][Role.SEER] == pytest.approx(0.0, abs=TOL)
    assert res_day3.role_probabilities[1][Role.SEER] == pytest.approx(1.0, abs=TOL)

    # そのまま3日目昼P7処刑・夜3P6襲撃死 -> 4日目朝に既破綻済みP0(|R_valid|==0)が追加報告
    day3_complete = DayEvent(
        day=3,
        morning_seer_reports=(
            SeerReport(0, 6, Color.BLACK),
            SeerReport(1, 6, Color.WHITE),
        ),
        morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
        bodyguard_cos=(6,),
        executed_player=7,
        night_outcome=NightOutcome(attacked_player=6),
    )
    res_day4_black = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                day2_gj,
                day3_complete,
                DayEvent(
                    day=4,
                    morning_seer_reports=(
                        SeerReport(0, 8, Color.BLACK),
                        SeerReport(1, 8, Color.WHITE),
                    ),
                    morning_medium_reports=(MediumReport(2, 7, Color.BLACK),),
                ),
            ),
        )
    )
    res_day4_white = run_inference(
        GameStateInput(
            initial_co=co,
            days=(
                day2_gj,
                day3_complete,
                DayEvent(
                    day=4,
                    morning_seer_reports=(
                        SeerReport(0, 8, Color.WHITE),
                        SeerReport(1, 8, Color.WHITE),
                    ),
                    morning_medium_reports=(MediumReport(2, 7, Color.BLACK),),
                ),
            ),
        )
    )
    assert_mathematical_invariants(res_day4_black)
    assert_mathematical_invariants(res_day4_white)
    # 既破綻済み(|R_valid|==0)の偽占いP0は係数 1.0 で扱われるため、黒報告でも白報告でも事後分布は完全一致
    _assert_results_equal(res_day4_black, res_day4_white, tol=ORDER_TOL)


# =============================================================================
# 7. 真占い師視点の襲撃死当夜結果の非公開分離（バグ6対策）
# =============================================================================


def test_true_seer_death_night_private_result_isolation() -> None:
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    # 2日目P4処刑、夜2に占いCO P0 が襲撃死。3日目朝は生存占いCO P1 と霊能 P2 のみ公開報告。
    days = (
        DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=0)),
        DayEvent(
            day=3,
            morning_seer_reports=(SeerReport(1, 5, Color.WHITE),),
            morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
        ),
    )

    res_god = run_inference(GameStateInput(initial_co=co, days=days))
    res_seer_black = run_inference(
        GameStateInput(
            initial_co=co,
            days=days,
            perspective=PerspectiveContext(
                perspective=PerspectiveType.TRUE_SEER,
                self_player=0,
                private_seer_results={2: (5, Color.BLACK)},
            ),
        )
    )
    res_seer_white = run_inference(
        GameStateInput(
            initial_co=co,
            days=days,
            perspective=PerspectiveContext(
                perspective=PerspectiveType.TRUE_SEER,
                self_player=0,
                private_seer_results={2: (5, Color.WHITE)},
            ),
        )
    )

    assert_mathematical_invariants(res_god)
    assert_mathematical_invariants(res_seer_black)
    assert_mathematical_invariants(res_seer_white)

    # 非公開占い結果（襲撃死当夜のP5黒/白）は belief_pub には一切混入しない（神視点の belief_pub と完全一致）
    assert np.allclose(res_seer_black.belief_pub, res_god.belief_pub, atol=ORDER_TOL, rtol=0.0)
    assert np.allclose(res_seer_white.belief_pub, res_god.belief_pub, atol=ORDER_TOL, rtol=0.0)

    # 一方で belief_view は真占い師視点の非公開結果に応じて正しく乖離する
    assert 0.0 < res_god.role_probabilities[5][Role.WEREWOLF] < 1.0
    assert res_seer_black.role_probabilities[5][Role.WEREWOLF] == pytest.approx(1.0, abs=TOL)
    assert res_seer_white.role_probabilities[5][Role.WEREWOLF] == pytest.approx(0.0, abs=TOL)
    assert res_seer_black.role_probabilities[0][Role.SEER] == pytest.approx(1.0, abs=TOL)
    assert res_seer_white.role_probabilities[0][Role.SEER] == pytest.approx(1.0, abs=TOL)
