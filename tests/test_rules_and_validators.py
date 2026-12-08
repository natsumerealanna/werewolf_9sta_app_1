from __future__ import annotations

import itertools

import numpy as np
import pytest

from werewolf_9sta import (
    Color,
    DayEvent,
    Formation,
    GameStateInput,
    InitialCO,
    InitialSeerClaim,
    InvalidInputError,
    MediumReport,
    NightOutcome,
    PerspectiveContext,
    PerspectiveType,
    Role,
    SeerReport,
    UniformLikelihoodModel,
    compute_valid_colors_pub,
    day_constraints_mask,
    detect_formation,
    formation_mask,
    game_continue_mask,
    get_state_space,
    perspective_hand_mask,
    validate_game_state,
)


def _initial_co_for(seer_count: int, medium_count: int) -> InitialCO:
    seers = tuple(InitialSeerClaim(actor=i, target=8) for i in range(seer_count))
    mediums = tuple(range(seer_count, seer_count + medium_count))
    return InitialCO(seer_claims=seers, medium_cos=mediums)


# =============================================================================
# 1. バリデータテスト
# =============================================================================


class TestValidators:
    @pytest.mark.parametrize(
        ("seer_count", "medium_count", "expected"),
        [
            (1, 1, Formation.F1_1),
            (2, 1, Formation.F2_1),
            (3, 1, Formation.F3_1),
            (2, 2, Formation.F2_2),
        ],
    )
    def test_supported_formations(
        self, seer_count: int, medium_count: int, expected: Formation
    ) -> None:
        co = _initial_co_for(seer_count, medium_count)
        assert detect_formation(co) is expected
        assert validate_game_state(GameStateInput(initial_co=co)) is expected

    @pytest.mark.parametrize(
        ("seer_count", "medium_count"),
        [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2), (4, 1), (0, 0)],
    )
    def test_unsupported_formations_rejected(
        self, seer_count: int, medium_count: int
    ) -> None:
        co = _initial_co_for(seer_count, medium_count)
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co))

    def test_duplicate_co_and_initial_claim_errors(self) -> None:
        # 占-霊 重複CO
        co_overlap = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(1,),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co_overlap))

        # 占内重複actor
        co_dup_seer = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(0, 4)),
            medium_cos=(2,),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co_dup_seer))

        # 霊内重複actor
        co_dup_medium = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2, 2),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co_dup_medium))

        # 初日黒出し禁止
        co_black = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3, Color.BLACK), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co_black))

        # 初日自分占い禁止
        co_self = InitialCO(
            seer_claims=(InitialSeerClaim(0, 0), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co_self))

        # 占/霊 - 狩 重複CO（スライド禁止）
        co_2_1 = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co_2_1,
                    days=(DayEvent(day=2, bodyguard_cos=(0,)),),
                )
            )
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co_2_1,
                    days=(DayEvent(day=2, bodyguard_cos=(2,)),),
                )
            )

        # bool プレイヤーID拒否
        co_bool = InitialCO(
            seer_claims=(InitialSeerClaim(True, 3),),  # type: ignore[arg-type]
            medium_cos=(2,),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co_bool))

    def test_seer_target_eligibility_rules(self) -> None:
        co = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        # 2日目: P5処刑、夜2にP6襲撃死
        day2 = DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=6))

        # 許可1: 前夜襲撃死(P6)への占い（同時処理により有効）
        # 許可2: 他占い(P1)の既占い先(P4)への重ね占い（P0にとっては未占いなので有効）
        game_ok = GameStateInput(
            initial_co=co,
            days=(
                day2,
                DayEvent(
                    day=3,
                    morning_seer_reports=(
                        SeerReport(actor=0, target=4, color=Color.WHITE),
                        SeerReport(actor=1, target=6, color=Color.WHITE),
                    ),
                    morning_medium_reports=(MediumReport(actor=2, target=5, color=Color.WHITE),),
                ),
            ),
        )
        assert validate_game_state(game_ok) is Formation.F2_1

        # 拒否1: 前日処刑者(P5)への占い
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(
                        day2,
                        DayEvent(
                            day=3,
                            morning_seer_reports=(SeerReport(0, 5, Color.WHITE),),
                        ),
                    ),
                )
            )

        # 拒否2: 自身の既占い先(P3)への再占い
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(
                        day2,
                        DayEvent(
                            day=3,
                            morning_seer_reports=(SeerReport(0, 3, Color.WHITE),),
                        ),
                    ),
                )
            )

        # 拒否3: 前々夜襲撃死者(P6)への4日目朝占い
        day3 = DayEvent(
            day=3,
            morning_seer_reports=(SeerReport(0, 7, Color.WHITE),),
            executed_player=7,
            night_outcome=NightOutcome(attacked_player=8),
        )
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(
                        day2,
                        day3,
                        DayEvent(
                            day=4,
                            morning_seer_reports=(SeerReport(0, 6, Color.WHITE),),
                        ),
                    ),
                )
            )

    def test_day_sequence_and_midday_completeness(self) -> None:
        co = _initial_co_for(2, 1)
        # day番号が2から始まらない
        with pytest.raises(InvalidInputError):
            validate_game_state(GameStateInput(initial_co=co, days=(DayEvent(day=3),)))

        # 最終日で処刑なしなのに夜結果あり
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(DayEvent(day=2, executed_player=None, night_outcome=NightOutcome(None)),),
                )
            )

        # 途中日で夜結果欠落
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(
                        DayEvent(day=2, executed_player=5, night_outcome=None),
                        DayEvent(day=3),
                    ),
                )
            )

    def test_werewolf_perspective_validation(self) -> None:
        co = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        # GJ夜に attack_targets 未指定は拒否
        day2_gj = DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(None))
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2_gj,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.WEREWOLF,
                        self_player=7,
                        partner_wolf=8,
                    ),
                )
            )

        # GJ夜に正常な attack_targets 指定は許可
        assert (
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2_gj,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.WEREWOLF,
                        self_player=7,
                        partner_wolf=8,
                        attack_targets={2: 2},
                    ),
                )
            )
            is Formation.F2_1
        )

        # 仲間噛み拒否（GJ夜）
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2_gj,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.WEREWOLF,
                        self_player=7,
                        partner_wolf=8,
                        attack_targets={2: 8},
                    ),
                )
            )

        # 襲撃死夜に attack_targets が attacked_player と不一致なら拒否
        day2_kill = DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(6))
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2_kill,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.WEREWOLF,
                        self_player=7,
                        partner_wolf=8,
                        attack_targets={2: 4},
                    ),
                )
            )

        # 襲撃死夜は attack_targets 省略可
        assert (
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2_kill,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.WEREWOLF,
                        self_player=7,
                        partner_wolf=8,
                    ),
                )
            )
            is Formation.F2_1
        )

    def test_bodyguard_perspective_validation(self) -> None:
        co = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        # 狩人(P6)が夜2に襲撃死するケース：夜2の護衛指定は必須かつ許可、夜3の護衛指定は拒否
        day2 = DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=6))
        day3 = DayEvent(day=3, executed_player=7, night_outcome=NightOutcome(attacked_player=8))

        # 正常：襲撃死当夜(夜2)のみ護衛指定
        assert (
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2, day3),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.BODYGUARD,
                        self_player=6,
                        guard_targets={2: 0},
                    ),
                )
            )
            is Formation.F2_1
        )

        # 拒否：自己護衛
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.BODYGUARD,
                        self_player=6,
                        guard_targets={2: 6},
                    ),
                )
            )

        # 拒否：襲撃死翌夜(夜3)に護衛指定
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2, day3),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.BODYGUARD,
                        self_player=6,
                        guard_targets={2: 0, 3: 1},
                    ),
                )
            )

        # 拒否：市民視点で無関係な guard_targets を指定
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.VILLAGER,
                        self_player=3,
                        guard_targets={2: 0},
                    ),
                )
            )

    def test_true_seer_and_medium_perspective_validation(self) -> None:
        co = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        day2 = DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=6))
        day3 = DayEvent(
            day=3,
            morning_seer_reports=(SeerReport(0, 7, Color.BLACK),),
            morning_medium_reports=(MediumReport(2, 5, Color.WHITE),),
        )

        # 公開報告と一致する private_seer_results の重複指定は許容
        assert (
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2, day3),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.TRUE_SEER,
                        self_player=0,
                        private_seer_results={1: (3, Color.WHITE), 2: (7, Color.BLACK)},
                    ),
                )
            )
            is Formation.F2_1
        )

        # 公開報告と不一致な private_seer_results は拒否
        with pytest.raises(InvalidInputError):
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2, day3),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.TRUE_SEER,
                        self_player=0,
                        private_seer_results={2: (7, Color.WHITE)},
                    ),
                )
            )

        # 霊能(P2)が夜2に襲撃死した場合でも、当日処刑者(P5)の private_medium_results は許可
        day2_med_dead = DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(2))
        assert (
            validate_game_state(
                GameStateInput(
                    initial_co=co,
                    days=(day2_med_dead,),
                    perspective=PerspectiveContext(
                        perspective=PerspectiveType.TRUE_MEDIUM,
                        self_player=2,
                        private_medium_results={2: (5, Color.BLACK)},
                    ),
                )
            )
            is Formation.F2_1
        )


# =============================================================================
# 2. 論理制約テスト
# =============================================================================


class TestRules:
    def test_formation_mask_counts_and_benchmarks(self) -> None:
        space = get_state_space()
        model = UniformLikelihoodModel()

        # 4陣形の役職内訳のみの整合配役数
        assert int(np.sum(formation_mask(space, _initial_co_for(1, 1), Formation.F1_1))) == 420
        assert int(np.sum(formation_mask(space, _initial_co_for(2, 1), Formation.F2_1))) == 120
        assert int(np.sum(formation_mask(space, _initial_co_for(3, 1), Formation.F3_1))) == 120
        assert int(np.sum(formation_mask(space, _initial_co_for(2, 2), Formation.F2_2))) == 80

        # ベンチマーク1: 2-1初日（一方の占いCOが確定白対象＝霊能/対抗に白、他方がグレーに白 -> 60 + 40 = 100通り）
        co_bm1 = InitialCO(
            seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
            medium_cos=(2,),
        )
        m_bm1 = formation_mask(space, co_bm1, Formation.F2_1)
        ll_bm1 = model.initial_white_likelihood(space, co_bm1.seer_claims)
        assert int(np.sum(m_bm1 & (ll_bm1 > 0))) == 100

        # ベンチマーク2: 3-1白被り（2人がグレーP4に白被り、1人が霊能P3に白 -> 32 + 32 + 40 = 104通り）
        co_bm2 = InitialCO(
            seer_claims=(
                InitialSeerClaim(0, 4),
                InitialSeerClaim(1, 4),
                InitialSeerClaim(2, 3),
            ),
            medium_cos=(3,),
        )
        m_bm2 = formation_mask(space, co_bm2, Formation.F3_1)
        ll_bm2 = model.initial_white_likelihood(space, co_bm2.seer_claims)
        assert int(np.sum(m_bm2 & (ll_bm2 > 0))) == 104

    def test_bodyguard_co_1_1_special_rule_and_4bg_exclusion(self) -> None:
        space = get_state_space()
        alive_all = frozenset(range(9))

        # 1-1: 狂人による狩人騙りを許容
        co_1_1 = InitialCO(seer_claims=(InitialSeerClaim(0, 2),), medium_cos=(1,))
        f_1_1 = formation_mask(space, co_1_1, Formation.F1_1)
        d_1_1 = day_constraints_mask(
            space=space,
            formation=Formation.F1_1,
            seer_cos=frozenset({0}),
            medium_cos=frozenset({1}),
            alive_start=alive_all,
            cum_bg_cos=frozenset({2, 3}),
            executed_player=None,
            check_continue_after_execution=True,
        )
        valid_1_1 = f_1_1 & d_1_1
        # P3 が狂人かつ P2 が真狩人となる配役が含まれる
        assert np.any(
            valid_1_1
            & (space.assignments[:, 2] == Role.BODYGUARD)
            & (space.assignments[:, 3] == Role.MADMAN)
        )

        # 1-1: 4狩COは全除外
        d_1_1_4bg = day_constraints_mask(
            space=space,
            formation=Formation.F1_1,
            seer_cos=frozenset({0}),
            medium_cos=frozenset({1}),
            alive_start=alive_all,
            cum_bg_cos=frozenset({2, 3, 4, 5}),
            executed_player=None,
            check_continue_after_execution=True,
        )
        assert not np.any(f_1_1 & d_1_1_4bg)

        # 2-1 / 3-1 / 2-2: 狩人CO者は狩人・人狼のみ（狂人は除外）
        for formation in (Formation.F2_1, Formation.F3_1, Formation.F2_2):
            d_other = day_constraints_mask(
                space=space,
                formation=formation,
                seer_cos=frozenset({0, 1}),
                medium_cos=frozenset({2}),
                alive_start=alive_all,
                cum_bg_cos=frozenset({4, 5}),
                executed_player=None,
                check_continue_after_execution=True,
            )
            assert not np.any(d_other & (space.assignments[:, 4] == Role.MADMAN))
            assert not np.any(d_other & (space.assignments[:, 5] == Role.MADMAN))

    def test_bodyguard_counter_co_obligation(self) -> None:
        space = get_state_space()
        # 真狩人生存時は必ず cum_bg_cos に含まれる
        alive_start = frozenset({0, 1, 2, 3, 4, 5, 6})
        mask = day_constraints_mask(
            space=space,
            formation=Formation.F2_1,
            seer_cos=frozenset({0, 1}),
            medium_cos=frozenset({2}),
            alive_start=alive_start,
            cum_bg_cos=frozenset({3}),
            executed_player=None,
            check_continue_after_execution=True,
        )
        # 真狩人が生存者 P4 なら P3 単体狩COと矛盾（False）
        assert not np.any(mask & (space.bodyguard_idx == 4))
        # 真狩人が既に死亡した P8 なら、生存者 P3(人狼) の偽単独狩COが許容される（True）
        assert np.any(
            mask & (space.bodyguard_idx == 8) & (space.assignments[:, 3] == Role.WEREWOLF)
        )

    def test_uncoed_execution_non_bg_and_continue_flag(self) -> None:
        space = get_state_space()
        # 5人生存から P4 を無CO処刑 -> 残り4人（P0, P1, P2, P3）
        alive_start = frozenset({0, 1, 2, 3, 4})

        # 継続フラグON: 無CO処刑者P4は非狩人 かつ 残り4人で W=2 は全除外（W=1のみ生存）
        mask_on = day_constraints_mask(
            space=space,
            formation=Formation.F2_1,
            seer_cos=frozenset({0, 1}),
            medium_cos=frozenset({2}),
            alive_start=alive_start,
            cum_bg_cos=frozenset(),
            executed_player=4,
            check_continue_after_execution=True,
        )
        assert not np.any(mask_on & (space.assignments[:, 4] == Role.BODYGUARD))

        alive_after = tuple(alive_start - {4})
        w_after = np.isin(space.wolf_pairs[:, 0], alive_after).astype(int) + np.isin(
            space.wolf_pairs[:, 1], alive_after
        ).astype(int)
        assert not np.any(mask_on & (w_after == 2))
        assert not np.any(mask_on & (w_after == 0))
        assert np.any(mask_on & (w_after == 1))

        # 継続フラグOFF: 無CO処刑者の非狩人制約は残るが、残り4人で W=2 も残る
        mask_off = day_constraints_mask(
            space=space,
            formation=Formation.F2_1,
            seer_cos=frozenset({0, 1}),
            medium_cos=frozenset({2}),
            alive_start=alive_start,
            cum_bg_cos=frozenset(),
            executed_player=4,
            check_continue_after_execution=False,
        )
        assert not np.any(mask_off & (space.assignments[:, 4] == Role.BODYGUARD))
        assert np.any(mask_off & (w_after == 2))

        # game_continue_mask 単体検証
        c4 = game_continue_mask(space, frozenset({0, 1, 2, 3}))
        assert np.array_equal(c4, w_after == 1)

    def test_perspective_hand_mask(self) -> None:
        space = get_state_space()
        assert int(np.sum(perspective_hand_mask(space, PerspectiveContext()))) == 30_240

        m_wolf = perspective_hand_mask(
            space,
            PerspectiveContext(
                perspective=PerspectiveType.WEREWOLF,
                self_player=0,
                partner_wolf=1,
            ),
        )
        assert int(np.sum(m_wolf)) == 840  # P(7, 4)

        m_seer = perspective_hand_mask(
            space,
            PerspectiveContext(
                perspective=PerspectiveType.TRUE_SEER,
                self_player=0,
                private_seer_results={1: (1, Color.WHITE), 2: (2, Color.BLACK)},
            ),
        )
        assert np.all(space.assignments[m_seer, 0] == Role.SEER)
        assert np.all(space.assignments[m_seer, 1] != Role.WEREWOLF)
        assert np.all(space.assignments[m_seer, 2] == Role.WEREWOLF)


# =============================================================================
# 3. 行動尤度テスト
# =============================================================================


class TestLikelihood:
    def test_initial_white_likelihood(self) -> None:
        space = get_state_space()
        model = UniformLikelihoodModel()
        ll = model.initial_white_likelihood(
            space,
            (InitialSeerClaim(actor=0, target=3, color=Color.WHITE),),
        )

        is_true = space.assignments[:, 0] == Role.SEER
        t_wolf = space.assignments[:, 3] == Role.WEREWOLF

        assert np.allclose(ll[is_true & (~t_wolf)], 1.0 / 6.0)
        assert np.all(ll[is_true & t_wolf] == 0.0)
        assert np.allclose(ll[~is_true], 1.0 / 8.0)

    def test_night_transition_general_perspective_exact(self) -> None:
        space = get_state_space()
        model = UniformLikelihoodModel()
        # N=8 (P8が昼処刑済み -> 生存0..7)
        alive_exec = frozenset(range(8))

        # GJ の厳密値検証
        ll_gj = model.night_transition_likelihood(
            space=space,
            alive_exec=alive_exec,
            night_outcome=NightOutcome(None),
            perspective=PerspectiveType.GOD,
        )
        # 2LW生存(non_wolf=6), 狩人生存(P3=BG) -> (6-1)/(6*7) = 5/42
        idx_2lw_bg_alive = np.where(
            (space.wolf_pairs[:, 0] == 6)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 3)
        )[0][0]
        assert np.isclose(ll_gj[idx_2lw_bg_alive], 5.0 / 42.0)

        # 1LW生存(P7,P8が狼 -> 生存狼1, non_wolf=7), 狩人生存(P3=BG) -> (7-1)/(7*7) = 6/49
        idx_1lw_bg_alive = np.where(
            (space.wolf_pairs[:, 0] == 7)
            & (space.wolf_pairs[:, 1] == 8)
            & (space.bodyguard_idx == 3)
        )[0][0]
        assert np.isclose(ll_gj[idx_1lw_bg_alive], 6.0 / 49.0)

        # 狩人死亡(P8=BG) -> GJ確率 0.0
        idx_bg_dead = np.where(
            (space.wolf_pairs[:, 0] == 6)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 8)
        )[0][0]
        assert ll_gj[idx_bg_dead] == 0.0

        # 襲撃死 k=3:
        ll_k3 = model.night_transition_likelihood(
            space=space,
            alive_exec=alive_exec,
            night_outcome=NightOutcome(3),
            perspective=PerspectiveType.GOD,
        )
        # k=3 が真狩人(自己護衛不可), non_wolf=6 -> 1/6
        assert np.isclose(ll_k3[idx_2lw_bg_alive], 1.0 / 6.0)
        # k=3 が非狩人かつ狩人死亡(P8=BG), non_wolf=6 -> 1/6
        assert np.isclose(ll_k3[idx_bg_dead], 1.0 / 6.0)
        # k=3 が非狩人かつ狩人生存(P2=BG), non_wolf=6 -> (8-2)/(6*7) = 6/42 = 1/7
        idx_k3_not_bg = np.where(
            (space.wolf_pairs[:, 0] == 6)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 2)
        )[0][0]
        assert np.isclose(ll_k3[idx_k3_not_bg], 6.0 / 42.0)

        # 確率の総和が全状態で 1.0 であることを検証（2LW・狩人生存状態）
        total_prob = ll_gj[idx_2lw_bg_alive]
        for k in alive_exec:
            total_prob += model.night_transition_likelihood(
                space, alive_exec, NightOutcome(k), PerspectiveType.GOD
            )[idx_2lw_bg_alive]
        assert np.isclose(total_prob, 1.0)

    def test_night_transition_bodyguard_perspective_exact(self) -> None:
        space = get_state_space()
        model = UniformLikelihoodModel()
        alive_exec = frozenset(range(8))  # N=8

        # 真狩人 P3 が P0 を護衛、狼ペア=(6,7) -> non_wolf=6
        idx_bg3_g0_nonwolf = np.where(
            (space.wolf_pairs[:, 0] == 6)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 3)
        )[0][0]
        # 狼ペア=(0,7)（護衛先P0が人狼）
        idx_bg3_g0_wolf = np.where(
            (space.wolf_pairs[:, 0] == 0)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 3)
        )[0][0]

        # GJ: 護衛先非狼なら 1/6、人狼なら 0
        ll_gj = model.night_transition_likelihood(
            space, alive_exec, NightOutcome(None), PerspectiveType.BODYGUARD, guard_target=0
        )
        assert np.isclose(ll_gj[idx_bg3_g0_nonwolf], 1.0 / 6.0)
        assert ll_gj[idx_bg3_g0_wolf] == 0.0

        # 護衛先 P0 襲撃死は 0.0
        ll_k0 = model.night_transition_likelihood(
            space, alive_exec, NightOutcome(0), PerspectiveType.BODYGUARD, guard_target=0
        )
        assert ll_k0[idx_bg3_g0_nonwolf] == 0.0

        # 真狩人 P3 自身が襲撃死した当夜：護衛有効（P0 != P3 なので 1/6）
        ll_k3 = model.night_transition_likelihood(
            space, alive_exec, NightOutcome(3), PerspectiveType.BODYGUARD, guard_target=0
        )
        assert np.isclose(ll_k3[idx_bg3_g0_nonwolf], 1.0 / 6.0)

        # 翌夜（P3が前夜襲撃死で不在 -> 護衛なし遷移へ切替）
        alive_next = frozenset({0, 1, 2, 4, 5, 6, 7})  # N=7, non_wolf=5 for wolves(6,7)
        ll_next_gj = model.night_transition_likelihood(
            space, alive_next, NightOutcome(None), PerspectiveType.BODYGUARD, guard_target=None
        )
        assert ll_next_gj[idx_bg3_g0_nonwolf] == 0.0

        ll_next_k0 = model.night_transition_likelihood(
            space, alive_next, NightOutcome(0), PerspectiveType.BODYGUARD, guard_target=None
        )
        assert np.isclose(ll_next_k0[idx_bg3_g0_nonwolf], 1.0 / 5.0)

    def test_night_transition_werewolf_perspective_exact(self) -> None:
        space = get_state_space()
        model = UniformLikelihoodModel()
        alive_exec = frozenset(range(8))  # N=8

        # 狼ペア=(6,7), 襲撃先 a_d = 3
        idx_a3_is_bg = np.where(
            (space.wolf_pairs[:, 0] == 6)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 3)
        )[0][0]
        idx_a3_not_bg_alive = np.where(
            (space.wolf_pairs[:, 0] == 6)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 2)
        )[0][0]
        idx_bg_dead = np.where(
            (space.wolf_pairs[:, 0] == 6)
            & (space.wolf_pairs[:, 1] == 7)
            & (space.bodyguard_idx == 8)
        )[0][0]

        # GJ時：自己護衛不可により襲撃先 P3 が狩人なら 0.0（非狩人確定）、狩人死亡も 0.0、狩人生存かつ非狩人なら 1/(N-1) = 1/7
        ll_gj = model.night_transition_likelihood(
            space, alive_exec, NightOutcome(None), PerspectiveType.WEREWOLF, attack_target=3
        )
        assert ll_gj[idx_a3_is_bg] == 0.0
        assert ll_gj[idx_bg_dead] == 0.0
        assert np.isclose(ll_gj[idx_a3_not_bg_alive], 1.0 / 7.0)

        # 襲撃死時（k=3）: P3が狩人または狩人死亡なら 1.0、狩人生存かつP3非狩人なら (N-2)/(N-1) = 6/7
        ll_kill = model.night_transition_likelihood(
            space, alive_exec, NightOutcome(3), PerspectiveType.WEREWOLF, attack_target=3
        )
        assert ll_kill[idx_a3_is_bg] == 1.0
        assert ll_kill[idx_bg_dead] == 1.0
        assert np.isclose(ll_kill[idx_a3_not_bg_alive], 6.0 / 7.0)

    def test_valid_colors_pub_and_morning_reports_order_independence(self) -> None:
        space = get_state_space()
        model = UniformLikelihoodModel()

        # 2-1盤面: 占いCO={0,1}, 霊能CO={2}, 初日白 0->3, 1->4
        co = InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        )
        base_pub = formation_mask(space, co, Formation.F2_1) & (
            model.initial_white_likelihood(space, co.seer_claims) > 0
        )

        # ケース1: |R_valid| == 2（P0が真の配役において、グレーP5は白も黒もあり得る）
        r2 = compute_valid_colors_pub(space, base_pub, actor=0, target=5, is_seer=True)
        assert r2 == frozenset({Color.WHITE, Color.BLACK})

        # ケース2: |R_valid| == 1（P0が真の配役において、P1は狂人確定＝白のみ）
        r1 = compute_valid_colors_pub(space, base_pub, actor=0, target=1, is_seer=True)
        assert r1 == frozenset({Color.WHITE})

        # ケース3: |R_valid| == 0（P0が公開盤面上で既に真の目が消滅している状態）
        pub_p0_dead_true = base_pub & (space.assignments[:, 0] != Role.SEER)
        r0 = compute_valid_colors_pub(space, pub_p0_dead_true, actor=0, target=5, is_seer=True)
        assert r0 == frozenset()

        # 偽役職に対する尤度分岐検証 (|R_valid| = 2 -> 0.5, 1 -> 1.0/0.0, 0 -> 1.0)
        fake_p0 = space.assignments[:, 0] != Role.SEER
        ll_r2 = model.morning_reports_likelihood(
            space, base_pub, (SeerReport(0, 5, Color.BLACK),), ()
        )
        assert np.all(ll_r2[fake_p0] == 0.5)

        ll_r1_ok = model.morning_reports_likelihood(
            space, base_pub, (SeerReport(0, 1, Color.WHITE),), ()
        )
        ll_r1_ng = model.morning_reports_likelihood(
            space, base_pub, (SeerReport(0, 1, Color.BLACK),), ()
        )
        assert np.all(ll_r1_ok[fake_p0] == 1.0)
        assert np.all(ll_r1_ng[fake_p0] == 0.0)

        ll_r0 = model.morning_reports_likelihood(
            space, pub_p0_dead_true, (SeerReport(0, 5, Color.BLACK),), ()
        )
        assert np.all(ll_r0[fake_p0] == 1.0)

        # 順序非依存性検証：複数占い報告＋霊能報告の任意の順列で完全一致すること
        seer_reps = [
            SeerReport(0, 5, Color.BLACK),
            SeerReport(1, 5, Color.WHITE),
        ]
        med_reps = [
            MediumReport(2, 6, Color.WHITE),
        ]
        ref = model.morning_reports_likelihood(
            space, base_pub, tuple(seer_reps), tuple(med_reps)
        )
        for perm_s in itertools.permutations(seer_reps):
            out = model.morning_reports_likelihood(
                space, base_pub, tuple(perm_s), tuple(med_reps)
            )
            assert np.array_equal(out, ref)

        # 同時評価の検証: 2-2盤面で霊能2名が逆色を報告しても、順序によらず結果が完全一致する
        co_2_2 = InitialCO(
            seer_claims=(InitialSeerClaim(0, 4), InitialSeerClaim(1, 5)),
            medium_cos=(2, 3),
        )
        pub_2_2 = formation_mask(space, co_2_2, Formation.F2_2) & (
            model.initial_white_likelihood(space, co_2_2.seer_claims) > 0
        )
        s_reps_2_2 = [SeerReport(0, 6, Color.BLACK), SeerReport(1, 7, Color.WHITE)]
        m_reps_2_2 = [MediumReport(2, 6, Color.BLACK), MediumReport(3, 6, Color.WHITE)]
        ref_2_2 = model.morning_reports_likelihood(
            space, pub_2_2, tuple(s_reps_2_2), tuple(m_reps_2_2)
        )
        for perm_s in itertools.permutations(s_reps_2_2):
            for perm_m in itertools.permutations(m_reps_2_2):
                out = model.morning_reports_likelihood(
                    space, pub_2_2, tuple(perm_s), tuple(perm_m)
                )
                assert np.array_equal(out, ref_2_2)
