from __future__ import annotations

import pytest

from werewolf_9sta import (
    PLAYER_COUNT,
    ROLE_COUNTS,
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

TOL: float = 1e-9
_UNDETERMINED_EPS: float = 1e-15


def assert_mathematical_invariants(
    result: InferenceResult,
    *,
    game_continuing: bool = True,
) -> None:
    """推論結果が満たすべきすべての数学的保存則・整合性条件を abs=1e-9 で検証する。"""
    # 1. 事後分布の正規化と非負性
    assert float(result.belief_pub.sum()) == pytest.approx(1.0, abs=TOL)
    assert float(result.belief_view.sum()) == pytest.approx(1.0, abs=TOL)
    assert bool((result.belief_pub >= 0.0).all())
    assert bool((result.belief_view >= 0.0).all())

    # 2. 各プレイヤーの役職確率和 = 1.0
    assert set(result.role_probabilities.keys()) == set(range(PLAYER_COUNT))
    for pid in range(PLAYER_COUNT):
        probs = result.role_probabilities[pid]
        assert set(probs.keys()) == set(Role)
        assert all(p >= 0.0 for p in probs.values())
        assert sum(probs.values()) == pytest.approx(1.0, abs=TOL)

    # 3. 役職ごとの人数保存則（市民3・人狼2・占い1・霊能1・狩人1・狂人1）
    for role, expected_count in ROLE_COUNTS.items():
        role_sum = sum(result.role_probabilities[pid][role] for pid in range(PLAYER_COUNT))
        assert role_sum == pytest.approx(float(expected_count), abs=TOL)

    # 4. 残存人狼数の保存則
    if game_continuing:
        assert result.prob_2lw + result.prob_1lw == pytest.approx(1.0, abs=TOL)

    # 5. 全体2wペア確率の保存則と個人人狼確率との周辺一致
    assert sum(result.all_2w_pair_probabilities.values()) == pytest.approx(1.0, abs=TOL)
    for (i, j), prob in result.all_2w_pair_probabilities.items():
        assert 0 <= i < j < PLAYER_COUNT
        assert prob > 0.0

    for pid in range(PLAYER_COUNT):
        marginal_wolf = sum(
            prob
            for (i, j), prob in result.all_2w_pair_probabilities.items()
            if pid == i or pid == j
        )
        assert marginal_wolf == pytest.approx(
            result.role_probabilities[pid][Role.WEREWOLF], abs=TOL
        )

    # 6. CO内訳パターン確率の和 = 1.0
    assert sum(result.co_assignment_probabilities.values()) == pytest.approx(1.0, abs=TOL)
    assert all(prob > 0.0 for prob in result.co_assignment_probabilities.values())

    # 7. 2層出力の整合性
    is_undetermined = result.prob_2lw > _UNDETERMINED_EPS and result.prob_1lw > _UNDETERMINED_EPS
    if is_undetermined:
        cond_pairs = result.conditional_alive_2w_pair_probabilities
        cond_1lw = result.conditional_1lw_probabilities
        assert cond_pairs is not None
        assert cond_1lw is not None
        assert sum(cond_pairs.values()) == pytest.approx(1.0, abs=TOL)
        assert sum(cond_1lw.values()) == pytest.approx(1.0, abs=TOL)

        alive_set = set(result.alive_players)
        for (i, j), prob in cond_pairs.items():
            assert i < j
            assert i in alive_set and j in alive_set
            assert prob > 0.0

        assert set(cond_1lw.keys()) == alive_set
        assert all(p >= 0.0 for p in cond_1lw.values())
    else:
        assert result.conditional_alive_2w_pair_probabilities is None
        assert result.conditional_1lw_probabilities is None


# =============================================================================
# 4陣形 × 代表盤面での保存則テスト
# =============================================================================


def test_invariants_across_all_four_formations() -> None:
    games = [
        # 1-1（狩人2CO含む）
        GameStateInput(
            initial_co=InitialCO(
                seer_claims=(InitialSeerClaim(0, 2),),
                medium_cos=(1,),
            ),
            days=(
                DayEvent(
                    day=2,
                    bodyguard_cos=(3, 4),
                    executed_player=5,
                    night_outcome=NightOutcome(attacked_player=6),
                ),
                DayEvent(
                    day=3,
                    morning_seer_reports=(SeerReport(0, 7, Color.BLACK),),
                    morning_medium_reports=(MediumReport(1, 5, Color.WHITE),),
                ),
            ),
        ),
        # 2-1（霊能襲撃死による未確定盤面）
        GameStateInput(
            initial_co=InitialCO(
                seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
                medium_cos=(2,),
            ),
            days=(
                DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=2)),
                DayEvent(
                    day=3,
                    morning_seer_reports=(
                        SeerReport(0, 5, Color.BLACK),
                        SeerReport(1, 5, Color.WHITE),
                    ),
                ),
            ),
        ),
        # 3-1（白被り＋GJ）
        GameStateInput(
            initial_co=InitialCO(
                seer_claims=(
                    InitialSeerClaim(0, 3),
                    InitialSeerClaim(1, 4),
                    InitialSeerClaim(2, 4),
                ),
                medium_cos=(3,),
            ),
            days=(
                DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=None)),
                DayEvent(
                    day=3,
                    morning_seer_reports=(
                        SeerReport(0, 6, Color.WHITE),
                        SeerReport(1, 7, Color.BLACK),
                        SeerReport(2, 8, Color.WHITE),
                    ),
                    morning_medium_reports=(MediumReport(3, 5, Color.WHITE),),
                ),
            ),
        ),
        # 2-2（霊能割れによる未確定盤面）
        GameStateInput(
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
                ),
            ),
        ),
    ]

    for game in games:
        result = run_inference(game)
        assert_mathematical_invariants(result, game_continuing=True)


# =============================================================================
# 全7視点での保存則テスト
# =============================================================================


def test_invariants_across_all_seven_perspectives() -> None:
    # 共通2-1盤面: 占いCO={0,1}, 霊能CO={2}, 2日目P4処刑, 夜2にP6襲撃死, 3日目朝報告
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    )
    days_kill = (
        DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=6)),
        DayEvent(
            day=3,
            morning_seer_reports=(
                SeerReport(0, 5, Color.BLACK),
                SeerReport(1, 5, Color.WHITE),
            ),
            morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
        ),
    )

    # 1. GOD
    assert_mathematical_invariants(
        run_inference(GameStateInput(initial_co=co, days=days_kill, perspective=PerspectiveContext()))
    )

    # 2. VILLAGER（グレーP3）
    assert_mathematical_invariants(
        run_inference(
            GameStateInput(
                initial_co=co,
                days=days_kill,
                perspective=PerspectiveContext(perspective=PerspectiveType.VILLAGER, self_player=3),
            )
        )
    )

    # 3. BODYGUARD（P7が夜2にP2を護衛）
    assert_mathematical_invariants(
        run_inference(
            GameStateInput(
                initial_co=co,
                days=days_kill,
                perspective=PerspectiveContext(
                    perspective=PerspectiveType.BODYGUARD,
                    self_player=7,
                    guard_targets={2: 2},
                ),
            )
        )
    )

    # 4. TRUE_SEER（P0、公開報告と整合する非公開占い結果）
    assert_mathematical_invariants(
        run_inference(
            GameStateInput(
                initial_co=co,
                days=days_kill,
                perspective=PerspectiveContext(
                    perspective=PerspectiveType.TRUE_SEER,
                    self_player=0,
                    private_seer_results={1: (2, Color.WHITE), 2: (5, Color.BLACK)},
                ),
            )
        )
    )

    # 5. TRUE_MEDIUM（P2、公開報告と整合する非公開霊能結果）
    assert_mathematical_invariants(
        run_inference(
            GameStateInput(
                initial_co=co,
                days=days_kill,
                perspective=PerspectiveContext(
                    perspective=PerspectiveType.TRUE_MEDIUM,
                    self_player=2,
                    private_medium_results={2: (4, Color.WHITE)},
                ),
            )
        )
    )

    # 6. MADMAN（P1）
    assert_mathematical_invariants(
        run_inference(
            GameStateInput(
                initial_co=co,
                days=days_kill,
                perspective=PerspectiveContext(perspective=PerspectiveType.MADMAN, self_player=1),
            )
        )
    )

    # 7. WEREWOLF（P5 & P8 ペア、GJ夜含むケースで検証）
    days_gj = (
        DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=None)),
        DayEvent(
            day=3,
            morning_seer_reports=(
                SeerReport(0, 5, Color.BLACK),
                SeerReport(1, 5, Color.WHITE),
            ),
            morning_medium_reports=(MediumReport(2, 4, Color.WHITE),),
        ),
    )
    assert_mathematical_invariants(
        run_inference(
            GameStateInput(
                initial_co=co,
                days=days_gj,
                perspective=PerspectiveContext(
                    perspective=PerspectiveType.WEREWOLF,
                    self_player=5,
                    partner_wolf=8,
                    attack_targets={2: 2},
                ),
            )
        )
    )
