from __future__ import annotations

import numpy as np
import pytest

from werewolf_9sta import (
    PLAYER_COUNT,
    BoardContradictionError,
    Color,
    DayEvent,
    Formation,
    GameStateInput,
    InferenceEngine,
    InitialCO,
    InitialSeerClaim,
    InvalidInputError,
    MediumReport,
    NightOutcome,
    PerspectiveContext,
    PerspectiveType,
    Role,
    SeerReport,
    run_inference,
)


def test_smoke_2_1_day2_initial_god_perspective() -> None:
    # 2-1初日: 占いCO={0,1}, 霊能CO={2}, P0->P2(霊能白: 60通り), P1->P3(グレー白: 40通り) -> 計100通り
    game = GameStateInput(
        initial_co=InitialCO(
            seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
            medium_cos=(2,),
        )
    )
    res = run_inference(game)

    assert res.formation is Formation.F2_1
    assert res.valid_state_count_pub == 100
    assert res.valid_state_count_view == 100
    assert np.isclose(res.belief_pub.sum(), 1.0)
    assert np.isclose(res.belief_view.sum(), 1.0)
    assert np.array_equal(res.belief_pub, res.belief_view)
    assert res.alive_players == tuple(range(PLAYER_COUNT))
    assert res.executed_players == ()

    # 各プレイヤーの全役職確率の和は 1.0、COパターン確率・2wペア確率の和も 1.0
    assert set(res.role_probabilities.keys()) == set(range(PLAYER_COUNT))
    for pid in range(PLAYER_COUNT):
        assert set(res.role_probabilities[pid].keys()) == set(Role)
        assert np.isclose(sum(res.role_probabilities[pid].values()), 1.0)
    assert np.isclose(sum(res.co_assignment_probabilities.values()), 1.0)
    assert np.isclose(sum(res.all_2w_pair_probabilities.values()), 1.0)
    assert all(i < j for i, j in res.all_2w_pair_probabilities)

    # 2日目280秒時点は 2LW 確定 -> 条件付き2層出力は None
    assert np.isclose(res.prob_2lw, 1.0)
    assert np.isclose(res.prob_1lw, 0.0)
    assert res.conditional_alive_2w_pair_probabilities is None
    assert res.conditional_1lw_probabilities is None


def test_smoke_intermediate_phase_tracking() -> None:
    co = InitialCO(
        seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
        medium_cos=(2,),
    )

    # 2日目処刑直後・夜未進行（P5処刑）
    game_after_exec = GameStateInput(
        initial_co=co,
        days=(DayEvent(day=2, executed_player=5, night_outcome=None),),
    )
    res_exec = run_inference(game_after_exec)
    assert res_exec.alive_players == (0, 1, 2, 3, 4, 6, 7, 8)
    assert res_exec.executed_players == (5,)
    assert np.isclose(res_exec.belief_view.sum(), 1.0)

    # 3日目朝報告直後・処刑前（夜2にP6襲撃死、3日目朝に霊能P2がP5白報告）
    game_day3_morning = GameStateInput(
        initial_co=co,
        days=(
            DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=6)),
            DayEvent(
                day=3,
                morning_seer_reports=(
                    SeerReport(0, 7, Color.WHITE),
                    SeerReport(1, 8, Color.WHITE),
                ),
                morning_medium_reports=(MediumReport(2, 5, Color.WHITE),),
                executed_player=None,
                night_outcome=None,
            ),
        ),
    )
    res_morning = run_inference(game_day3_morning)
    assert res_morning.alive_players == (0, 1, 2, 3, 4, 7, 8)
    assert res_morning.executed_players == (5,)
    assert np.isclose(res_morning.belief_view.sum(), 1.0)
    # 確定霊能P2が処刑者P5に白報告 -> 2LW確定のため条件付き出力は None
    assert np.isclose(res_morning.prob_2lw, 1.0)
    assert np.isclose(res_morning.prob_1lw, 0.0)
    assert res_morning.conditional_alive_2w_pair_probabilities is None
    assert res_morning.conditional_1lw_probabilities is None


def test_smoke_undetermined_2lw_1lw_two_layer_output() -> None:
    # 2-1盤面で2日目グレーP5処刑、夜2に確定霊能P2が襲撃死 -> P5の色が未確定（2LW/1LW混在）
    game = GameStateInput(
        initial_co=InitialCO(
            seer_claims=(InitialSeerClaim(0, 3), InitialSeerClaim(1, 4)),
            medium_cos=(2,),
        ),
        days=(
            DayEvent(day=2, executed_player=5, night_outcome=NightOutcome(attacked_player=2)),
        ),
    )
    res = InferenceEngine().evaluate(game)

    assert res.alive_players == (0, 1, 3, 4, 6, 7, 8)
    assert res.executed_players == (5,)
    assert res.prob_2lw > 0.0
    assert res.prob_1lw > 0.0
    assert np.isclose(res.prob_2lw + res.prob_1lw, 1.0)

    # 未確定盤面なので2層出力が両方とも非 None かつ各総和 1.0
    cond_pairs = res.conditional_alive_2w_pair_probabilities
    cond_1lw = res.conditional_1lw_probabilities
    assert cond_pairs is not None
    assert cond_1lw is not None
    assert np.isclose(sum(cond_pairs.values()), 1.0)
    assert np.isclose(sum(cond_1lw.values()), 1.0)

    # 生者のみ2wペア確率は生存者同士の正規化ペアのみを含む
    alive_set = set(res.alive_players)
    assert all(i < j and i in alive_set and j in alive_set for i, j in cond_pairs)

    # 条件付き1LW確率は生存者全員をキーに持ち、非狼確定の占いCO者にも 0.0 を明示格納
    assert set(cond_1lw.keys()) == alive_set
    assert cond_1lw[0] == 0.0
    assert cond_1lw[1] == 0.0


def test_smoke_board_contradictions() -> None:
    # ケース1: 公開盤面破綻（1-1陣形で真占いP0が3日目朝に確定霊能P1へ黒出し）
    game_pub_contradiction = GameStateInput(
        initial_co=InitialCO(
            seer_claims=(InitialSeerClaim(0, 2),),
            medium_cos=(1,),
        ),
        days=(
            DayEvent(day=2, executed_player=3, night_outcome=NightOutcome(attacked_player=4)),
            DayEvent(
                day=3,
                morning_seer_reports=(SeerReport(0, 1, Color.BLACK),),
                morning_medium_reports=(MediumReport(1, 3, Color.WHITE),),
            ),
        ),
    )
    with pytest.raises(BoardContradictionError):
        run_inference(game_pub_contradiction)

    # ケース2: 視点破綻（1-1陣形で真占いCOのP0を市民視点の自プレイヤーに指定）
    game_view_contradiction = GameStateInput(
        initial_co=InitialCO(
            seer_claims=(InitialSeerClaim(0, 2),),
            medium_cos=(1,),
        ),
        perspective=PerspectiveContext(
            perspective=PerspectiveType.VILLAGER,
            self_player=0,
        ),
    )
    with pytest.raises(BoardContradictionError):
        run_inference(game_view_contradiction)


def test_smoke_invalid_input_raises() -> None:
    # 対象外陣形 1-2
    bad_game = GameStateInput(
        initial_co=InitialCO(
            seer_claims=(InitialSeerClaim(0, 3),),
            medium_cos=(1, 2),
        )
    )
    with pytest.raises(InvalidInputError):
        run_inference(bad_game)
