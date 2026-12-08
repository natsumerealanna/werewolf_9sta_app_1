from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from test_invariants import assert_mathematical_invariants

from werewolf_9sta import (
    PLAYER_COUNT,
    BoardContradictionError,
    Color,
    Formation,
    PerspectiveType,
    Role,
    run_inference,
)
from werewolf_9sta_ui import (
    ROLE_COLUMNS,
    ROLE_LABELS,
    DraftDayEvent,
    DraftMediumReport,
    DraftSeerClaim,
    DraftSeerReport,
    UIDraftState,
    build_co_assignment_df,
    build_role_probability_df,
    build_two_wolf_tables,
    draft_from_json,
    draft_to_game_state,
    draft_to_json,
    format_engine_error,
    format_perspective_summary,
    format_phase_summary,
)


@dataclass(frozen=True)
class RealGameScenario:
    scenario_id: str
    description: str
    draft: UIDraftState
    expected_formation: Formation
    expected_perspective: PerspectiveType
    game_continuing: bool = True
    expect_undetermined_2w: bool = False


def _build_15_real_game_scenarios() -> tuple[RealGameScenario, ...]:
    scenarios: list[RealGameScenario] = []

    # 1. [1-1 / GOD] 2日目昼に3狩CO（狂人狩人騙り許容）、処刑直後（夜進行前）評価
    scenarios.append(
        RealGameScenario(
            scenario_id="g01_1_1_bg_madman_co_post_exec_god",
            description="1-1陣形・2日目昼3狩CO（狂人騙り含む）・処刑直後評価",
            draft=UIDraftState(
                seer_claims=[DraftSeerClaim(0, 2, Color.WHITE)],
                medium_cos=[1],
                days=[
                    DraftDayEvent(
                        day=2,
                        bodyguard_cos=[3, 4, 5],
                        executed_player=6,
                        night_mode="unstarted",
                    )
                ],
                perspective=PerspectiveType.GOD,
            ),
            expected_formation=Formation.F1_1,
            expected_perspective=PerspectiveType.GOD,
            game_continuing=True,
            expect_undetermined_2w=False,  # 3狩CO内に少なくとも1狼、P6非狩人 -> ただしP6が狼の場合1LWもあり得る!
        )
    )
    # 修正確認: g01ではP6が狼なら1LW、非狼なら2LWになり得るため未確定(True)
    scenarios[-1] = RealGameScenario(
        scenario_id=scenarios[-1].scenario_id,
        description=scenarios[-1].description,
        draft=scenarios[-1].draft,
        expected_formation=Formation.F1_1,
        expected_perspective=PerspectiveType.GOD,
        game_continuing=True,
        expect_undetermined_2w=True,
    )

    # 2. [1-1 / VILLAGER] 夜2真狩人襲撃死後、3日目昼に確定狼1名のみの全偽狩CO（処刑前評価）
    scenarios.append(
        RealGameScenario(
            scenario_id="g02_1_1_true_bg_dead_all_fake_bg_co_villager",
            description="1-1陣形・真狩人襲撃死後の全偽狩人CO・市民視点",
            draft=UIDraftState(
                seer_claims=[DraftSeerClaim(0, 2, Color.WHITE)],
                medium_cos=[1],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=3,
                        night_mode="attacked",
                        attacked_player=4,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[DraftSeerReport(0, 5, Color.BLACK)],
                        morning_medium_reports=[DraftMediumReport(1, 3, Color.WHITE)],
                        bodyguard_cos=[5],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.VILLAGER,
                self_player=2,
            ),
            expected_formation=Formation.F1_1,
            expected_perspective=PerspectiveType.VILLAGER,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 3. [1-1 / GOD] 感想戦：3日目処刑で全2狼吊り切り（市民勝利 W=0、継続フラグOFF）
    scenarios.append(
        RealGameScenario(
            scenario_id="g03_1_1_terminal_village_win_continue_off_god",
            description="1-1陣形・感想戦決着ターン（W=0市民勝利・処刑後継続フラグOFF）",
            draft=UIDraftState(
                seer_claims=[DraftSeerClaim(0, 2, Color.WHITE)],
                medium_cos=[1],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=3,
                        night_mode="attacked",
                        attacked_player=4,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[DraftSeerReport(0, 5, Color.BLACK)],
                        morning_medium_reports=[DraftMediumReport(1, 3, Color.BLACK)],
                        executed_player=5,
                        check_continue_after_execution=False,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.GOD,
            ),
            expected_formation=Formation.F1_1,
            expected_perspective=PerspectiveType.GOD,
            game_continuing=False,
            expect_undetermined_2w=False,
        )
    )

    # 4. [2-1 / GOD] 2日目280秒直後評価（days=[]、両者グレー白）
    scenarios.append(
        RealGameScenario(
            scenario_id="g04_2_1_day2_280s_both_gray_white_god",
            description="2-1陣形・2日目280秒直後評価（両占いグレー白・神視点）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 3, Color.WHITE),
                    DraftSeerClaim(1, 4, Color.WHITE),
                ],
                medium_cos=[2],
                days=[],
                perspective=PerspectiveType.GOD,
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.GOD,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 5. [2-1 / GOD] 霊能襲撃死後の未確定盤面（3日目朝報告直後、2層2w非None）
    scenarios.append(
        RealGameScenario(
            scenario_id="g05_2_1_medium_attacked_undetermined_god",
            description="2-1陣形・霊能襲撃死後の未確定盤面（2層2w出力・神視点）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 3, Color.WHITE),
                ],
                medium_cos=[2],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=4,
                        night_mode="attacked",
                        attacked_player=2,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 5, Color.BLACK),
                            DraftSeerReport(1, 5, Color.WHITE),
                        ],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.GOD,
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.GOD,
            game_continuing=True,
            expect_undetermined_2w=True,
        )
    )

    # 6. [2-1 / VILLAGER] 市民視点での誤爆黒出し（2系統分離検証・未確定盤面）
    scenarios.append(
        RealGameScenario(
            scenario_id="g06_2_1_misfire_black_villager_p6",
            description="2-1陣形・市民P6誤爆黒出し（2系統分離・未確定盤面）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 3, Color.WHITE),
                ],
                medium_cos=[2],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=4,
                        night_mode="attacked",
                        attacked_player=2,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 5, Color.BLACK),
                            DraftSeerReport(1, 5, Color.WHITE),
                        ],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.VILLAGER,
                self_player=5,
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.VILLAGER,
            game_continuing=True,
            expect_undetermined_2w=True,
        )
    )

    # 7. [2-1 / BODYGUARD] 2日目夜GJ＋3日目夜に真狩人自身襲撃死（当夜護衛有効）→4日目朝評価
    scenarios.append(
        RealGameScenario(
            scenario_id="g07_2_1_gj_and_bodyguard_death_night",
            description="2-1陣形・狩人視点（夜2GJ＋夜3自身襲撃死当夜護衛有効・4日目朝）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 3, Color.WHITE),
                ],
                medium_cos=[2],
                days=[
                    DraftDayEvent(day=2, executed_player=4, night_mode="gj"),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 6, Color.BLACK),
                            DraftSeerReport(1, 6, Color.WHITE),
                        ],
                        morning_medium_reports=[DraftMediumReport(2, 4, Color.WHITE)],
                        executed_player=6,
                        night_mode="attacked",
                        attacked_player=5,
                    ),
                    DraftDayEvent(
                        day=4,
                        morning_seer_reports=[
                            DraftSeerReport(0, 7, Color.WHITE),
                            # 公開盤面上でP1真ルートは {P7, P8} が2w確定のため、自爆回避によりP7黒が唯一の有効色
                            DraftSeerReport(1, 7, Color.BLACK),
                        ],
                        morning_medium_reports=[DraftMediumReport(2, 6, Color.BLACK)],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.BODYGUARD,
                self_player=5,
                guard_targets={2: 2, 3: 2},
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.BODYGUARD,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 8. [2-1 / WEREWOLF] 人狼視点GJ（襲撃先必須・非狩人確定）
    scenarios.append(
        RealGameScenario(
            scenario_id="g08_2_1_gj_werewolf_perspective",
            description="2-1陣形・人狼視点（夜2GJ襲撃先P6指定→P6非狩人確定）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 3, Color.WHITE),
                ],
                medium_cos=[2],
                days=[
                    DraftDayEvent(day=2, executed_player=4, night_mode="gj"),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 7, Color.BLACK),
                            DraftSeerReport(1, 5, Color.WHITE),
                        ],
                        morning_medium_reports=[DraftMediumReport(2, 4, Color.WHITE)],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.WEREWOLF,
                self_player=7,
                partner_wolf=8,
                attack_targets={2: 5},
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.WEREWOLF,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 9. [2-1 / TRUE_SEER] 真占い師が夜2襲撃死した当夜の非公開占い結果
    scenarios.append(
        RealGameScenario(
            scenario_id="g09_2_1_true_seer_death_night_private_result",
            description="2-1陣形・真占い師視点（夜2襲撃死当夜の非公開黒出し）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 3, Color.WHITE),
                ],
                medium_cos=[2],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=4,
                        night_mode="attacked",
                        attacked_player=0,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[DraftSeerReport(1, 5, Color.WHITE)],
                        morning_medium_reports=[DraftMediumReport(2, 4, Color.WHITE)],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.TRUE_SEER,
                self_player=0,
                private_seer_results={2: (5, Color.BLACK)},
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.TRUE_SEER,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 10. [2-1 / TRUE_MEDIUM] 真霊能者が夜2襲撃死した当日の非公開霊能結果（黒吊り→1LW確定）
    scenarios.append(
        RealGameScenario(
            scenario_id="g10_2_1_true_medium_death_night_black_1lw",
            description="2-1陣形・真霊能者視点（夜2襲撃死当日の黒確認→1LW確定）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 3, Color.WHITE),
                ],
                medium_cos=[2],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=4,
                        night_mode="attacked",
                        attacked_player=2,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 5, Color.BLACK),
                            DraftSeerReport(1, 5, Color.WHITE),
                        ],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.TRUE_MEDIUM,
                self_player=2,
                private_medium_results={2: (4, Color.BLACK)},
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.TRUE_MEDIUM,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 11. [2-1 / MADMAN] 前夜襲撃死への占い＋他占い既占い先への重ね占い＋2-1人狼対抗狩人CO
    scenarios.append(
        RealGameScenario(
            scenario_id="g11_2_1_night_killed_divination_overlap_bg_counter_madman",
            description="2-1陣形・狂人視点（前夜襲撃死占い＋重ね占い＋人狼狩人対抗CO）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 3, Color.WHITE),
                    DraftSeerClaim(1, 4, Color.WHITE),
                ],
                medium_cos=[2],
                days=[
                    DraftDayEvent(
                        day=2,
                        bodyguard_cos=[5, 6],
                        executed_player=7,
                        night_mode="attacked",
                        attacked_player=8,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            # P0 は他占いP1の既占い先(P4)を重ね占い（黒出しでパンダ発生）
                            DraftSeerReport(0, 4, Color.BLACK),
                            # P1 は前夜襲撃死(P8)を占う
                            DraftSeerReport(1, 8, Color.WHITE),
                        ],
                        morning_medium_reports=[DraftMediumReport(2, 7, Color.WHITE)],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.MADMAN,
                self_player=1,
            ),
            expected_formation=Formation.F2_1,
            expected_perspective=PerspectiveType.MADMAN,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 12. [3-1 / GOD] 3-1白被り＋夜2GJ＋3日目3占い朝報告（2LW確定）
    scenarios.append(
        RealGameScenario(
            scenario_id="g12_3_1_white_overlap_gj_god",
            description="3-1陣形・白被り＋夜2GJ＋3日目3占い報告（2LW確定・神視点）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 3, Color.WHITE),
                    DraftSeerClaim(1, 4, Color.WHITE),
                    DraftSeerClaim(2, 4, Color.WHITE),
                ],
                medium_cos=[3],
                days=[
                    DraftDayEvent(day=2, executed_player=5, night_mode="gj"),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 6, Color.WHITE),
                            DraftSeerReport(1, 7, Color.BLACK),
                            DraftSeerReport(2, 8, Color.WHITE),
                        ],
                        morning_medium_reports=[DraftMediumReport(3, 5, Color.WHITE)],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.GOD,
            ),
            expected_formation=Formation.F3_1,
            expected_perspective=PerspectiveType.GOD,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 13. [3-1 / VILLAGER] 4日目処刑後残り4人生存（継続条件ONにより1LW確定へ圧縮、処刑直後評価）
    scenarios.append(
        RealGameScenario(
            scenario_id="g13_3_1_day4_4alive_compression_villager",
            description="3-1陣形・4日目処刑後残り4人（継続条件ONで1LW圧縮・市民視点）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 3, Color.WHITE),
                    DraftSeerClaim(1, 4, Color.WHITE),
                    DraftSeerClaim(2, 5, Color.WHITE),
                ],
                medium_cos=[3],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=6,
                        night_mode="attacked",
                        attacked_player=3,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 7, Color.WHITE),
                            DraftSeerReport(1, 7, Color.WHITE),
                            DraftSeerReport(2, 7, Color.WHITE),
                        ],
                        executed_player=0,
                        night_mode="attacked",
                        attacked_player=5,
                    ),
                    DraftDayEvent(
                        day=4,
                        morning_seer_reports=[
                            DraftSeerReport(1, 8, Color.WHITE),
                            DraftSeerReport(2, 8, Color.WHITE),
                        ],
                        executed_player=7,
                        check_continue_after_execution=True,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.VILLAGER,
                self_player=4,
            ),
            expected_formation=Formation.F3_1,
            expected_perspective=PerspectiveType.VILLAGER,
            game_continuing=True,
            expect_undetermined_2w=False,
        )
    )

    # 14. [2-2 / GOD] 2-2霊能結果割れによる未確定盤面（2層2w出力が非None）
    scenarios.append(
        RealGameScenario(
            scenario_id="g14_2_2_medium_split_undetermined_god",
            description="2-2陣形・3日目霊能結果割れ未確定盤面（2層2w出力・神視点）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 4, Color.WHITE),
                ],
                medium_cos=[2, 3],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=5,
                        night_mode="attacked",
                        attacked_player=6,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 7, Color.BLACK),
                            DraftSeerReport(1, 7, Color.WHITE),
                        ],
                        morning_medium_reports=[
                            DraftMediumReport(2, 5, Color.WHITE),
                            DraftMediumReport(3, 5, Color.BLACK),
                        ],
                        executed_player=None,
                        night_mode="unstarted",
                    ),
                ],
                perspective=PerspectiveType.GOD,
            ),
            expected_formation=Formation.F2_2,
            expected_perspective=PerspectiveType.GOD,
            game_continuing=True,
            expect_undetermined_2w=True,
        )
    )

    # 15. [2-2 / GOD] 感想戦：4日目夜明け残り4人で2LW生存（人狼勝利決着・夜後継続フラグOFF）
    scenarios.append(
        RealGameScenario(
            scenario_id="g15_2_2_terminal_wolf_win_4alive_2lw_god",
            description="2-2陣形・感想戦決着ターン（4人生存2LW人狼勝利・夜後継続フラグOFF）",
            draft=UIDraftState(
                seer_claims=[
                    DraftSeerClaim(0, 2, Color.WHITE),
                    DraftSeerClaim(1, 4, Color.WHITE),
                ],
                medium_cos=[2, 3],
                days=[
                    DraftDayEvent(
                        day=2,
                        executed_player=5,
                        night_mode="attacked",
                        attacked_player=6,
                    ),
                    DraftDayEvent(
                        day=3,
                        morning_seer_reports=[
                            DraftSeerReport(0, 7, Color.BLACK),
                            DraftSeerReport(1, 7, Color.WHITE),
                        ],
                        morning_medium_reports=[
                            DraftMediumReport(2, 5, Color.WHITE),
                            DraftMediumReport(3, 5, Color.WHITE),
                        ],
                        executed_player=0,
                        night_mode="gj",
                    ),
                    DraftDayEvent(
                        day=4,
                        morning_medium_reports=[
                            DraftMediumReport(2, 0, Color.WHITE),
                            DraftMediumReport(3, 0, Color.WHITE),
                        ],
                        executed_player=1,
                        night_mode="attacked",
                        attacked_player=4,
                        check_continue_after_night=False,
                    ),
                ],
                perspective=PerspectiveType.GOD,
            ),
            expected_formation=Formation.F2_2,
            expected_perspective=PerspectiveType.GOD,
            game_continuing=False,
            expect_undetermined_2w=False,
        )
    )

    return tuple(scenarios)


REAL_GAME_SCENARIOS = _build_15_real_game_scenarios()


def test_real_games_suite_covers_all_formations_and_perspectives() -> None:
    assert len(REAL_GAME_SCENARIOS) == 15

    formations_seen = {s.expected_formation for s in REAL_GAME_SCENARIOS}
    assert formations_seen == set(Formation)
    for f in Formation:
        assert sum(1 for s in REAL_GAME_SCENARIOS if s.expected_formation is f) >= 2

    perspectives_seen = {s.expected_perspective for s in REAL_GAME_SCENARIOS}
    assert perspectives_seen == set(PerspectiveType)


@pytest.mark.parametrize("scenario", REAL_GAME_SCENARIOS, ids=lambda s: s.scenario_id)
def test_real_game_end_to_end_pipeline(scenario: RealGameScenario) -> None:
    # 1. JSON 往復変換がエラーなく一致する
    raw_json = draft_to_json(scenario.draft)
    restored = draft_from_json(raw_json)
    assert restored == scenario.draft

    # 2. Adapter 変換 → 推論実行 → 7つの数学的保存則（abs=1e-9）
    game_orig = draft_to_game_state(scenario.draft)
    game_rest = draft_to_game_state(restored)
    res_orig = run_inference(game_orig)
    res_rest = run_inference(game_rest)

    assert res_orig.formation is scenario.expected_formation
    assert np.allclose(res_orig.belief_pub, res_rest.belief_pub, atol=1e-12, rtol=0.0)
    assert np.allclose(res_orig.belief_view, res_rest.belief_view, atol=1e-12, rtol=0.0)
    assert_mathematical_invariants(res_orig, game_continuing=scenario.game_continuing)

    # 3. 2層出力の確定/未確定期待値チェック
    if scenario.expect_undetermined_2w:
        assert res_orig.conditional_alive_2w_pair_probabilities is not None
        assert res_orig.conditional_1lw_probabilities is not None
    else:
        assert res_orig.conditional_alive_2w_pair_probabilities is None
        assert res_orig.conditional_1lw_probabilities is None

    # 4. formatting.py 全整形関数が例外なく正しい DataFrame を返す
    phase_lbl = format_phase_summary(restored)
    persp_lbl = format_perspective_summary(restored)
    assert phase_lbl
    assert persp_lbl

    role_df = build_role_probability_df(res_orig, restored)
    assert len(role_df) == PLAYER_COUNT
    role_col_names = [ROLE_LABELS[r] for r in ROLE_COLUMNS]
    for row_sum in role_df[role_col_names].sum(axis=1):
        assert float(row_sum) == pytest.approx(100.0, abs=1e-6)

    two_wolf = build_two_wolf_tables(res_orig)
    assert two_wolf.is_undetermined is scenario.expect_undetermined_2w
    assert two_wolf.all_pairs_df["確率 (%)"].sum() == pytest.approx(100.0, abs=1e-6)
    if scenario.expect_undetermined_2w:
        assert two_wolf.conditional_alive_pairs_df is not None
        assert two_wolf.conditional_1lw_df is not None
        assert two_wolf.conditional_alive_pairs_df["条件付き確率 (%)"].sum() == pytest.approx(
            100.0, abs=1e-6
        )
        assert two_wolf.conditional_1lw_df["条件付き1LW確率 (%)"].sum() == pytest.approx(
            100.0, abs=1e-6
        )

    co_df = build_co_assignment_df(res_orig)
    assert co_df["確率 (%)"].sum() == pytest.approx(100.0, abs=1e-6)


def test_real_games_key_domain_assertions() -> None:
    by_id = {s.scenario_id: s for s in REAL_GAME_SCENARIOS}

    # g01: 1-1の3狩COで狂人確率 > 0
    r01 = run_inference(draft_to_game_state(by_id["g01_1_1_bg_madman_co_post_exec_god"].draft))
    assert r01.role_probabilities[3][Role.MADMAN] > 0.0

    # g02: 1-1で真狩人襲撃死後の全偽狩人CO -> P4が真狩人確定・P5が人狼確定
    r02 = run_inference(
        draft_to_game_state(by_id["g02_1_1_true_bg_dead_all_fake_bg_co_villager"].draft)
    )
    assert r02.role_probabilities[4][Role.BODYGUARD] == pytest.approx(1.0, abs=1e-9)
    assert r02.role_probabilities[5][Role.WEREWOLF] == pytest.approx(1.0, abs=1e-9)

    # g08: 人狼視点GJで襲撃先P6(5)の狩人確率 = 0.0
    r08 = run_inference(draft_to_game_state(by_id["g08_2_1_gj_werewolf_perspective"].draft))
    assert r08.role_probabilities[5][Role.BODYGUARD] == pytest.approx(0.0, abs=1e-9)

    # g13: 3-1 残り4人生存で継続条件ON -> 1LW確定
    r13 = run_inference(
        draft_to_game_state(by_id["g13_3_1_day4_4alive_compression_villager"].draft)
    )
    assert len(r13.alive_players) == 4
    assert r13.prob_1lw == pytest.approx(1.0, abs=1e-9)
    assert r13.prob_2lw == pytest.approx(0.0, abs=1e-9)


def test_terminal_scenarios_fail_with_continue_flag_on_and_give_hint() -> None:
    by_id = {s.scenario_id: s for s in REAL_GAME_SCENARIOS}

    # g03: 市民勝利決着（check_continue_after_execution=True なら BoardContradictionError + ヒント）
    d3_on = draft_from_json(draft_to_json(by_id["g03_1_1_terminal_village_win_continue_off_god"].draft))
    d3_on.days[-1].check_continue_after_execution = True
    with pytest.raises(BoardContradictionError) as exc3:
        run_inference(draft_to_game_state(d3_on))
    fmt3 = format_engine_error(exc3.value)
    assert fmt3.category == "board_contradiction"
    assert any("ゲーム継続中フラグ" in h for h in fmt3.hints)

    # g15: 人狼勝利決着（check_continue_after_night=True なら BoardContradictionError + ヒント）
    d15_on = draft_from_json(draft_to_json(by_id["g15_2_2_terminal_wolf_win_4alive_2lw_god"].draft))
    d15_on.days[-1].check_continue_after_night = True
    with pytest.raises(BoardContradictionError) as exc15:
        run_inference(draft_to_game_state(d15_on))
    fmt15 = format_engine_error(exc15.value)
    assert fmt15.category == "board_contradiction"
    assert any("ゲーム継続中フラグ" in h for h in fmt15.hints)
