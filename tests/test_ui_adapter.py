from __future__ import annotations

import pytest
from test_invariants import assert_mathematical_invariants

from werewolf_9sta import (
    BoardContradictionError,
    Color,
    InvalidInputError,
    NightOutcome,
    PerspectiveType,
    run_inference,
)
from werewolf_9sta_ui import (
    DraftDayEvent,
    DraftMediumReport,
    DraftSeerClaim,
    DraftSeerReport,
    UIDraftState,
    available_attack_targets,
    available_bg_co_candidates,
    available_execution_targets,
    available_guard_targets,
    available_initial_medium_actors,
    available_initial_seer_actors,
    available_medium_report_targets,
    available_morning_medium_actors,
    available_morning_seer_actors,
    available_private_medium_targets,
    available_private_seer_targets,
    available_seer_report_targets,
    available_wolf_attack_targets,
    create_default_draft_state,
    draft_to_game_state,
    eligible_guard_nights,
    eligible_private_medium_days,
    eligible_private_seer_nights,
    eligible_wolf_nights,
    format_engine_error,
)


def _dirty_base_draft(*, gj_night2: bool = False) -> UIDraftState:
    """他視点の非公開データをすべて同時保持した状態の UIDraftState を生成する。"""
    return UIDraftState(
        seer_claims=[
            DraftSeerClaim(actor=0, target=2, color=Color.WHITE),
            DraftSeerClaim(actor=1, target=3, color=Color.WHITE),
        ],
        medium_cos=[2],
        days=[
            DraftDayEvent(
                day=2,
                executed_player=4,
                night_mode="gj" if gj_night2 else "attacked",
                attacked_player=None if gj_night2 else 6,
            ),
            DraftDayEvent(
                day=3,
                morning_seer_reports=[
                    DraftSeerReport(actor=0, target=5, color=Color.BLACK),
                    DraftSeerReport(actor=1, target=5, color=Color.WHITE),
                ],
                morning_medium_reports=[
                    DraftMediumReport(actor=2, target=4, color=Color.WHITE),
                ],
                executed_player=None,
                night_mode="unstarted",
            ),
        ],
        # 全視点の非公開フィールドを意図的に混在させておく
        perspective=PerspectiveType.GOD,
        self_player=3,
        partner_wolf=8,
        private_seer_results={1: (2, Color.WHITE), 2: (5, Color.BLACK)},
        private_medium_results={2: (4, Color.WHITE)},
        guard_targets={2: 2},
        attack_targets={2: 2},
    )


def test_all_seven_perspectives_cleanse_irrelevant_fields_and_infer() -> None:
    # 1. GOD: 全非公開フィールドがクレンジングされる
    d_god = _dirty_base_draft()
    d_god.perspective = PerspectiveType.GOD
    g_god = draft_to_game_state(d_god)
    assert g_god.perspective.self_player is None
    assert g_god.perspective.partner_wolf is None
    assert g_god.perspective.private_seer_results == {}
    assert g_god.perspective.private_medium_results == {}
    assert g_god.perspective.guard_targets == {}
    assert g_god.perspective.attack_targets == {}
    assert_mathematical_invariants(run_inference(g_god))

    # 2. VILLAGER: self_player のみ残る
    d_vil = _dirty_base_draft()
    d_vil.perspective = PerspectiveType.VILLAGER
    d_vil.self_player = 3
    g_vil = draft_to_game_state(d_vil)
    assert g_vil.perspective.self_player == 3
    assert g_vil.perspective.partner_wolf is None
    assert g_vil.perspective.guard_targets == {}
    assert g_vil.perspective.attack_targets == {}
    assert g_vil.perspective.private_seer_results == {}
    assert g_vil.perspective.private_medium_results == {}
    assert_mathematical_invariants(run_inference(g_vil))

    # 3. MADMAN: self_player のみ残る
    d_mad = _dirty_base_draft()
    d_mad.perspective = PerspectiveType.MADMAN
    d_mad.self_player = 1
    g_mad = draft_to_game_state(d_mad)
    assert g_mad.perspective.self_player == 1
    assert g_mad.perspective.partner_wolf is None
    assert g_mad.perspective.guard_targets == {}
    assert_mathematical_invariants(run_inference(g_mad))

    # 4. BODYGUARD: self_player と guard_targets のみ残る
    d_bg = _dirty_base_draft()
    d_bg.perspective = PerspectiveType.BODYGUARD
    d_bg.self_player = 7
    g_bg = draft_to_game_state(d_bg)
    assert g_bg.perspective.self_player == 7
    assert g_bg.perspective.guard_targets == {2: 2}
    assert g_bg.perspective.partner_wolf is None
    assert g_bg.perspective.attack_targets == {}
    assert g_bg.perspective.private_seer_results == {}
    assert g_bg.perspective.private_medium_results == {}
    assert_mathematical_invariants(run_inference(g_bg))

    # 5. TRUE_SEER: self_player と private_seer_results のみ残る
    d_seer = _dirty_base_draft()
    d_seer.perspective = PerspectiveType.TRUE_SEER
    d_seer.self_player = 0
    g_seer = draft_to_game_state(d_seer)
    assert g_seer.perspective.self_player == 0
    assert g_seer.perspective.private_seer_results == {1: (2, Color.WHITE), 2: (5, Color.BLACK)}
    assert g_seer.perspective.guard_targets == {}
    assert g_seer.perspective.attack_targets == {}
    assert g_seer.perspective.private_medium_results == {}
    assert_mathematical_invariants(run_inference(g_seer))

    # 6. TRUE_MEDIUM: self_player と private_medium_results のみ残る
    d_med = _dirty_base_draft()
    d_med.perspective = PerspectiveType.TRUE_MEDIUM
    d_med.self_player = 2
    g_med = draft_to_game_state(d_med)
    assert g_med.perspective.self_player == 2
    assert g_med.perspective.private_medium_results == {2: (4, Color.WHITE)}
    assert g_med.perspective.guard_targets == {}
    assert g_med.perspective.attack_targets == {}
    assert g_med.perspective.private_seer_results == {}
    assert_mathematical_invariants(run_inference(g_med))

    # 7. WEREWOLF（GJ夜含む）: self_player, partner_wolf, attack_targets のみ残る
    d_wolf = _dirty_base_draft(gj_night2=True)
    d_wolf.perspective = PerspectiveType.WEREWOLF
    d_wolf.self_player = 5
    d_wolf.partner_wolf = 8
    g_wolf = draft_to_game_state(d_wolf)
    assert g_wolf.perspective.self_player == 5
    assert g_wolf.perspective.partner_wolf == 8
    assert g_wolf.perspective.attack_targets == {2: 2}
    assert g_wolf.perspective.guard_targets == {}
    assert g_wolf.perspective.private_seer_results == {}
    assert g_wolf.perspective.private_medium_results == {}
    assert_mathematical_invariants(run_inference(g_wolf))


def test_intermediate_phases_and_continue_flags_conversion() -> None:
    # 1. 280秒直後（days 空）
    d_default = create_default_draft_state()
    g_default = draft_to_game_state(d_default)
    assert g_default.days == ()
    assert_mathematical_invariants(run_inference(g_default))

    # 2. 処刑直後（夜進行前: night_mode == "unstarted"）
    d_exec = create_default_draft_state()
    d_exec.days = [
        DraftDayEvent(
            day=2,
            executed_player=4,
            check_continue_after_execution=False,
            night_mode="unstarted",
            attacked_player=6,  # unstarted のため無視される
            check_continue_after_night=False,
        )
    ]
    g_exec = draft_to_game_state(d_exec)
    assert len(g_exec.days) == 1
    assert g_exec.days[0].executed_player == 4
    assert g_exec.days[0].night_outcome is None
    assert g_exec.days[0].check_continue_after_execution is False
    assert g_exec.days[0].check_continue_after_night is False
    assert_mathematical_invariants(run_inference(g_exec), game_continuing=False)

    # 3. 朝報告直後（最終日の executed_player=None -> night_outcome も None に強制）
    d_morning = _dirty_base_draft(gj_night2=True)
    d_morning.days[-1].night_mode = "gj"  # 最終日処刑前なので無視される
    g_morning = draft_to_game_state(d_morning)
    assert g_morning.days[0].night_outcome == NightOutcome(attacked_player=None)
    assert g_morning.days[1].executed_player is None
    assert g_morning.days[1].night_outcome is None
    assert_mathematical_invariants(run_inference(g_morning))

    # 4. 未選択（None）の必須枠は InvalidInputError
    d_missing = create_default_draft_state()
    d_missing.seer_claims[0].target = None
    with pytest.raises(InvalidInputError):
        draft_to_game_state(d_missing)

    d_missing_attack = create_default_draft_state()
    d_missing_attack.days = [
        DraftDayEvent(day=2, executed_player=4, night_mode="attacked", attacked_player=None)
    ]
    with pytest.raises(InvalidInputError):
        draft_to_game_state(d_missing_attack)


def test_candidates_filtering_and_perspective_eligible_nights() -> None:
    draft = UIDraftState(
        seer_claims=[
            DraftSeerClaim(actor=0, target=2, color=Color.WHITE),
            DraftSeerClaim(actor=1, target=3, color=Color.WHITE),
        ],
        medium_cos=[2],
        days=[
            DraftDayEvent(
                day=2,
                bodyguard_cos=[4],
                executed_player=5,
                night_mode="attacked",
                attacked_player=6,
            ),
            DraftDayEvent(
                day=3,
                morning_seer_reports=[
                    DraftSeerReport(actor=0, target=6, color=Color.WHITE),
                ],
                executed_player=7,
                night_mode="attacked",
                attacked_player=8,
            ),
            DraftDayEvent(day=4),
        ],
    )

    # 重複CO除外
    assert available_initial_seer_actors(draft) == [3, 4, 5, 6, 7, 8]
    assert available_initial_seer_actors(draft, include_current=0) == [0, 3, 4, 5, 6, 7, 8]
    assert available_initial_medium_actors(draft, include_current=2) == [2, 3, 4, 5, 6, 7, 8]

    # 3日目昼の狩人CO候補: 生存 {0,1,2,3,4,7,8} から 占/霊CO {0,1,2} と過去狩CO {4} を除外 -> [3, 7, 8]
    assert available_bg_co_candidates(draft, day=3) == [3, 7, 8]

    # 3日目朝の占い報告対象（actor=0）:
    # A_2^{exec} = {0,1,2,3,4,6,7,8}（前夜襲撃死6を含む・前日処刑5を除外）
    # 自身0および初日白先2を除外 -> [1, 3, 4, 6, 7, 8]（他占いP1の初日白先3は重ね占い可）
    assert available_seer_report_targets(draft, day=3, actor=0) == [1, 3, 4, 6, 7, 8]
    # 3日目朝の生存占いCO者（0は既に報告済みなので残りは1のみ、include_current=0 で0も戻る）
    assert available_morning_seer_actors(draft, day=3) == [1]
    assert available_morning_seer_actors(draft, day=3, include_current=0) == [0, 1]

    # 4日目朝の占い報告対象（actor=0）:
    # A_3^{exec} = {0,1,2,3,4,8}（前夜襲撃死8を含む・前日処刑7と前々夜襲撃死6を除外）
    # 自身0・過去占い{2, 6}除外 -> [1, 3, 4, 8]
    assert available_seer_report_targets(draft, day=4, actor=0) == [1, 3, 4, 8]

    # 霊能報告候補
    assert available_morning_medium_actors(draft, day=3) == [2]
    assert available_medium_report_targets(draft, day=3) == [5]
    assert available_medium_report_targets(draft, day=4) == [7]

    # 処刑・襲撃候補
    assert available_execution_targets(draft, day=3) == [0, 1, 2, 3, 4, 7, 8]
    assert available_attack_targets(draft, day=3) == [0, 1, 2, 3, 4, 8]

    # 狩人視点: P6(6) は夜2に襲撃死 -> 夜2のみ有効（襲撃死当夜含む）、夜3は無効、自己護衛除外
    draft.perspective = PerspectiveType.BODYGUARD
    draft.self_player = 6
    assert eligible_guard_nights(draft) == [2]
    assert 6 not in available_guard_targets(draft, night_day=2)
    assert available_guard_targets(draft, night_day=2) == [0, 1, 2, 3, 4, 7, 8]
    assert available_guard_targets(draft, night_day=3) == []

    # 人狼視点: self=7, partner=8 -> 仲間噛み除外（夜2の A_2^{exec} から 7, 8 を除外）
    draft.perspective = PerspectiveType.WEREWOLF
    draft.self_player = 7
    draft.partner_wolf = 8
    assert eligible_wolf_nights(draft) == [2, 3]
    assert available_wolf_attack_targets(draft, night_day=2) == [0, 1, 2, 3, 4, 6]

    # 真占い師視点: self=0 -> 夜1, 2, 3 すべて有効、夜3では夜1(2)と夜2(6)を除外
    draft.perspective = PerspectiveType.TRUE_SEER
    draft.self_player = 0
    assert eligible_private_seer_nights(draft) == [1, 2, 3]
    assert available_private_seer_targets(draft, night_day=3) == [1, 3, 4, 8]

    # 真霊能者視点: self=6(夜2襲撃死) -> 2日目処刑(P5)は有効（襲撃死当日含む）、3日目処刑は無効
    draft.perspective = PerspectiveType.TRUE_MEDIUM
    draft.self_player = 6
    assert eligible_private_medium_days(draft) == [2]
    assert available_private_medium_targets(draft, executed_day=2) == [5]
    assert available_private_medium_targets(draft, executed_day=3) == []


def test_format_engine_error_distinguishes_invalid_and_contradiction() -> None:
    # 1. InvalidInputError（対象外陣形 1-2）
    bad_draft = UIDraftState(
        seer_claims=[DraftSeerClaim(actor=0, target=3)],
        medium_cos=[1, 2],
    )
    with pytest.raises(InvalidInputError) as exc_invalid:
        run_inference(draft_to_game_state(bad_draft))
    fmt_invalid = format_engine_error(exc_invalid.value)
    assert fmt_invalid.category == "invalid_input"
    assert fmt_invalid.title
    assert fmt_invalid.message
    assert any("1-1" in h and "2-2" in h for h in fmt_invalid.hints)

    # 2. BoardContradictionError（視点矛盾: 市民P0視点だが1-1でP0が真占いCO）
    contra_draft = UIDraftState(
        seer_claims=[DraftSeerClaim(actor=0, target=2)],
        medium_cos=[1],
        perspective=PerspectiveType.VILLAGER,
        self_player=0,
    )
    with pytest.raises(BoardContradictionError) as exc_contra:
        run_inference(draft_to_game_state(contra_draft))
    fmt_contra = format_engine_error(exc_contra.value)
    assert fmt_contra.category == "board_contradiction"
    assert "観測者視点" in fmt_contra.message
    assert any("ゲーム継続中フラグ" in h for h in fmt_contra.hints)
    assert any("非公開手札" in h for h in fmt_contra.hints)

    # 3. 予期しない例外
    fmt_unexpected = format_engine_error(RuntimeError("boom"))
    assert fmt_unexpected.category == "unexpected"
    assert "boom" in fmt_unexpected.message
