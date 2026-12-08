from __future__ import annotations

from typing import cast

import streamlit as st

from werewolf_9sta import (
    PLAYER_COUNT,
    Color,
    Formation,
    player_label,
)
from werewolf_9sta_ui import (
    DraftDayEvent,
    DraftMediumReport,
    DraftSeerClaim,
    DraftSeerReport,
    NightMode,
    UIDraftState,
    available_bg_co_candidates,
    available_execution_targets,
    available_initial_medium_actors,
    available_initial_seer_actors,
    available_initial_seer_targets,
    available_medium_report_targets,
    available_seer_report_targets,
    compute_draft_timeline,
)

_FORMATION_COUNTS: dict[Formation, tuple[int, int]] = {
    Formation.F1_1: (1, 1),
    Formation.F2_1: (2, 1),
    Formation.F3_1: (3, 1),
    Formation.F2_2: (2, 2),
}

_COUNTS_TO_FORMATION: dict[tuple[int, int], Formation] = {
    v: k for k, v in _FORMATION_COUNTS.items()
}

_NIGHT_MODE_LABELS: dict[NightMode, str] = {
    "unstarted": "未進行（処刑直後で評価）",
    "attacked": "襲撃死",
    "gj": "GJ（護衛成功）",
}

_COLOR_LABELS: dict[Color, str] = {
    Color.WHITE: "白",
    Color.BLACK: "黒",
}


def _fmt_player(pid: int | None, *, none_label: str = "未選択") -> str:
    return none_label if pid is None else player_label(pid)


def _bump_version_and_rerun() -> None:
    st.session_state["ui_state_version"] = int(st.session_state.get("ui_state_version", 0)) + 1
    st.rerun()


def _resize_initial_co_for_formation(draft: UIDraftState, target_formation: Formation) -> None:
    """選択陣形に合わせて占いCO枠・霊能CO枠の数を安全に調整する。"""
    seer_count, medium_count = _FORMATION_COUNTS[target_formation]

    # 縮小
    draft.seer_claims = draft.seer_claims[:seer_count]
    draft.medium_cos = draft.medium_cos[:medium_count]

    used: set[int] = {c.actor for c in draft.seer_claims if c.actor is not None} | {
        m for m in draft.medium_cos if m is not None
    }

    # 占いCO枠の拡張（重複しない未使用プレイヤーを自動補完）
    while len(draft.seer_claims) < seer_count:
        next_actor = next((p for p in range(PLAYER_COUNT) if p not in used), None)
        if next_actor is not None:
            used.add(next_actor)
        default_target = next((p for p in range(PLAYER_COUNT) if p != next_actor), None)
        draft.seer_claims.append(
            DraftSeerClaim(actor=next_actor, target=default_target, color=Color.WHITE)
        )

    # 霊能CO枠の拡張
    while len(draft.medium_cos) < medium_count:
        next_medium = next((p for p in range(PLAYER_COUNT) if p not in used), None)
        if next_medium is not None:
            used.add(next_medium)
        draft.medium_cos.append(next_medium)


def _render_initial_co_section(draft: UIDraftState, ver: int) -> None:
    st.subheader("2日目 280秒 一斉CO")

    current_formation = _COUNTS_TO_FORMATION.get(
        (len(draft.seer_claims), len(draft.medium_cos)),
        Formation.F2_1,
    )
    formations = list(Formation)
    selected_formation = cast(
        Formation,
        st.radio(
            "陣形（占いCO-霊能CO）",
            options=formations,
            index=formations.index(current_formation),
            format_func=lambda f: f.value,
            horizontal=True,
            key=f"v{ver}_formation_radio",
        ),
    )
    if selected_formation != current_formation:
        _resize_initial_co_for_formation(draft, selected_formation)
        _bump_version_and_rerun()

    st.markdown("**占いCO（初日白固定）**")
    for idx, claim in enumerate(draft.seer_claims):
        col_a, col_t, col_c = st.columns([0.4, 0.4, 0.2])
        actor_options: list[int | None] = [
            None,
            *available_initial_seer_actors(draft, include_current=claim.actor),
        ]
        curr_actor = claim.actor if claim.actor in actor_options else None
        with col_a:
            new_actor = st.selectbox(
                f"占いCO #{idx + 1}",
                options=actor_options,
                index=actor_options.index(curr_actor),
                format_func=_fmt_player,
                key=f"v{ver}_init_seer_actor_{idx}",
            )
        claim.actor = new_actor

        target_options: list[int | None] = [None, *available_initial_seer_targets(claim.actor)]
        curr_target = claim.target if claim.target in target_options else None
        with col_t:
            new_target = st.selectbox(
                f"初日白先 #{idx + 1}",
                options=target_options,
                index=target_options.index(curr_target),
                format_func=_fmt_player,
                key=f"v{ver}_init_seer_target_{idx}",
            )
        claim.target = new_target
        claim.color = Color.WHITE

        with col_c:
            st.markdown("<div style='padding-top: 2rem;'>白（固定）</div>", unsafe_allow_html=True)

    st.markdown("**霊能CO**")
    med_cols = st.columns(max(len(draft.medium_cos), 1))
    for idx, medium in enumerate(draft.medium_cos):
        med_options: list[int | None] = [
            None,
            *available_initial_medium_actors(draft, include_current=medium),
        ]
        curr_med = medium if medium in med_options else None
        with med_cols[idx]:
            new_med = st.selectbox(
                f"霊能CO #{idx + 1}",
                options=med_options,
                index=med_options.index(curr_med),
                format_func=_fmt_player,
                key=f"v{ver}_init_medium_actor_{idx}",
            )
        draft.medium_cos[idx] = new_med


def _render_day_card(
    draft: UIDraftState,
    day_event: DraftDayEvent,
    *,
    is_final: bool,
    ver: int,
) -> None:
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(day_event.day)
    alive_start = snap.alive_start if snap is not None else frozenset(range(PLAYER_COUNT))

    with st.expander(f"Day {day_event.day}（{day_event.day}日目）", expanded=is_final):
        # Day 3 以降の朝報告
        if day_event.day >= 3:
            st.markdown("**朝報告**")

            alive_seers = sorted(p for p in timeline.seer_cos if p in alive_start)
            existing_seer_map = {
                r.actor: r for r in day_event.morning_seer_reports if r.actor is not None
            }
            updated_seer_reports: list[DraftSeerReport] = []

            if alive_seers:
                for actor in alive_seers:
                    existing = existing_seer_map.get(actor)
                    eligible_targets = available_seer_report_targets(draft, day_event.day, actor)
                    target_options: list[int | None] = [None, *eligible_targets]
                    curr_target = (
                        existing.target
                        if existing is not None and existing.target in target_options
                        else None
                    )
                    col_t, col_c = st.columns([0.55, 0.45])
                    with col_t:
                        chosen_target = st.selectbox(
                            f"占い {player_label(actor)} の対象",
                            options=target_options,
                            index=target_options.index(curr_target),
                            format_func=lambda p: _fmt_player(p, none_label="未報告"),
                            key=f"v{ver}_d{day_event.day}_seer_target_{actor}",
                        )
                    curr_color = existing.color if existing is not None else Color.WHITE
                    with col_c:
                        chosen_color = cast(
                            Color,
                            st.radio(
                                f"占い {player_label(actor)} の色",
                                options=[Color.WHITE, Color.BLACK],
                                index=0 if curr_color is Color.WHITE else 1,
                                format_func=lambda c: _COLOR_LABELS[c],
                                horizontal=True,
                                disabled=chosen_target is None,
                                key=f"v{ver}_d{day_event.day}_seer_color_{actor}",
                            ),
                        )
                    if chosen_target is not None:
                        updated_seer_reports.append(
                            DraftSeerReport(
                                actor=actor,
                                target=chosen_target,
                                color=chosen_color,
                            )
                        )
            else:
                st.caption("生存している占いCO者はいません。")
            day_event.morning_seer_reports = updated_seer_reports

            alive_mediums = sorted(p for p in timeline.medium_cos if p in alive_start)
            prev_exec_list = available_medium_report_targets(draft, day_event.day)
            existing_med_map = {
                r.actor: r for r in day_event.morning_medium_reports if r.actor is not None
            }
            updated_med_reports: list[DraftMediumReport] = []

            if alive_mediums and prev_exec_list:
                prev_exec = prev_exec_list[0]
                med_choices: list[Color | None] = [None, Color.WHITE, Color.BLACK]
                for actor in alive_mediums:
                    existing_m = existing_med_map.get(actor)
                    curr_choice = existing_m.color if existing_m is not None else None
                    chosen_choice = cast(
                        Color | None,
                        st.radio(
                            f"霊能 {player_label(actor)} → 前日処刑 {player_label(prev_exec)}",
                            options=med_choices,
                            index=med_choices.index(curr_choice),
                            format_func=lambda c: "未報告" if c is None else _COLOR_LABELS[c],
                            horizontal=True,
                            key=f"v{ver}_d{day_event.day}_med_color_{actor}",
                        ),
                    )
                    if chosen_choice is not None:
                        updated_med_reports.append(
                            DraftMediumReport(
                                actor=actor,
                                target=prev_exec,
                                color=chosen_choice,
                            )
                        )
            elif not alive_mediums:
                st.caption("生存している霊能CO者はいません。")
            day_event.morning_medium_reports = updated_med_reports

            st.divider()

        # 昼フェーズ
        st.markdown("**昼フェーズ**")
        bg_candidates = available_bg_co_candidates(draft, day_event.day)
        curr_bgs = [b for b in day_event.bodyguard_cos if b in bg_candidates]
        selected_bgs = st.multiselect(
            "追加の狩人CO",
            options=bg_candidates,
            default=curr_bgs,
            format_func=player_label,
            key=f"v{ver}_d{day_event.day}_bg_cos",
        )
        day_event.bodyguard_cos = list(selected_bgs)

        exec_candidates = available_execution_targets(draft, day_event.day)
        exec_options: list[int | None] = [None, *exec_candidates]
        curr_exec = day_event.executed_player if day_event.executed_player in exec_options else None
        none_exec_label = (
            "未処刑（朝報告直後で評価）" if is_final else "未選択（途中日は処刑必須）"
        )
        chosen_exec = st.selectbox(
            "処刑先",
            options=exec_options,
            index=exec_options.index(curr_exec),
            format_func=lambda p: _fmt_player(p, none_label=none_exec_label),
            key=f"v{ver}_d{day_event.day}_executed",
        )
        day_event.executed_player = chosen_exec

        day_event.check_continue_after_execution = st.checkbox(
            "処刑後：ゲーム継続中（1 <= W < N/2）",
            value=day_event.check_continue_after_execution,
            key=f"v{ver}_d{day_event.day}_cont_exec",
        )

        # 夜フェーズ（処刑先が選択されている場合のみ表示）
        if day_event.executed_player is not None:
            st.divider()
            st.markdown("**夜フェーズ**")
            night_modes: list[NightMode] = ["unstarted", "attacked", "gj"]
            curr_mode = day_event.night_mode if day_event.night_mode in night_modes else "unstarted"
            chosen_mode = cast(
                NightMode,
                st.radio(
                    "夜結果",
                    options=night_modes,
                    index=night_modes.index(curr_mode),
                    format_func=lambda m: _NIGHT_MODE_LABELS[m],
                    horizontal=True,
                    key=f"v{ver}_d{day_event.day}_night_mode",
                ),
            )
            day_event.night_mode = chosen_mode

            if chosen_mode == "attacked":
                alive_exec = sorted(p for p in alive_start if p != day_event.executed_player)
                attack_options: list[int | None] = [None, *alive_exec]
                curr_atk = (
                    day_event.attacked_player
                    if day_event.attacked_player in attack_options
                    else None
                )
                chosen_atk = st.selectbox(
                    "襲撃犠牲者",
                    options=attack_options,
                    index=attack_options.index(curr_atk),
                    format_func=_fmt_player,
                    key=f"v{ver}_d{day_event.day}_attacked",
                )
                day_event.attacked_player = chosen_atk
            else:
                day_event.attacked_player = None

            day_event.check_continue_after_night = st.checkbox(
                "夜後：ゲーム継続中（1 <= W < N/2）",
                value=day_event.check_continue_after_night,
                key=f"v{ver}_d{day_event.day}_cont_night",
            )
        else:
            day_event.night_mode = "unstarted"
            day_event.attacked_player = None


def _can_add_next_day(draft: UIDraftState) -> bool:
    if not draft.days:
        return True
    last = draft.days[-1]
    if last.executed_player is None:
        return False
    if last.night_mode == "gj":
        return True
    if last.night_mode == "attacked" and last.attacked_player is not None:
        return True
    return False


def render_board_input(draft: UIDraftState, ver: int) -> None:
    """メイン左ペインの盤面入力フォーム（2日目280秒CO + 日次進行）を描画する。"""
    _render_initial_co_section(draft, ver)
    st.divider()

    st.subheader("日次進行")
    if not draft.days:
        st.info("現在は 2日目280秒（一斉CO直後）を評価中です。「＋ 次の日を追加」で 2日目昼以降を入力できます。")
    else:
        total_days = len(draft.days)
        for idx, day_event in enumerate(draft.days):
            _render_day_card(
                draft,
                day_event,
                is_final=(idx == total_days - 1),
                ver=ver,
            )

    can_add = _can_add_next_day(draft)
    col_add, col_del = st.columns(2)
    with col_add:
        if st.button(
            "＋ 次の日を追加",
            disabled=not can_add,
            key=f"v{ver}_add_day_btn",
            width="stretch",
        ):
            next_day = 2 if not draft.days else draft.days[-1].day + 1
            draft.days.append(DraftDayEvent(day=next_day))
            _bump_version_and_rerun()

    with col_del:
        if st.button(
            "最終日を削除",
            disabled=len(draft.days) == 0,
            key=f"v{ver}_delete_day_btn",
            width="stretch",
        ):
            if draft.days:
                draft.days.pop()
                _bump_version_and_rerun()

    if draft.days and not can_add:
        st.caption("※ 最終日の処刑先と夜結果（襲撃死またはGJ）を入力すると次の日を追加できます。")
