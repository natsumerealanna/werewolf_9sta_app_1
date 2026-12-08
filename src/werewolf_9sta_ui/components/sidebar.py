from __future__ import annotations

from typing import cast

import streamlit as st

from werewolf_9sta import (
    PLAYER_COUNT,
    Color,
    InvalidInputError,
    PerspectiveType,
    player_label,
)
from werewolf_9sta_ui import (
    UIDraftState,
    available_guard_targets,
    available_private_medium_targets,
    available_private_seer_targets,
    available_wolf_attack_targets,
    compute_draft_timeline,
    create_default_draft_state,
    draft_from_json,
    draft_to_json,
    eligible_guard_nights,
    eligible_private_medium_days,
    eligible_private_seer_nights,
    eligible_wolf_nights,
    format_engine_error,
    get_preset,
    list_presets,
)

PERSPECTIVE_LABELS: dict[PerspectiveType, str] = {
    PerspectiveType.GOD: "神（公開情報のみ）",
    PerspectiveType.VILLAGER: "市民",
    PerspectiveType.BODYGUARD: "狩人",
    PerspectiveType.TRUE_SEER: "真占い",
    PerspectiveType.TRUE_MEDIUM: "真霊能",
    PerspectiveType.MADMAN: "狂人",
    PerspectiveType.WEREWOLF: "人狼",
}

_COLOR_LABELS: dict[Color, str] = {
    Color.WHITE: "白",
    Color.BLACK: "黒",
}

_ALL_PLAYER_OPTIONS: list[int | None] = [None, *range(PLAYER_COUNT)]


def _fmt_player(pid: int | None, *, none_label: str = "未選択") -> str:
    return none_label if pid is None else player_label(pid)


def _bump_version_and_rerun() -> None:
    st.session_state["ui_state_version"] = int(st.session_state.get("ui_state_version", 0)) + 1
    st.rerun()


def _replace_draft_and_rerun(new_draft: UIDraftState) -> None:
    st.session_state["draft_state"] = new_draft
    st.session_state.pop("sidebar_json_error", None)
    _bump_version_and_rerun()


def _render_preset_section(ver: int) -> None:
    st.subheader("プリセット読込")
    presets = list_presets()
    preset_by_key = {p.key: p for p in presets}
    keys = [p.key for p in presets]

    selected_key = st.selectbox(
        "ベンチマーク盤面",
        options=keys,
        format_func=lambda k: preset_by_key[k].name,
        key=f"v{ver}_preset_select",
    )
    if selected_key is not None:
        st.caption(preset_by_key[selected_key].description)

    if st.button("プリセットを読み込む", key=f"v{ver}_load_preset_btn", width="stretch"):
        if selected_key is not None:
            _replace_draft_and_rerun(get_preset(selected_key))


def _render_json_and_reset_section(draft: UIDraftState, ver: int) -> None:
    st.subheader("盤面保存・読込・リセット")

    json_text = draft_to_json(draft)
    st.download_button(
        label="JSONをダウンロード",
        data=json_text,
        file_name="werewolf_9sta_board.json",
        mime="application/json",
        key=f"v{ver}_json_download_btn",
        width="stretch",
    )

    uploaded = st.file_uploader(
        "JSONファイルを読込",
        type=["json"],
        key=f"v{ver}_json_uploader",
    )
    if uploaded is not None:
        try:
            raw_str = uploaded.getvalue().decode("utf-8")
            loaded = draft_from_json(raw_str)
        except (UnicodeDecodeError, InvalidInputError, ValueError) as exc:
            err = exc if isinstance(exc, InvalidInputError) else InvalidInputError(str(exc))
            fmt = format_engine_error(err)
            st.error(f"**{fmt.title}**\n\n{fmt.message}")
        else:
            _replace_draft_and_rerun(loaded)

    with st.expander("JSONテキスト貼り付け読込", expanded=False):
        pasted = st.text_area(
            "JSON文字列",
            height=140,
            key=f"v{ver}_json_paste_area",
            placeholder='{"schema_version": "1.0", ...}',
        )
        if st.button("貼り付けJSONを読み込む", key=f"v{ver}_json_paste_btn", width="stretch"):
            try:
                loaded = draft_from_json(pasted)
            except (InvalidInputError, ValueError) as exc:
                err = exc if isinstance(exc, InvalidInputError) else InvalidInputError(str(exc))
                fmt = format_engine_error(err)
                st.error(f"**{fmt.title}**\n\n{fmt.message}")
            else:
                _replace_draft_and_rerun(loaded)

    if st.button("盤面を初期化", key=f"v{ver}_reset_btn", width="stretch"):
        _replace_draft_and_rerun(create_default_draft_state())


def _render_private_hand_panel(draft: UIDraftState, ver: int) -> None:
    ptype = draft.perspective

    if ptype is PerspectiveType.GOD:
        st.info("公開情報のみ（非公開手札の入力不要）")
        return

    # 共通：自分のプレイヤー選択
    curr_self = draft.self_player if draft.self_player in _ALL_PLAYER_OPTIONS else None
    new_self = st.selectbox(
        "自分のプレイヤー",
        options=_ALL_PLAYER_OPTIONS,
        index=_ALL_PLAYER_OPTIONS.index(curr_self),
        format_func=_fmt_player,
        key=f"v{ver}_persp_self_player",
    )
    draft.self_player = new_self

    if ptype in (PerspectiveType.VILLAGER, PerspectiveType.MADMAN):
        return

    if new_self is None:
        st.caption("まず自分のプレイヤーを選択してください。")
        return

    timeline = compute_draft_timeline(draft)

    # 狩人視点：生存夜（襲撃死当夜含む）ごとの護衛先
    if ptype is PerspectiveType.BODYGUARD:
        nights = eligible_guard_nights(draft)
        valid_night_set = set(nights)
        for stale_day in [d for d in draft.guard_targets if d not in valid_night_set]:
            draft.guard_targets.pop(stale_day, None)

        if not nights:
            st.caption("護衛先を入力する完了夜がまだありません。")
            return

        st.caption("※ 自己護衛不可。自身が襲撃死した当夜も護衛指定が必要です。")
        for night_day in nights:
            targets = available_guard_targets(draft, night_day)
            options: list[int | None] = [None, *targets]
            curr_target = draft.guard_targets.get(night_day)
            if curr_target not in options:
                curr_target = None
            selected = st.selectbox(
                f"{night_day}日目夜の護衛先",
                options=options,
                index=options.index(curr_target),
                format_func=_fmt_player,
                key=f"v{ver}_bg_guard_{night_day}",
            )
            draft.guard_targets[night_day] = selected
        return

    # 真占い師視点：1日目および生存夜（襲撃死当夜含む）ごとの非公開占い結果
    if ptype is PerspectiveType.TRUE_SEER:
        nights = eligible_private_seer_nights(draft)
        valid_night_set = set(nights)
        for stale_day in [d for d in draft.private_seer_results if d not in valid_night_set]:
            draft.private_seer_results.pop(stale_day, None)

        # 公開報告済みマップ（night_day -> (target, color)）
        public_seer_map: dict[int, tuple[int, Color]] = {}
        for claim in draft.seer_claims:
            if claim.actor == new_self and claim.target is not None:
                public_seer_map[1] = (claim.target, claim.color)
        for ev in draft.days:
            if ev.day >= 3:
                for rep in ev.morning_seer_reports:
                    if rep.actor == new_self and rep.target is not None:
                        public_seer_map[ev.day - 1] = (rep.target, rep.color)

        st.caption("※ 公開報告済みの夜は省略可。襲撃死当夜など未公開の占い結果を入力できます。")
        for night_day in nights:
            pub_info = public_seer_map.get(night_day)
            suffix = (
                f"（公開済み: {player_label(pub_info[0])}/{_COLOR_LABELS[pub_info[1]]}）"
                if pub_info is not None
                else "（未公開）"
            )
            enabled = st.checkbox(
                f"{night_day}日目夜の非公開占い結果を入力 {suffix}",
                value=night_day in draft.private_seer_results,
                key=f"v{ver}_seer_priv_enable_{night_day}",
            )
            if not enabled:
                draft.private_seer_results.pop(night_day, None)
                continue

            curr_entry = draft.private_seer_results.get(
                night_day,
                (pub_info[0], pub_info[1]) if pub_info is not None else (None, Color.WHITE),
            )
            targets = available_private_seer_targets(draft, night_day)
            options = [None, *targets]
            curr_target = curr_entry[0] if curr_entry[0] in options else None
            chosen_target = st.selectbox(
                f"{night_day}日目夜 占い対象",
                options=options,
                index=options.index(curr_target),
                format_func=_fmt_player,
                key=f"v{ver}_seer_priv_target_{night_day}",
            )
            color_options = [Color.WHITE] if night_day == 1 else [Color.WHITE, Color.BLACK]
            curr_color = curr_entry[1] if curr_entry[1] in color_options else Color.WHITE
            chosen_color = cast(
                Color,
                st.radio(
                    f"{night_day}日目夜 占い結果",
                    options=color_options,
                    index=color_options.index(curr_color),
                    format_func=lambda c: _COLOR_LABELS[c],
                    horizontal=True,
                    key=f"v{ver}_seer_priv_color_{night_day}",
                ),
            )
            draft.private_seer_results[night_day] = (chosen_target, chosen_color)
        return

    # 真霊能者視点：生存処刑日（襲撃死当日含む）ごとの非公開霊能結果
    if ptype is PerspectiveType.TRUE_MEDIUM:
        exec_days = eligible_private_medium_days(draft)
        valid_day_set = set(exec_days)
        for stale_day in [d for d in draft.private_medium_results if d not in valid_day_set]:
            draft.private_medium_results.pop(stale_day, None)

        if not exec_days:
            st.caption("霊能結果を入力できる処刑日がまだありません。")
            return

        public_med_map: dict[int, tuple[int, Color]] = {}
        for ev in draft.days:
            if ev.day >= 3:
                for rep in ev.morning_medium_reports:
                    if rep.actor == new_self and rep.target is not None:
                        public_med_map[ev.day - 1] = (rep.target, rep.color)

        st.caption("※ 襲撃死当日の処刑者色など、未公開の霊能結果を入力できます。")
        for exec_day in exec_days:
            targets = available_private_medium_targets(draft, exec_day)
            if not targets:
                continue
            exec_pid = targets[0]
            pub_info = public_med_map.get(exec_day)
            suffix = (
                f"（公開済み: {_COLOR_LABELS[pub_info[1]]}）"
                if pub_info is not None
                else "（未公開）"
            )
            enabled = st.checkbox(
                f"{exec_day}日目処刑（{player_label(exec_pid)}）の非公開結果 {suffix}",
                value=exec_day in draft.private_medium_results,
                key=f"v{ver}_med_priv_enable_{exec_day}",
            )
            if not enabled:
                draft.private_medium_results.pop(exec_day, None)
                continue

            curr_color = draft.private_medium_results.get(
                exec_day,
                (exec_pid, pub_info[1] if pub_info is not None else Color.WHITE),
            )[1]
            color_options = [Color.WHITE, Color.BLACK]
            chosen_color = cast(
                Color,
                st.radio(
                    f"{exec_day}日目処刑（{player_label(exec_pid)}）の色",
                    options=color_options,
                    index=color_options.index(curr_color),
                    format_func=lambda c: _COLOR_LABELS[c],
                    horizontal=True,
                    key=f"v{ver}_med_priv_color_{exec_day}",
                ),
            )
            draft.private_medium_results[exec_day] = (exec_pid, chosen_color)
        return

    # 人狼視点：相方人狼 + 完了夜ごとの襲撃先（仲間噛み除外、GJ夜は必須）
    if ptype is PerspectiveType.WEREWOLF:
        partner_options: list[int | None] = [
            None,
            *(p for p in range(PLAYER_COUNT) if p != new_self),
        ]
        curr_partner = draft.partner_wolf if draft.partner_wolf in partner_options else None
        new_partner = st.selectbox(
            "相方人狼",
            options=partner_options,
            index=partner_options.index(curr_partner),
            format_func=_fmt_player,
            key=f"v{ver}_wolf_partner",
        )
        draft.partner_wolf = new_partner

        if new_partner is None:
            st.caption("相方人狼を選択すると夜ごとの襲撃先を入力できます。")
            return

        nights = eligible_wolf_nights(draft)
        valid_night_set = set(nights)
        for stale_day in [d for d in draft.attack_targets if d not in valid_night_set]:
            draft.attack_targets.pop(stale_day, None)

        if not nights:
            st.caption("完了した夜がまだありません。")
            return

        for night_day in nights:
            snap = timeline.snapshots[night_day]
            valid_targets = available_wolf_attack_targets(draft, night_day)

            if snap.attacked_player is None:
                options = [None, *valid_targets]
                curr_target = draft.attack_targets.get(night_day)
                if curr_target not in options:
                    curr_target = None
                selected = st.selectbox(
                    f"{night_day}日目夜の襲撃先（GJ・必須）",
                    options=options,
                    index=options.index(curr_target),
                    format_func=_fmt_player,
                    key=f"v{ver}_wolf_attack_{night_day}",
                )
                if selected is None:
                    draft.attack_targets.pop(night_day, None)
                else:
                    draft.attack_targets[night_day] = selected
            else:
                killed = snap.attacked_player
                if killed in valid_targets:
                    draft.attack_targets[night_day] = killed
                    st.caption(f"{night_day}日目夜 襲撃先：{player_label(killed)}（襲撃成功と自動一致）")
                else:
                    draft.attack_targets.pop(night_day, None)
                    st.warning(
                        f"{night_day}日目夜の被襲撃者 {player_label(killed)} が人狼陣営と重複しています。"
                    )


def render_sidebar(draft: UIDraftState, ver: int) -> None:
    """サイドバー全体（プリセット・JSON入出力・リセット・7視点切替・非公開手札）を描画する。"""
    with st.sidebar:
        st.title("9スタ厳密確率計算")
        _render_preset_section(ver)
        st.divider()
        _render_json_and_reset_section(draft, ver)
        st.divider()

        st.subheader("視点設定（全7視点）")
        persp_options = list(PerspectiveType)
        selected_persp = cast(
            PerspectiveType,
            st.radio(
                "観測者視点",
                options=persp_options,
                index=persp_options.index(draft.perspective),
                format_func=lambda p: PERSPECTIVE_LABELS[p],
                key=f"v{ver}_perspective_radio",
            ),
        )
        draft.perspective = selected_persp

        st.markdown("**非公開手札入力**")
        _render_private_hand_panel(draft, ver)
