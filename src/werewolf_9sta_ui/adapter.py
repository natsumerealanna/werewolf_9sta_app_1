from __future__ import annotations

from werewolf_9sta import (
    Color,
    DayEvent,
    GameStateInput,
    InitialCO,
    InitialSeerClaim,
    InvalidInputError,
    MediumReport,
    NightOutcome,
    PerspectiveContext,
    PerspectiveType,
    SeerReport,
)

from .state import UIDraftState


def _build_cleaned_perspective(draft: UIDraftState) -> PerspectiveContext:
    """選択中の perspective に許可されたフィールドのみを抽出し、他視点の残存データをクレンジングする。"""
    ptype = draft.perspective
    if not isinstance(ptype, PerspectiveType):
        raise InvalidInputError(f"不正な視点タイプです: {ptype!r}")

    if ptype is PerspectiveType.GOD:
        return PerspectiveContext(perspective=PerspectiveType.GOD)

    if draft.self_player is None:
        raise InvalidInputError(
            f"視点「{ptype.value}」では自プレイヤーの選択が必須です。"
        )

    if ptype in (PerspectiveType.VILLAGER, PerspectiveType.MADMAN):
        return PerspectiveContext(
            perspective=ptype,
            self_player=draft.self_player,
        )

    if ptype is PerspectiveType.BODYGUARD:
        cleaned_guards: dict[int, int] = {}
        for night_day, target in draft.guard_targets.items():
            if target is None:
                raise InvalidInputError(f"{night_day}日目夜の護衛先が未選択です。")
            cleaned_guards[night_day] = target
        return PerspectiveContext(
            perspective=PerspectiveType.BODYGUARD,
            self_player=draft.self_player,
            guard_targets=cleaned_guards,
        )

    if ptype is PerspectiveType.WEREWOLF:
        if draft.partner_wolf is None:
            raise InvalidInputError("人狼視点では相方人狼の選択が必須です。")
        cleaned_attacks: dict[int, int] = {}
        for night_day, target in draft.attack_targets.items():
            if target is None:
                continue
            cleaned_attacks[night_day] = target
        return PerspectiveContext(
            perspective=PerspectiveType.WEREWOLF,
            self_player=draft.self_player,
            partner_wolf=draft.partner_wolf,
            attack_targets=cleaned_attacks,
        )

    if ptype is PerspectiveType.TRUE_SEER:
        cleaned_seer: dict[int, tuple[int, Color]] = {}
        for night_day, (target, color) in draft.private_seer_results.items():
            if target is None:
                raise InvalidInputError(f"{night_day}日目夜の非公開占い対象が未選択です。")
            cleaned_seer[night_day] = (target, color)
        return PerspectiveContext(
            perspective=PerspectiveType.TRUE_SEER,
            self_player=draft.self_player,
            private_seer_results=cleaned_seer,
        )

    if ptype is PerspectiveType.TRUE_MEDIUM:
        cleaned_medium: dict[int, tuple[int, Color]] = {}
        for exec_day, (target, color) in draft.private_medium_results.items():
            if target is None:
                raise InvalidInputError(f"{exec_day}日目の非公開霊能対象が未選択です。")
            cleaned_medium[exec_day] = (target, color)
        return PerspectiveContext(
            perspective=PerspectiveType.TRUE_MEDIUM,
            self_player=draft.self_player,
            private_medium_results=cleaned_medium,
        )

    raise InvalidInputError(f"未対応の視点タイプです: {ptype!r}")


def draft_to_game_state(draft: UIDraftState) -> GameStateInput:
    """UI ドラフト状態 UIDraftState をコアエンジン入力 GameStateInput へ変換する。"""
    seer_claims: list[InitialSeerClaim] = []
    for idx, claim in enumerate(draft.seer_claims, start=1):
        if claim.actor is None:
            raise InvalidInputError(f"2日目280秒の占いCO（{idx}件目）でプレイヤーが未選択です。")
        if claim.target is None:
            raise InvalidInputError(f"2日目280秒の占いCO（{idx}件目）で初日白先が未選択です。")
        seer_claims.append(
            InitialSeerClaim(actor=claim.actor, target=claim.target, color=claim.color)
        )

    medium_cos: list[int] = []
    for idx, m in enumerate(draft.medium_cos, start=1):
        if m is None:
            raise InvalidInputError(f"2日目280秒の霊能CO（{idx}件目）でプレイヤーが未選択です。")
        medium_cos.append(m)

    initial_co = InitialCO(
        seer_claims=tuple(seer_claims),
        medium_cos=tuple(medium_cos),
    )

    days_out: list[DayEvent] = []
    total_days = len(draft.days)
    for idx, d in enumerate(draft.days):
        is_final = idx == total_days - 1

        seer_reports: list[SeerReport] = []
        for r_idx, rep in enumerate(d.morning_seer_reports, start=1):
            if rep.actor is None:
                raise InvalidInputError(
                    f"{d.day}日目朝の占い報告（{r_idx}件目）で報告者が未選択です。"
                )
            if rep.target is None:
                raise InvalidInputError(
                    f"{d.day}日目朝の占い報告（{r_idx}件目）で対象プレイヤーが未選択です。"
                )
            seer_reports.append(SeerReport(actor=rep.actor, target=rep.target, color=rep.color))

        medium_reports: list[MediumReport] = []
        for r_idx, rep in enumerate(d.morning_medium_reports, start=1):
            if rep.actor is None:
                raise InvalidInputError(
                    f"{d.day}日目朝の霊能報告（{r_idx}件目）で報告者が未選択です。"
                )
            if rep.target is None:
                raise InvalidInputError(
                    f"{d.day}日目朝の霊能報告（{r_idx}件目）で対象プレイヤーが未選択です。"
                )
            medium_reports.append(
                MediumReport(actor=rep.actor, target=rep.target, color=rep.color)
            )

        bg_cos: list[int] = []
        for b_idx, bg in enumerate(d.bodyguard_cos, start=1):
            if bg is None:
                raise InvalidInputError(
                    f"{d.day}日目昼の狩人CO（{b_idx}件目）でプレイヤーが未選択です。"
                )
            bg_cos.append(bg)

        executed_player = d.executed_player
        night_outcome: NightOutcome | None

        if executed_player is None:
            if not is_final:
                raise InvalidInputError(f"{d.day}日目（途中日）の処刑先が未選択です。")
            # 最終日の処刑前（朝報告直後）評価：night_outcome は常に None
            night_outcome = None
        else:
            if d.night_mode == "unstarted":
                if not is_final:
                    raise InvalidInputError(
                        f"{d.day}日目（途中日）の夜結果が未確定（unstarted）です。"
                    )
                night_outcome = None
            elif d.night_mode == "gj":
                night_outcome = NightOutcome(attacked_player=None)
            elif d.night_mode == "attacked":
                if d.attacked_player is None:
                    raise InvalidInputError(
                        f"{d.day}日目夜（襲撃発生）の被襲撃プレイヤーが未選択です。"
                    )
                night_outcome = NightOutcome(attacked_player=d.attacked_player)
            else:
                raise InvalidInputError(
                    f"{d.day}日目夜のモードが不正です: {d.night_mode!r}"
                )

        days_out.append(
            DayEvent(
                day=d.day,
                morning_seer_reports=tuple(seer_reports),
                morning_medium_reports=tuple(medium_reports),
                bodyguard_cos=tuple(bg_cos),
                executed_player=executed_player,
                check_continue_after_execution=d.check_continue_after_execution,
                night_outcome=night_outcome,
                check_continue_after_night=d.check_continue_after_night,
            )
        )

    perspective = _build_cleaned_perspective(draft)

    return GameStateInput(
        initial_co=initial_co,
        days=tuple(days_out),
        perspective=perspective,
    )
