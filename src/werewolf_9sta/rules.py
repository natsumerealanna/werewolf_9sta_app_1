from __future__ import annotations

import numpy as np

from .models import (
    TOTAL_STATES,
    Color,
    Formation,
    InitialCO,
    InvalidInputError,
    PerspectiveContext,
    PerspectiveType,
    Role,
)
from .state_space import StateSpace


def perspective_hand_mask(space: StateSpace, perspective: PerspectiveContext) -> np.ndarray:
    """視点用重み配列 w_view のみに適用する手札フィルタ（w_pub には絶対に適用しない）。"""
    ptype = perspective.perspective
    if ptype is PerspectiveType.GOD:
        return np.ones(TOTAL_STATES, dtype=bool)

    self_player = perspective.self_player
    if self_player is None:
        raise InvalidInputError(f"Perspective {ptype.value} requires self_player.")

    if ptype is PerspectiveType.VILLAGER:
        return space.assignments[:, self_player] == Role.VILLAGER

    if ptype is PerspectiveType.BODYGUARD:
        return space.assignments[:, self_player] == Role.BODYGUARD

    if ptype is PerspectiveType.MADMAN:
        return space.assignments[:, self_player] == Role.MADMAN

    if ptype is PerspectiveType.WEREWOLF:
        partner_wolf = perspective.partner_wolf
        if partner_wolf is None:
            raise InvalidInputError("WEREWOLF perspective requires partner_wolf.")
        return (space.assignments[:, self_player] == Role.WEREWOLF) & (
            space.assignments[:, partner_wolf] == Role.WEREWOLF
        )

    if ptype is PerspectiveType.TRUE_SEER:
        mask = (space.assignments[:, self_player] == Role.SEER).copy()
        for target, color in perspective.private_seer_results.values():
            if color is Color.BLACK:
                mask &= space.assignments[:, target] == Role.WEREWOLF
            else:
                mask &= space.assignments[:, target] != Role.WEREWOLF
        return mask

    if ptype is PerspectiveType.TRUE_MEDIUM:
        mask = (space.assignments[:, self_player] == Role.MEDIUM).copy()
        for target, color in perspective.private_medium_results.values():
            if color is Color.BLACK:
                mask &= space.assignments[:, target] == Role.WEREWOLF
            else:
                mask &= space.assignments[:, target] != Role.WEREWOLF
        return mask

    raise InvalidInputError(f"Unsupported perspective type: {ptype!r}.")


def formation_mask(
    space: StateSpace,
    initial_co: InitialCO,
    formation: Formation,
) -> np.ndarray:
    """Week1 対象4陣形の役職内訳固定制約マスクを返す。"""
    seer_cos = tuple(claim.actor for claim in initial_co.seer_claims)
    medium_cos = tuple(initial_co.medium_cos)

    seer_in_s = np.isin(space.seer_idx, seer_cos)
    medium_in_m = np.isin(space.medium_idx, medium_cos)

    if formation is Formation.F1_1:
        return seer_in_s & medium_in_m

    madman_in_s = np.isin(space.madman_idx, seer_cos)

    if formation is Formation.F2_1:
        return seer_in_s & madman_in_s & medium_in_m

    if formation is Formation.F3_1:
        wolf_in_s = np.isin(space.wolf_pairs[:, 0], seer_cos) | np.isin(
            space.wolf_pairs[:, 1], seer_cos
        )
        return seer_in_s & madman_in_s & wolf_in_s & medium_in_m

    if formation is Formation.F2_2:
        wolf_in_m = np.isin(space.wolf_pairs[:, 0], medium_cos) | np.isin(
            space.wolf_pairs[:, 1], medium_cos
        )
        return seer_in_s & madman_in_s & medium_in_m & wolf_in_m

    raise InvalidInputError(f"Unsupported formation: {formation!r}.")


def game_continue_mask(space: StateSpace, alive_players: frozenset[int]) -> np.ndarray:
    """ゲーム継続条件 1 <= W < N / 2 を整数演算 (W >= 1) & (2 * W < N) で厳密判定する。"""
    n_alive = len(alive_players)
    if n_alive == 0:
        return np.zeros(TOTAL_STATES, dtype=bool)

    alive_tuple = tuple(alive_players)
    w_alive = np.isin(space.wolf_pairs[:, 0], alive_tuple).astype(np.int8) + np.isin(
        space.wolf_pairs[:, 1], alive_tuple
    ).astype(np.int8)
    return (w_alive >= 1) & (2 * w_alive < n_alive)


def day_constraints_mask(
    space: StateSpace,
    formation: Formation,
    seer_cos: frozenset[int],
    medium_cos: frozenset[int],
    alive_start: frozenset[int],
    cum_bg_cos: frozenset[int],
    executed_player: int | None,
    check_continue_after_execution: bool,
) -> np.ndarray:
    """昼フェーズの5つの決定論的論理制約を統合したブールマスクを返す。"""
    # 1. 重複CO禁止
    if cum_bg_cos & (seer_cos | medium_cos):
        return np.zeros(TOTAL_STATES, dtype=bool)

    mask = np.ones(TOTAL_STATES, dtype=bool)

    # 2. 狩人CO者の役職整合性（1-1特例と4狩CO除外）
    if cum_bg_cos:
        if formation is Formation.F1_1:
            if len(cum_bg_cos) > 3:
                return np.zeros(TOTAL_STATES, dtype=bool)
            for bg_co in cum_bg_cos:
                role_col = space.assignments[:, bg_co]
                mask &= (
                    (role_col == Role.BODYGUARD)
                    | (role_col == Role.WEREWOLF)
                    | (role_col == Role.MADMAN)
                )
        else:
            for bg_co in cum_bg_cos:
                role_col = space.assignments[:, bg_co]
                mask &= (role_col == Role.BODYGUARD) | (role_col == Role.WEREWOLF)

        # 3. 狩人対抗義務（生存条件付き統一制約）
        bg_alive = np.isin(space.bodyguard_idx, tuple(alive_start))
        bg_coed = np.isin(space.bodyguard_idx, tuple(cum_bg_cos))
        mask &= (~bg_alive) | bg_coed

    # 4. 無CO処刑者の非狩人制約
    if executed_player is not None and executed_player not in cum_bg_cos:
        mask &= space.assignments[:, executed_player] != Role.BODYGUARD

    # 5. 処刑直後のゲーム継続条件
    if executed_player is not None and check_continue_after_execution:
        alive_exec = alive_start - {executed_player}
        mask &= game_continue_mask(space, alive_exec)

    return mask
