from __future__ import annotations

from typing import Protocol

import numpy as np

from .models import (
    TOTAL_STATES,
    Color,
    InitialSeerClaim,
    MediumReport,
    NightOutcome,
    PerspectiveType,
    Role,
    SeerReport,
)
from .state_space import StateSpace


def compute_valid_colors_pub(
    space: StateSpace,
    pub_valid_mask: np.ndarray,
    actor: int,
    target: int,
    is_seer: bool,
) -> frozenset[Color]:
    """公開盤面集合 pub_valid_mask (w_pub > 0) のみに基づいて有効報告色集合 R_valid を算出する。"""
    true_role = Role.SEER if is_seer else Role.MEDIUM
    actor_true_mask = pub_valid_mask & (space.assignments[:, actor] == true_role)
    if not np.any(actor_true_mask):
        return frozenset()

    target_is_wolf = space.assignments[:, target] == Role.WEREWOLF
    valid_colors: set[Color] = set()
    if np.any(actor_true_mask & (~target_is_wolf)):
        valid_colors.add(Color.WHITE)
    if np.any(actor_true_mask & target_is_wolf):
        valid_colors.add(Color.BLACK)
    return frozenset(valid_colors)


class LikelihoodModel(Protocol):
    """行動尤度モデル L_act のプロトコル（将来のパラメータ化拡張用）。"""

    def initial_white_likelihood(
        self,
        space: StateSpace,
        seer_claims: tuple[InitialSeerClaim, ...],
    ) -> np.ndarray: ...

    def night_transition_likelihood(
        self,
        space: StateSpace,
        alive_exec: frozenset[int],
        night_outcome: NightOutcome,
        perspective: PerspectiveType,
        guard_target: int | None = None,
        attack_target: int | None = None,
    ) -> np.ndarray: ...

    def morning_reports_likelihood(
        self,
        space: StateSpace,
        pub_valid_mask: np.ndarray,
        seer_reports: tuple[SeerReport, ...],
        medium_reports: tuple[MediumReport, ...],
    ) -> np.ndarray: ...


class UniformLikelihoodModel:
    """Week1 一様行動モデル（厳密一様分布 + 公開盤面基準の自爆回避）。"""

    def initial_white_likelihood(
        self,
        space: StateSpace,
        seer_claims: tuple[InitialSeerClaim, ...],
    ) -> np.ndarray:
        ll = np.ones(TOTAL_STATES, dtype=np.float64)
        for claim in seer_claims:
            if claim.target == claim.actor or claim.color is not Color.WHITE:
                return np.zeros(TOTAL_STATES, dtype=np.float64)

            is_true_seer = space.assignments[:, claim.actor] == Role.SEER
            target_is_wolf = space.assignments[:, claim.target] == Role.WEREWOLF
            claim_ll = np.where(
                is_true_seer,
                np.where(target_is_wolf, 0.0, 1.0 / 6.0),
                1.0 / 8.0,
            )
            ll *= claim_ll
        return ll

    def night_transition_likelihood(
        self,
        space: StateSpace,
        alive_exec: frozenset[int],
        night_outcome: NightOutcome,
        perspective: PerspectiveType,
        guard_target: int | None = None,
        attack_target: int | None = None,
    ) -> np.ndarray:
        n_alive = len(alive_exec)
        if n_alive == 0:
            return np.zeros(TOTAL_STATES, dtype=np.float64)

        alive_tuple = tuple(alive_exec)
        w_alive = np.isin(space.wolf_pairs[:, 0], alive_tuple).astype(np.int64) + np.isin(
            space.wolf_pairs[:, 1], alive_tuple
        ).astype(np.int64)
        non_wolf = n_alive - w_alive
        bg_alive = np.isin(space.bodyguard_idx, alive_tuple)

        safe_non_wolf = np.where(non_wolf > 0, non_wolf, 1).astype(np.float64)
        safe_n_minus_1 = float(max(n_alive - 1, 1))
        attacked = night_outcome.attacked_player

        # 1. 狩人視点専用式
        if perspective is PerspectiveType.BODYGUARD:
            out = np.zeros(TOTAL_STATES, dtype=np.float64)
            if attacked is None:
                if guard_target is not None:
                    guard_non_wolf = space.assignments[:, guard_target] != Role.WEREWOLF
                    cond = bg_alive & guard_non_wolf & (non_wolf > 0)
                    out = np.where(cond, 1.0 / safe_non_wolf, 0.0)
                return out

            k_non_wolf = (space.assignments[:, attacked] != Role.WEREWOLF) & (non_wolf > 0)
            if guard_target is not None:
                alive_bg_cond = bg_alive & k_non_wolf & (attacked != guard_target)
            else:
                alive_bg_cond = np.zeros(TOTAL_STATES, dtype=bool)
            dead_bg_cond = (~bg_alive) & k_non_wolf
            return np.where(alive_bg_cond | dead_bg_cond, 1.0 / safe_non_wolf, 0.0)

        # 2. 人狼視点専用式
        if perspective is PerspectiveType.WEREWOLF:
            a_d = attack_target if attack_target is not None else attacked
            if a_d is None:
                return np.zeros(TOTAL_STATES, dtype=np.float64)
            if attacked is not None and attacked != a_d:
                return np.zeros(TOTAL_STATES, dtype=np.float64)

            a_d_non_wolf = space.assignments[:, a_d] != Role.WEREWOLF
            a_d_is_bg = space.assignments[:, a_d] == Role.BODYGUARD

            if attacked is None:
                # GJ時：狩人生存 かつ 襲撃先が非狩人（自己護衛不可により襲撃先の非狩人確定）
                cond = a_d_non_wolf & bg_alive & (~a_d_is_bg) & (n_alive >= 2)
                return np.where(cond, 1.0 / safe_n_minus_1, 0.0)

            # k 襲撃死（k == a_d）
            certain_kill = a_d_non_wolf & ((~bg_alive) | a_d_is_bg)
            guarded_possible = a_d_non_wolf & bg_alive & (~a_d_is_bg) & (n_alive >= 2)
            out = np.zeros(TOTAL_STATES, dtype=np.float64)
            out = np.where(certain_kill, 1.0, out)
            out = np.where(guarded_possible, float(n_alive - 2) / safe_n_minus_1, out)
            return out

        # 3. 一般視点専用式（GOD / VILLAGER / TRUE_SEER / TRUE_MEDIUM / MADMAN）
        if attacked is None:
            cond = bg_alive & (non_wolf >= 2) & (n_alive >= 2)
            return np.where(
                cond,
                (non_wolf - 1).astype(np.float64) / (safe_non_wolf * safe_n_minus_1),
                0.0,
            )

        k_non_wolf = (space.assignments[:, attacked] != Role.WEREWOLF) & (non_wolf > 0)
        k_is_bg = space.assignments[:, attacked] == Role.BODYGUARD
        no_guard_on_k = k_non_wolf & ((~bg_alive) | k_is_bg)
        guard_possible_on_k = k_non_wolf & bg_alive & (~k_is_bg) & (n_alive >= 2)

        out = np.zeros(TOTAL_STATES, dtype=np.float64)
        out = np.where(no_guard_on_k, 1.0 / safe_non_wolf, out)
        out = np.where(
            guard_possible_on_k,
            float(n_alive - 2) / (safe_non_wolf * safe_n_minus_1),
            out,
        )
        return out

    def morning_reports_likelihood(
        self,
        space: StateSpace,
        pub_valid_mask: np.ndarray,
        seer_reports: tuple[SeerReport, ...],
        medium_reports: tuple[MediumReport, ...],
    ) -> np.ndarray:
        # 順序非依存性・手札非依存性を保証するため、固定された pub_valid_mask から
        # 全報告の R_valid を事前計算してから一括乗算する。
        precomputed: list[tuple[int, int, Color, Role, frozenset[Color]]] = []
        for report in seer_reports:
            r_valid = compute_valid_colors_pub(
                space=space,
                pub_valid_mask=pub_valid_mask,
                actor=report.actor,
                target=report.target,
                is_seer=True,
            )
            precomputed.append((report.actor, report.target, report.color, Role.SEER, r_valid))

        for report in medium_reports:
            r_valid = compute_valid_colors_pub(
                space=space,
                pub_valid_mask=pub_valid_mask,
                actor=report.actor,
                target=report.target,
                is_seer=False,
            )
            precomputed.append((report.actor, report.target, report.color, Role.MEDIUM, r_valid))

        ll = np.ones(TOTAL_STATES, dtype=np.float64)
        for actor, target, color, true_role, r_valid in precomputed:
            is_true = space.assignments[:, actor] == true_role
            target_is_wolf = space.assignments[:, target] == Role.WEREWOLF
            true_matches = target_is_wolf if color is Color.BLACK else (~target_is_wolf)
            true_ll = np.where(true_matches, 1.0, 0.0)

            if len(r_valid) == 2:
                fake_ll = 0.5
            elif len(r_valid) == 1:
                fake_ll = 1.0 if color in r_valid else 0.0
            else:
                fake_ll = 1.0

            ll *= np.where(is_true, true_ll, fake_ll)

        return ll
