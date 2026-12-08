from __future__ import annotations

import numpy as np

from .models import (
    PLAYER_COUNT,
    Formation,
    InferenceResult,
    Role,
)
from .state_space import StateSpace

_UNDETERMINED_EPS: float = 1e-15


def aggregate_result(
    space: StateSpace,
    formation: Formation,
    belief_pub: np.ndarray,
    belief_view: np.ndarray,
    alive_players: frozenset[int],
    executed_players: tuple[int, ...],
    seer_cos: frozenset[int],
    medium_cos: frozenset[int],
) -> InferenceResult:
    """正規化済み事後分布（主として belief_view）から推論結果指標を集計する。"""
    valid_state_count_pub = int(np.count_nonzero(belief_pub > 0.0))
    valid_state_count_view = int(np.count_nonzero(belief_view > 0.0))

    sorted_alive = tuple(sorted(alive_players))
    executed_tuple = tuple(executed_players)

    # 1. 全9名 × 全6役職の周辺確率
    roles_ordered = tuple(Role)
    role_count = len(roles_ordered)
    role_probabilities: dict[int, dict[Role, float]] = {}
    for pid in range(PLAYER_COUNT):
        counts = np.bincount(
            space.assignments[:, pid],
            weights=belief_view,
            minlength=role_count,
        )
        role_probabilities[pid] = {
            role: float(counts[int(role)]) for role in roles_ordered
        }

    # 2. CO内訳パターン確率・全体2wペア確率（belief_view > 0.0 の配役から集計）
    nonzero_indices = np.flatnonzero(belief_view > 0.0)
    co_players = tuple(sorted(seer_cos | medium_cos))

    co_assignment_probabilities: dict[tuple[tuple[int, Role], ...], float] = {}
    all_2w_pair_probabilities: dict[tuple[int, int], float] = {}

    assignments = space.assignments
    wolf_pairs = space.wolf_pairs

    for idx in nonzero_indices:
        prob = float(belief_view[idx])

        co_key = tuple((pid, Role(int(assignments[idx, pid]))) for pid in co_players)
        co_assignment_probabilities[co_key] = (
            co_assignment_probabilities.get(co_key, 0.0) + prob
        )

        pair_key = (int(wolf_pairs[idx, 0]), int(wolf_pairs[idx, 1]))
        all_2w_pair_probabilities[pair_key] = (
            all_2w_pair_probabilities.get(pair_key, 0.0) + prob
        )

    co_assignment_probabilities = {
        k: v for k, v in co_assignment_probabilities.items() if v > 0.0
    }
    all_2w_pair_probabilities = {
        k: v for k, v in all_2w_pair_probabilities.items() if v > 0.0
    }

    # 3. 残存人狼数確率（2LW / 1LW）
    w_alive = np.isin(wolf_pairs[:, 0], sorted_alive).astype(np.int8) + np.isin(
        wolf_pairs[:, 1], sorted_alive
    ).astype(np.int8)
    prob_2lw = float(belief_view[w_alive == 2].sum())
    prob_1lw = float(belief_view[w_alive == 1].sum())

    # 4. 未確定盤面での2層出力（条件付き生者のみ2wペア確率・条件付き1LW確率）
    conditional_alive_2w_pair_probabilities: dict[tuple[int, int], float] | None
    conditional_1lw_probabilities: dict[int, float] | None

    if prob_2lw > _UNDETERMINED_EPS and prob_1lw > _UNDETERMINED_EPS:
        alive_set = set(sorted_alive)
        conditional_alive_2w_pair_probabilities = {
            (i, j): prob / prob_2lw
            for (i, j), prob in all_2w_pair_probabilities.items()
            if i in alive_set and j in alive_set and prob > 0.0
        }

        mask_1lw = w_alive == 1
        conditional_1lw_probabilities = {
            pid: float(
                belief_view[mask_1lw & (assignments[:, pid] == Role.WEREWOLF)].sum()
            )
            / prob_1lw
            for pid in sorted_alive
        }
    else:
        conditional_alive_2w_pair_probabilities = None
        conditional_1lw_probabilities = None

    return InferenceResult(
        formation=formation,
        belief_pub=belief_pub,
        belief_view=belief_view,
        valid_state_count_pub=valid_state_count_pub,
        valid_state_count_view=valid_state_count_view,
        alive_players=sorted_alive,
        executed_players=executed_tuple,
        role_probabilities=role_probabilities,
        co_assignment_probabilities=co_assignment_probabilities,
        prob_2lw=prob_2lw,
        prob_1lw=prob_1lw,
        all_2w_pair_probabilities=all_2w_pair_probabilities,
        conditional_alive_2w_pair_probabilities=conditional_alive_2w_pair_probabilities,
        conditional_1lw_probabilities=conditional_1lw_probabilities,
    )
