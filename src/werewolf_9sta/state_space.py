from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass

import numpy as np

from .models import PLAYER_COUNT, TOTAL_STATES, Role

_WOLF_PAIR_COUNT: int = 36  # C(9, 2)
_SPECIAL_ROLE_PERMS: int = 840  # P(7, 4)


@dataclass(frozen=True)
class StateSpace:
    """9スタ全30,240通りの配役状態空間（すべて読み取り専用配列）。"""

    assignments: np.ndarray
    seer_idx: np.ndarray
    medium_idx: np.ndarray
    bodyguard_idx: np.ndarray
    madman_idx: np.ndarray
    wolf_pairs: np.ndarray


def _build_state_space() -> StateSpace:
    """組み合わせ直接列挙により全30,240通りの配役空間を決定論的に生成する。

    9名から人狼2名を選ぶ組み合わせ C(9, 2) = 36 通りそれぞれに対し、
    残り7名から (占い, 霊能, 狩人, 狂人) を選ぶ順列 P(7, 4) = 840 通りを割り当て、
    残る3名を市民とする（36 * 840 = 30,240 通り）。
    """
    assignments = np.full((TOTAL_STATES, PLAYER_COUNT), Role.VILLAGER, dtype=np.int8)
    seer_idx = np.empty(TOTAL_STATES, dtype=np.int8)
    medium_idx = np.empty(TOTAL_STATES, dtype=np.int8)
    bodyguard_idx = np.empty(TOTAL_STATES, dtype=np.int8)
    madman_idx = np.empty(TOTAL_STATES, dtype=np.int8)
    wolf_pairs = np.empty((TOTAL_STATES, 2), dtype=np.int8)

    # 残り7名の相対添字 0..6 に対する (占い, 霊能, 狩人, 狂人) の全840順列
    rel_perms = np.array(
        list(itertools.permutations(range(PLAYER_COUNT - 2), 4)),
        dtype=np.int8,
    )
    assert rel_perms.shape == (_SPECIAL_ROLE_PERMS, 4)

    all_players = tuple(range(PLAYER_COUNT))
    for pair_i, (w0, w1) in enumerate(itertools.combinations(all_players, 2)):
        start = pair_i * _SPECIAL_ROLE_PERMS
        end = start + _SPECIAL_ROLE_PERMS
        row_ids = np.arange(start, end)

        remaining = np.array(
            [p for p in all_players if p != w0 and p != w1],
            dtype=np.int8,
        )
        special_players = remaining[rel_perms]

        seers = special_players[:, 0]
        mediums = special_players[:, 1]
        bodyguards = special_players[:, 2]
        madmen = special_players[:, 3]

        assignments[start:end, w0] = Role.WEREWOLF
        assignments[start:end, w1] = Role.WEREWOLF
        assignments[row_ids, seers] = Role.SEER
        assignments[row_ids, mediums] = Role.MEDIUM
        assignments[row_ids, bodyguards] = Role.BODYGUARD
        assignments[row_ids, madmen] = Role.MADMAN

        seer_idx[start:end] = seers
        medium_idx[start:end] = mediums
        bodyguard_idx[start:end] = bodyguards
        madman_idx[start:end] = madmen
        wolf_pairs[start:end, 0] = w0
        wolf_pairs[start:end, 1] = w1

    for arr in (assignments, seer_idx, medium_idx, bodyguard_idx, madman_idx, wolf_pairs):
        arr.setflags(write=False)

    return StateSpace(
        assignments=assignments,
        seer_idx=seer_idx,
        medium_idx=medium_idx,
        bodyguard_idx=bodyguard_idx,
        madman_idx=madman_idx,
        wolf_pairs=wolf_pairs,
    )


@functools.lru_cache(maxsize=1)
def get_state_space() -> StateSpace:
    """全30,240通りの配役空間をキャッシュして返す。"""
    return _build_state_space()
