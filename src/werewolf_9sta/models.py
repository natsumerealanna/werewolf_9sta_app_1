from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from types import MappingProxyType

import numpy as np

PLAYER_COUNT: int = 9
TOTAL_STATES: int = 30_240


class InvalidInputError(ValueError):
    """ルール違反・対象外陣形・重複CO・不正なプレイヤー指定などの入力エラー。"""


class BoardContradictionError(ValueError):
    """盤面および視点制約を満たす整合配役が 0 件（Z = 0）となった盤面破綻エラー。"""


class Role(IntEnum):
    """9人スタンダード村（9スタ）の6役職。"""

    VILLAGER = 0
    SEER = 1
    MEDIUM = 2
    BODYGUARD = 3
    WEREWOLF = 4
    MADMAN = 5


ROLE_COUNTS: MappingProxyType[Role, int] = MappingProxyType(
    {
        Role.VILLAGER: 3,
        Role.SEER: 1,
        Role.MEDIUM: 1,
        Role.BODYGUARD: 1,
        Role.WEREWOLF: 2,
        Role.MADMAN: 1,
    }
)


class Color(str, Enum):
    """占い・霊能結果の色。"""

    WHITE = "white"
    BLACK = "black"


class Formation(str, Enum):
    """Week1 対象の4陣形（占いCO数-霊能CO数）。"""

    F1_1 = "1-1"
    F2_1 = "2-1"
    F3_1 = "3-1"
    F2_2 = "2-2"


class PerspectiveType(str, Enum):
    """全7視点（神視点 + 6役職視点）。"""

    GOD = "god"
    VILLAGER = "villager"
    BODYGUARD = "bodyguard"
    TRUE_SEER = "true_seer"
    TRUE_MEDIUM = "true_medium"
    MADMAN = "madman"
    WEREWOLF = "werewolf"


_LABEL_TO_PID: dict[str, int] = {f"P{i + 1}": i for i in range(PLAYER_COUNT)}


def player_label(pid: int) -> str:
    """内部プレイヤーID (0..8) を仕様表記 ('P1'..'P9') に変換する。"""
    if isinstance(pid, bool) or not isinstance(pid, int) or not (0 <= pid < PLAYER_COUNT):
        raise InvalidInputError(
            f"Invalid player id: {pid!r}. Expected integer in range 0..{PLAYER_COUNT - 1}."
        )
    return f"P{pid + 1}"


def parse_player_label(label: str) -> int:
    """仕様表記 ('P1'..'P9') を内部プレイヤーID (0..8) に変換する。"""
    if not isinstance(label, str) or label not in _LABEL_TO_PID:
        raise InvalidInputError(
            f"Invalid player label: {label!r}. Expected 'P1' through 'P{PLAYER_COUNT}'."
        )
    return _LABEL_TO_PID[label]


@dataclass(frozen=True)
class InitialSeerClaim:
    """2日目朝の初日占いCOと初日結果主張。"""

    actor: int
    target: int
    color: Color = Color.WHITE


@dataclass(frozen=True)
class InitialCO:
    """2日目朝の初期CO情報（占いCOおよび霊能CO）。"""

    seer_claims: tuple[InitialSeerClaim, ...]
    medium_cos: tuple[int, ...]


@dataclass(frozen=True)
class SeerReport:
    """3日目朝以降の占い報告。"""

    actor: int
    target: int
    color: Color


@dataclass(frozen=True)
class MediumReport:
    """3日目朝以降の霊能報告。"""

    actor: int
    target: int
    color: Color


@dataclass(frozen=True)
class NightOutcome:
    """夜フェーズの結果（attacked_player=None は GJ を意味する）。"""

    attacked_player: int | None


@dataclass(frozen=True)
class DayEvent:
    """d日目（d >= 2）の進行イベント。任意の途中フェーズでの評価に対応する。"""

    day: int
    morning_seer_reports: tuple[SeerReport, ...] = ()
    morning_medium_reports: tuple[MediumReport, ...] = ()
    bodyguard_cos: tuple[int, ...] = ()
    executed_player: int | None = None
    check_continue_after_execution: bool = True
    night_outcome: NightOutcome | None = None
    check_continue_after_night: bool = True


@dataclass(frozen=True)
class PerspectiveContext:
    """観測者視点固有の非公開情報。"""

    perspective: PerspectiveType = PerspectiveType.GOD
    self_player: int | None = None
    partner_wolf: int | None = None
    private_seer_results: dict[int, tuple[int, Color]] = field(default_factory=dict)
    private_medium_results: dict[int, tuple[int, Color]] = field(default_factory=dict)
    guard_targets: dict[int, int] = field(default_factory=dict)
    attack_targets: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class GameStateInput:
    """推論エンジンへの入力全体。"""

    initial_co: InitialCO
    days: tuple[DayEvent, ...] = ()
    perspective: PerspectiveContext = field(default_factory=PerspectiveContext)


@dataclass(frozen=True)
class InferenceResult:
    """厳密ベイズ推論の結果出力。"""

    formation: Formation
    belief_pub: np.ndarray
    belief_view: np.ndarray
    valid_state_count_pub: int
    valid_state_count_view: int
    alive_players: tuple[int, ...]
    executed_players: tuple[int, ...]
    role_probabilities: dict[int, dict[Role, float]]
    co_assignment_probabilities: dict[tuple[tuple[int, Role], ...], float]
    prob_2lw: float
    prob_1lw: float
    all_2w_pair_probabilities: dict[tuple[int, int], float]
    conditional_alive_2w_pair_probabilities: dict[tuple[int, int], float] | None
    conditional_1lw_probabilities: dict[int, float] | None
