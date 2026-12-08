from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from werewolf_9sta import Color, PerspectiveType

NightMode = Literal["unstarted", "attacked", "gj"]
VALID_NIGHT_MODES: tuple[NightMode, ...] = ("unstarted", "attacked", "gj")


@dataclass
class DraftSeerClaim:
    """UI編集用の2日目280秒 占いCOドラフト（None は未選択）。"""

    actor: int | None = None
    target: int | None = None
    color: Color = Color.WHITE


@dataclass
class DraftSeerReport:
    """UI編集用の3日目朝以降 占い報告ドラフト（None は未選択）。"""

    actor: int | None = None
    target: int | None = None
    color: Color = Color.WHITE


@dataclass
class DraftMediumReport:
    """UI編集用の3日目朝以降 霊能報告ドラフト（None は未選択）。"""

    actor: int | None = None
    target: int | None = None
    color: Color = Color.WHITE


@dataclass
class DraftDayEvent:
    """UI編集用の日次イベントドラフト（day >= 2）。"""

    day: int
    morning_seer_reports: list[DraftSeerReport] = field(default_factory=list)
    morning_medium_reports: list[DraftMediumReport] = field(default_factory=list)
    bodyguard_cos: list[int] = field(default_factory=list)
    executed_player: int | None = None
    check_continue_after_execution: bool = True
    night_mode: NightMode = "unstarted"
    attacked_player: int | None = None
    check_continue_after_night: bool = True


@dataclass
class UIDraftState:
    """Streamlit の st.session_state で保持・編集する盤面ドラフト状態。"""

    seer_claims: list[DraftSeerClaim] = field(default_factory=list)
    medium_cos: list[int | None] = field(default_factory=list)
    days: list[DraftDayEvent] = field(default_factory=list)
    perspective: PerspectiveType = PerspectiveType.GOD
    self_player: int | None = None
    partner_wolf: int | None = None
    private_seer_results: dict[int, tuple[int | None, Color]] = field(default_factory=dict)
    private_medium_results: dict[int, tuple[int | None, Color]] = field(default_factory=dict)
    guard_targets: dict[int, int | None] = field(default_factory=dict)
    attack_targets: dict[int, int | None] = field(default_factory=dict)


def create_default_draft_state() -> UIDraftState:
    """起動直後にそのまま有効な推論結果が表示されるデフォルト状態（BM1: 2-1初日神視点）。"""
    return UIDraftState(
        seer_claims=[
            DraftSeerClaim(actor=0, target=2, color=Color.WHITE),
            DraftSeerClaim(actor=1, target=3, color=Color.WHITE),
        ],
        medium_cos=[2],
        days=[],
        perspective=PerspectiveType.GOD,
    )
