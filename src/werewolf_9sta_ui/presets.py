from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from werewolf_9sta import Color, InvalidInputError, PerspectiveType

from .state import (
    DraftDayEvent,
    DraftMediumReport,
    DraftSeerClaim,
    DraftSeerReport,
    UIDraftState,
)


@dataclass(frozen=True)
class PresetInfo:
    """プリセット一覧表示用のメタ情報。"""

    key: str
    name: str
    description: str


def _make_bm1() -> UIDraftState:
    return UIDraftState(
        seer_claims=[
            DraftSeerClaim(actor=0, target=2, color=Color.WHITE),
            DraftSeerClaim(actor=1, target=3, color=Color.WHITE),
        ],
        medium_cos=[2],
        days=[],
        perspective=PerspectiveType.GOD,
    )


def _make_bm2() -> UIDraftState:
    return UIDraftState(
        seer_claims=[
            DraftSeerClaim(actor=0, target=3, color=Color.WHITE),
            DraftSeerClaim(actor=1, target=4, color=Color.WHITE),
            DraftSeerClaim(actor=2, target=4, color=Color.WHITE),
        ],
        medium_cos=[3],
        days=[],
        perspective=PerspectiveType.GOD,
    )


def _make_bm3_base() -> UIDraftState:
    draft = _make_bm1()
    draft.days = [
        DraftDayEvent(
            day=2,
            executed_player=4,
            night_mode="attacked",
            attacked_player=2,
        ),
        DraftDayEvent(
            day=3,
            morning_seer_reports=[
                DraftSeerReport(actor=0, target=5, color=Color.BLACK),
                DraftSeerReport(actor=1, target=5, color=Color.WHITE),
            ],
            morning_medium_reports=[],
            executed_player=None,
            night_mode="unstarted",
        ),
    ]
    return draft


def _make_bm3_god() -> UIDraftState:
    return _make_bm3_base()


def _make_bm3_medium_white() -> UIDraftState:
    draft = _make_bm3_base()
    draft.perspective = PerspectiveType.TRUE_MEDIUM
    draft.self_player = 2
    draft.private_medium_results = {2: (4, Color.WHITE)}
    return draft


def _make_bm3_medium_black() -> UIDraftState:
    draft = _make_bm3_base()
    draft.perspective = PerspectiveType.TRUE_MEDIUM
    draft.self_player = 2
    draft.private_medium_results = {2: (4, Color.BLACK)}
    return draft


def _make_bm3_villager_p6() -> UIDraftState:
    draft = _make_bm3_base()
    draft.perspective = PerspectiveType.VILLAGER
    draft.self_player = 5
    return draft


def _make_bm4() -> UIDraftState:
    draft = _make_bm1()
    draft.days = [
        DraftDayEvent(
            day=2,
            executed_player=4,
            night_mode="gj",
            attacked_player=None,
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
    ]
    return draft


def _make_bm5() -> UIDraftState:
    return UIDraftState(
        seer_claims=[
            DraftSeerClaim(actor=0, target=2, color=Color.WHITE),
            DraftSeerClaim(actor=1, target=4, color=Color.WHITE),
        ],
        medium_cos=[2, 3],
        days=[
            DraftDayEvent(
                day=2,
                executed_player=5,
                night_mode="attacked",
                attacked_player=6,
            ),
            DraftDayEvent(
                day=3,
                morning_seer_reports=[
                    DraftSeerReport(actor=0, target=7, color=Color.BLACK),
                    DraftSeerReport(actor=1, target=7, color=Color.WHITE),
                ],
                morning_medium_reports=[
                    DraftMediumReport(actor=2, target=5, color=Color.WHITE),
                    DraftMediumReport(actor=3, target=5, color=Color.BLACK),
                ],
                executed_player=None,
                night_mode="unstarted",
            ),
        ],
        perspective=PerspectiveType.GOD,
    )


_PRESET_REGISTRY: tuple[tuple[PresetInfo, Callable[[], UIDraftState]], ...] = (
    (
        PresetInfo(
            key="bm1",
            name="BM1: 2-1陣形・2日目280秒（神視点）",
            description="占いCO=P1(P3白), P2(P4白)、霊能CO=P3。整合配役100通り。",
        ),
        _make_bm1,
    ),
    (
        PresetInfo(
            key="bm2",
            name="BM2: 3-1陣形・2日目280秒・白被り（神視点）",
            description="占いCO=P1(P4白), P2(P5白), P3(P5白)、霊能CO=P4。整合配役104通り。",
        ),
        _make_bm2,
    ),
    (
        PresetInfo(
            key="bm3_god",
            name="BM3-a: 2-1陣形・3日目朝・霊能襲撃死（神視点）",
            description="2日目P5処刑・夜2P3霊能襲撃死・3日目P1黒/P2白。2LW/1LW未確定の2層出力。",
        ),
        _make_bm3_god,
    ),
    (
        PresetInfo(
            key="bm3_medium_white",
            name="BM3-b(白): 霊能襲撃死・真霊能P3視点（P5白）",
            description="BM3盤面で襲撃死した真霊能P3が2日目処刑P5を白確認した視点。",
        ),
        _make_bm3_medium_white,
    ),
    (
        PresetInfo(
            key="bm3_medium_black",
            name="BM3-b(黒): 霊能襲撃死・真霊能P3視点（P5黒）",
            description="BM3盤面で襲撃死した真霊能P3が2日目処刑P5を黒確認した視点。",
        ),
        _make_bm3_medium_black,
    ),
    (
        PresetInfo(
            key="bm3_villager_p6",
            name="BM3-c: 霊能襲撃死・市民P6視点（誤爆黒出し）",
            description="BM3盤面でP1から黒出しされた市民P6の視点。2系統分離を検証。",
        ),
        _make_bm3_villager_p6,
    ),
    (
        PresetInfo(
            key="bm4",
            name="BM4: 2-1陣形・3日目朝・GJ発生（神視点）",
            description="2日目P5処刑・夜2GJ・3日目P3白/P1黒/P2白。夜遷移と狩人位置推定。",
        ),
        _make_bm4,
    ),
    (
        PresetInfo(
            key="bm5",
            name="BM5: 2-2陣形・3日目朝・霊能割れ（神視点・v1.2厳密解）",
            description="2-2霊能割れ盤面。{P4,P8}, {P4,P9}, {P3,P6} の全3組（133/416, 133/416, 75/208）。",
        ),
        _make_bm5,
    ),
)

_PRESET_BUILDERS: dict[str, Callable[[], UIDraftState]] = {
    info.key: builder for info, builder in _PRESET_REGISTRY
}

PRESETS: tuple[PresetInfo, ...] = tuple(info for info, _ in _PRESET_REGISTRY)


def list_presets() -> tuple[PresetInfo, ...]:
    """利用可能なプリセット一覧を返す。"""
    return PRESETS


def get_preset(key: str) -> UIDraftState:
    """指定キーのプリセットを新規の UIDraftState インスタンスとして返す。"""
    builder = _PRESET_BUILDERS.get(key)
    if builder is None:
        raise InvalidInputError(
            f"不明なプリセットキーです: {key!r}（有効値: {tuple(_PRESET_BUILDERS.keys())}）"
        )
    return builder()
