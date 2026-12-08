from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from werewolf_9sta import (
    PLAYER_COUNT,
    InferenceResult,
    PerspectiveType,
    Role,
    player_label,
)

from .candidates import compute_draft_timeline
from .state import UIDraftState

ROLE_LABELS: dict[Role, str] = {
    Role.VILLAGER: "市民",
    Role.SEER: "占い",
    Role.MEDIUM: "霊能",
    Role.BODYGUARD: "狩人",
    Role.WEREWOLF: "人狼",
    Role.MADMAN: "狂人",
}

ROLE_SHORT_LABELS: dict[Role, str] = {
    Role.VILLAGER: "村",
    Role.SEER: "占",
    Role.MEDIUM: "霊",
    Role.BODYGUARD: "狩",
    Role.WEREWOLF: "狼",
    Role.MADMAN: "狂",
}

ROLE_COLUMNS: tuple[Role, ...] = (
    Role.VILLAGER,
    Role.SEER,
    Role.MEDIUM,
    Role.BODYGUARD,
    Role.WEREWOLF,
    Role.MADMAN,
)

PERSPECTIVE_DISPLAY_LABELS: dict[PerspectiveType, str] = {
    PerspectiveType.GOD: "神視点",
    PerspectiveType.VILLAGER: "市民視点",
    PerspectiveType.BODYGUARD: "狩人視点",
    PerspectiveType.TRUE_SEER: "真占い視点",
    PerspectiveType.TRUE_MEDIUM: "真霊能視点",
    PerspectiveType.MADMAN: "狂人視点",
    PerspectiveType.WEREWOLF: "人狼視点",
}


@dataclass(frozen=True)
class TwoWolfTables:
    """2層2wペア＆1LW比較テーブル群（確定盤面時は条件付きテーブルが None）。"""

    is_undetermined: bool
    all_pairs_df: pd.DataFrame
    conditional_alive_pairs_df: pd.DataFrame | None
    conditional_1lw_df: pd.DataFrame | None


def format_phase_summary(draft: UIDraftState) -> str:
    """現在の評価フェーズを日本語ラベルで返す。"""
    if not draft.days:
        return "2日目 280秒（一斉CO直後）"

    last = draft.days[-1]
    if last.executed_player is None:
        if last.day == 2:
            return "2日目 昼（処刑前）"
        return f"{last.day}日目 朝報告直後（処刑前）"

    if last.night_mode == "unstarted":
        return f"{last.day}日目 処刑直後（夜進行前）"
    if last.night_mode == "gj":
        return f"{last.day}日目 夜終了後（GJ）"
    return f"{last.day}日目 夜終了後"


def format_perspective_summary(draft: UIDraftState) -> str:
    """現在の観測視点を簡潔な日本語ラベルで返す。"""
    base = PERSPECTIVE_DISPLAY_LABELS[draft.perspective]
    if draft.perspective is PerspectiveType.GOD:
        return base
    if draft.self_player is None:
        return f"{base}（未選択）"
    self_lbl = player_label(draft.self_player)
    if draft.perspective is PerspectiveType.WEREWOLF:
        partner_lbl = (
            player_label(draft.partner_wolf) if draft.partner_wolf is not None else "未選択"
        )
        return f"{base} ({self_lbl}・相方{partner_lbl})"
    return f"{base} ({self_lbl})"


def format_wolf_status_label(result: InferenceResult) -> str:
    """残存人狼数の確定・未確定ステータスを返す。"""
    if (
        result.conditional_alive_2w_pair_probabilities is not None
        and result.conditional_1lw_probabilities is not None
    ):
        return "未確定盤面（2LW / 1LW 混在）"
    if result.prob_2lw >= 1.0 - 1e-9:
        return "2LW 確定"
    if result.prob_1lw >= 1.0 - 1e-9:
        return "1LW 確定"
    if result.prob_2lw <= 1e-9 and result.prob_1lw <= 1e-9:
        return "0LW（全人狼処刑・決着）"
    return "集計完了"


def build_role_probability_df(
    result: InferenceResult,
    draft: UIDraftState,
) -> pd.DataFrame:
    """全9名（P1〜P9）× 6役職の確率テーブル（0〜100%）を生成する。"""
    timeline = compute_draft_timeline(draft)
    alive_set = set(result.alive_players)

    death_labels: dict[int, str] = {}
    for day in sorted(timeline.snapshots):
        snap = timeline.snapshots[day]
        if snap.executed_player is not None:
            death_labels[snap.executed_player] = f"処刑({day}d)"
        if snap.attacked_player is not None:
            death_labels[snap.attacked_player] = f"襲撃死({day}d夜)"

    rows: list[dict[str, object]] = []
    for pid in range(PLAYER_COUNT):
        if pid in alive_set:
            status = "生存"
        else:
            status = death_labels.get(
                pid,
                "処刑" if pid in result.executed_players else "襲撃死",
            )

        if pid in timeline.seer_cos:
            co_label = "占いCO"
        elif pid in timeline.medium_cos:
            co_label = "霊能CO"
        elif pid in timeline.cum_bg_cos_latest:
            co_label = "狩人CO"
        else:
            co_label = "無CO"

        probs = result.role_probabilities[pid]
        row: dict[str, object] = {
            "プレイヤー": player_label(pid),
            "状態": status,
            "CO": co_label,
        }
        for role in ROLE_COLUMNS:
            row[ROLE_LABELS[role]] = float(probs[role] * 100.0)
        rows.append(row)

    return pd.DataFrame(rows)


def build_two_wolf_tables(result: InferenceResult) -> TwoWolfTables:
    """全体2wペア（死者込み）および未確定盤面時の条件付き2層テーブルを生成する。"""
    alive_set = set(result.alive_players)

    sorted_all_pairs = sorted(
        result.all_2w_pair_probabilities.items(),
        key=lambda item: (-item[1], item[0][0], item[0][1]),
    )
    all_rows: list[dict[str, object]] = []
    for (i, j), prob in sorted_all_pairs:
        i_alive = i in alive_set
        j_alive = j in alive_set
        if i_alive and j_alive:
            kind = "生者×生者"
        elif not i_alive and not j_alive:
            kind = "死者×死者"
        else:
            kind = "生者×死者"
        all_rows.append(
            {
                "2wペア": f"{player_label(i)} - {player_label(j)}",
                "区分": kind,
                "確率 (%)": float(prob * 100.0),
            }
        )
    all_pairs_df = pd.DataFrame(all_rows, columns=["2wペア", "区分", "確率 (%)"])

    cond_pairs = result.conditional_alive_2w_pair_probabilities
    cond_1lw = result.conditional_1lw_probabilities
    if cond_pairs is not None and cond_1lw is not None:
        sorted_cond_pairs = sorted(
            cond_pairs.items(),
            key=lambda item: (-item[1], item[0][0], item[0][1]),
        )
        cond_pair_rows = [
            {
                "生者2wペア": f"{player_label(i)} - {player_label(j)}",
                "条件付き確率 (%)": float(prob * 100.0),
            }
            for (i, j), prob in sorted_cond_pairs
        ]
        cond_alive_df = pd.DataFrame(
            cond_pair_rows,
            columns=["生者2wペア", "条件付き確率 (%)"],
        )

        sorted_cond_1lw = sorted(
            cond_1lw.items(),
            key=lambda item: (-item[1], item[0]),
        )
        cond_1lw_rows = [
            {
                "生存者": player_label(pid),
                "条件付き1LW確率 (%)": float(prob * 100.0),
            }
            for pid, prob in sorted_cond_1lw
        ]
        cond_1lw_df = pd.DataFrame(
            cond_1lw_rows,
            columns=["生存者", "条件付き1LW確率 (%)"],
        )
        return TwoWolfTables(
            is_undetermined=True,
            all_pairs_df=all_pairs_df,
            conditional_alive_pairs_df=cond_alive_df,
            conditional_1lw_df=cond_1lw_df,
        )

    return TwoWolfTables(
        is_undetermined=False,
        all_pairs_df=all_pairs_df,
        conditional_alive_pairs_df=None,
        conditional_1lw_df=None,
    )


def build_co_assignment_df(result: InferenceResult) -> pd.DataFrame:
    """CO内訳パターン確率テーブル（降順）を生成する。"""
    sorted_items = sorted(
        result.co_assignment_probabilities.items(),
        key=lambda item: (-item[1], item[0]),
    )
    rows = [
        {
            "CO内訳パターン": " / ".join(
                f"{player_label(pid)}:{ROLE_SHORT_LABELS[role]}" for pid, role in pattern
            ),
            "確率 (%)": float(prob * 100.0),
        }
        for pattern, prob in sorted_items
    ]
    return pd.DataFrame(rows, columns=["CO内訳パターン", "確率 (%)"])
