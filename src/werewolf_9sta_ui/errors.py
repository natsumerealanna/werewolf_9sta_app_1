from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from werewolf_9sta import BoardContradictionError, InvalidInputError

ErrorCategory = Literal["invalid_input", "board_contradiction", "unexpected"]

_CONTRADICTION_RE = re.compile(
    r"in '(?P<stream>pub|view)' weights at phase '(?P<phase>[^']+)'"
)
_DAY_PHASE_RE = re.compile(r"^day(?P<day>\d+)_(?P<stage>morning_reports|daytime|night)$")

_STREAM_LABELS: dict[str, str] = {
    "pub": "公開盤面（w_pub）",
    "view": "観測者視点（w_view）",
}


def _format_phase_label(phase: str) -> str:
    if phase == "perspective_hand":
        return "視点手札フィルタ"
    if phase == "day2_initial_co":
        return "2日目280秒（一斉CO・初日白）"
    match = _DAY_PHASE_RE.match(phase)
    if match:
        day = match.group("day")
        stage = match.group("stage")
        stage_ja = {
            "morning_reports": "朝報告",
            "daytime": "昼（狩人CO・処刑・継続判定）",
            "night": "夜（襲撃・GJ・継続判定）",
        }[stage]
        return f"{day}日目 {stage_ja}"
    return phase


@dataclass(frozen=True)
class FormattedEngineError:
    """UI 表示用の構造化エラー情報。"""

    category: ErrorCategory
    title: str
    message: str
    hints: tuple[str, ...]


def format_engine_error(err: Exception) -> FormattedEngineError:
    """コアエンジンおよび Adapter の例外を日本語のタイトル・説明・修正ヒントへ整形する。"""
    raw = str(err)

    if isinstance(err, BoardContradictionError):
        match = _CONTRADICTION_RE.search(raw)
        if match:
            stream_ja = _STREAM_LABELS.get(match.group("stream"), match.group("stream"))
            phase_ja = _format_phase_label(match.group("phase"))
            msg = f"{phase_ja} の {stream_ja} で整合する配役が 0 件になりました。（詳細: {raw}）"
        else:
            msg = f"現在の盤面・視点条件と整合する配役が存在しません。（詳細: {raw}）"

        hints = (
            "決着ターン（全人狼処刑または人狼勝利）を入力している場合は、該当フェーズの「ゲーム継続中フラグ」を OFF に切り替えてください。",
            "視点の非公開手札（自役職・相方人狼・護衛先・襲撃先・非公開占い/霊能結果）に盤面との矛盾がないか確認してください。",
            "朝報告の白/黒、処刑先、被襲撃者・GJ、狩人CO（1-1の4狩CO除外など）の入力に誤りがないか確認してください。",
        )
        return FormattedEngineError(
            category="board_contradiction",
            title="盤面破綻（整合配役 0 件）",
            message=msg,
            hints=hints,
        )

    if isinstance(err, InvalidInputError):
        hints_list: list[str] = []
        lower = raw.lower()
        if "unsupported formation" in lower:
            hints_list.append("Week1 対応陣形は 1-1 / 2-1 / 3-1 / 2-2 の4陣形のみです。占いCO数と霊能CO数を確認してください。")
        if "duplicate co" in lower or "slide forbidden" in lower:
            hints_list.append("同一プレイヤーが複数の役職（占い・霊能・狩人）を重複CO（スライド）することはできません。")
        if "initial day-1 seer claim must be white" in lower:
            hints_list.append("初日（2日目280秒）の占い結果は必ず「白」のみ指定できます。")
        if "attack_targets" in lower:
            hints_list.append("人狼視点では GJ 夜の襲撃先指定が必須であり、仲間噛みは不可です。")
        if "guard" in lower:
            hints_list.append("狩人視点では生存夜（襲撃死当夜含む）の護衛先指定が必須であり、自己護衛・死亡翌夜以降の護衛指定は不可です。")
        if "already divined" in lower or "more than once" in lower or "ineligible seer target" in lower:
            hints_list.append("占い対象は前夜開始時の生存者（前夜襲撃死は可）のうち、自身および既占い済み以外を選択してください。")
        if not hints_list:
            hints_list.append("未選択の必須項目や、死亡済みプレイヤー・重複指定がないか入力内容を確認してください。")

        return FormattedEngineError(
            category="invalid_input",
            title="入力エラー（ルール・形式の不整合）",
            message=raw,
            hints=tuple(hints_list),
        )

    return FormattedEngineError(
        category="unexpected",
        title="予期しないエラー",
        message=raw or err.__class__.__name__,
        hints=("入力内容やJSON形式を確認のうえ、再度お試しください。",),
    )
