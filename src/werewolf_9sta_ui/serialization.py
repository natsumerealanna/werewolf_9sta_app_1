from __future__ import annotations

import json
from typing import Any

from werewolf_9sta import (
    Color,
    InvalidInputError,
    PerspectiveType,
    parse_player_label,
    player_label,
)

from .state import (
    VALID_NIGHT_MODES,
    DraftDayEvent,
    DraftMediumReport,
    DraftSeerClaim,
    DraftSeerReport,
    NightMode,
    UIDraftState,
)

SCHEMA_VERSION: str = "1.0"


def _encode_pid(pid: int | None) -> str | None:
    if pid is None:
        return None
    return player_label(pid)


def _decode_pid(value: Any, context: str, *, allow_none: bool = True) -> int | None:
    if value is None:
        if allow_none:
            return None
        raise InvalidInputError(f"JSONフィールド '{context}' に null は指定できません。")
    if not isinstance(value, str):
        raise InvalidInputError(
            f"JSONフィールド '{context}' は 'P1'〜'P9' の文字列である必要があります: {value!r}"
        )
    return parse_player_label(value)


def _decode_color(value: Any, context: str) -> Color:
    if not isinstance(value, str):
        raise InvalidInputError(f"JSONフィールド '{context}' の色が不正です: {value!r}")
    try:
        return Color(value)
    except ValueError as exc:
        raise InvalidInputError(f"JSONフィールド '{context}' の色が不正です: {value!r}") from exc


def _decode_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise InvalidInputError(f"JSONフィールド '{context}' は真偽値である必要があります: {value!r}")
    return value


def _decode_int_key(raw_key: Any, context: str) -> int:
    if not isinstance(raw_key, str) or not raw_key.isdigit():
        raise InvalidInputError(
            f"JSONオブジェクト '{context}' のキーは正の整数文字列である必要があります: {raw_key!r}"
        )
    return int(raw_key)


def draft_to_json(draft: UIDraftState) -> str:
    """UIDraftState を可読性の高い JSON 文字列（schema_version='1.0', 'P1'〜'P9'表記）へ変換する。"""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "initial_co": {
            "seer_claims": [
                {
                    "actor": _encode_pid(c.actor),
                    "target": _encode_pid(c.target),
                    "color": c.color.value,
                }
                for c in draft.seer_claims
            ],
            "medium_cos": [_encode_pid(m) for m in draft.medium_cos],
        },
        "days": [
            {
                "day": d.day,
                "morning_seer_reports": [
                    {
                        "actor": _encode_pid(r.actor),
                        "target": _encode_pid(r.target),
                        "color": r.color.value,
                    }
                    for r in d.morning_seer_reports
                ],
                "morning_medium_reports": [
                    {
                        "actor": _encode_pid(r.actor),
                        "target": _encode_pid(r.target),
                        "color": r.color.value,
                    }
                    for r in d.morning_medium_reports
                ],
                "bodyguard_cos": [_encode_pid(b) for b in d.bodyguard_cos],
                "executed_player": _encode_pid(d.executed_player),
                "check_continue_after_execution": d.check_continue_after_execution,
                "night_mode": d.night_mode,
                "attacked_player": _encode_pid(d.attacked_player),
                "check_continue_after_night": d.check_continue_after_night,
            }
            for d in draft.days
        ],
        "perspective": {
            "perspective": draft.perspective.value,
            "self_player": _encode_pid(draft.self_player),
            "partner_wolf": _encode_pid(draft.partner_wolf),
            "private_seer_results": {
                str(day): {"target": _encode_pid(target), "color": color.value}
                for day, (target, color) in sorted(draft.private_seer_results.items())
            },
            "private_medium_results": {
                str(day): {"target": _encode_pid(target), "color": color.value}
                for day, (target, color) in sorted(draft.private_medium_results.items())
            },
            "guard_targets": {
                str(day): _encode_pid(target)
                for day, target in sorted(draft.guard_targets.items())
            },
            "attack_targets": {
                str(day): _encode_pid(target)
                for day, target in sorted(draft.attack_targets.items())
            },
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def draft_from_json(raw_json: str) -> UIDraftState:
    """JSON 文字列を検証・パースして UIDraftState を復元する。"""
    if not isinstance(raw_json, str):
        raise InvalidInputError("JSON入力は文字列である必要があります。")

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise InvalidInputError(f"JSON構文エラー: {exc.msg} (line {exc.lineno}, col {exc.colno})") from exc

    if not isinstance(data, dict):
        raise InvalidInputError("JSONのルート要素はオブジェクトである必要があります。")

    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise InvalidInputError(
            f"未対応または欠落した schema_version です: {version!r}（期待値: {SCHEMA_VERSION!r}）"
        )

    # initial_co
    initial_co_raw = data.get("initial_co")
    if not isinstance(initial_co_raw, dict):
        raise InvalidInputError("JSONフィールド 'initial_co' はオブジェクトである必要があります。")

    seer_claims_raw = initial_co_raw.get("seer_claims")
    medium_cos_raw = initial_co_raw.get("medium_cos")
    if not isinstance(seer_claims_raw, list) or not isinstance(medium_cos_raw, list):
        raise InvalidInputError("'initial_co.seer_claims' と 'initial_co.medium_cos' は配列である必要があります。")

    seer_claims: list[DraftSeerClaim] = []
    for idx, item in enumerate(seer_claims_raw):
        if not isinstance(item, dict):
            raise InvalidInputError(f"initial_co.seer_claims[{idx}] はオブジェクトである必要があります。")
        seer_claims.append(
            DraftSeerClaim(
                actor=_decode_pid(item.get("actor"), f"initial_co.seer_claims[{idx}].actor"),
                target=_decode_pid(item.get("target"), f"initial_co.seer_claims[{idx}].target"),
                color=_decode_color(item.get("color", "white"), f"initial_co.seer_claims[{idx}].color"),
            )
        )

    medium_cos: list[int | None] = [
        _decode_pid(item, f"initial_co.medium_cos[{idx}]")
        for idx, item in enumerate(medium_cos_raw)
    ]

    # days
    days_raw = data.get("days", [])
    if not isinstance(days_raw, list):
        raise InvalidInputError("JSONフィールド 'days' は配列である必要があります。")

    days: list[DraftDayEvent] = []
    for idx, item in enumerate(days_raw):
        if not isinstance(item, dict):
            raise InvalidInputError(f"days[{idx}] はオブジェクトである必要があります。")

        day_val = item.get("day")
        if isinstance(day_val, bool) or not isinstance(day_val, int):
            raise InvalidInputError(f"days[{idx}].day は整数である必要があります: {day_val!r}")

        seer_reps_raw = item.get("morning_seer_reports", [])
        med_reps_raw = item.get("morning_medium_reports", [])
        bg_cos_raw = item.get("bodyguard_cos", [])
        if (
            not isinstance(seer_reps_raw, list)
            or not isinstance(med_reps_raw, list)
            or not isinstance(bg_cos_raw, list)
        ):
            raise InvalidInputError(f"days[{idx}] の報告・狩人COフィールドは配列である必要があります。")

        seer_reports: list[DraftSeerReport] = []
        for r_idx, rep in enumerate(seer_reps_raw):
            if not isinstance(rep, dict):
                raise InvalidInputError(f"days[{idx}].morning_seer_reports[{r_idx}] はオブジェクトである必要があります。")
            seer_reports.append(
                DraftSeerReport(
                    actor=_decode_pid(rep.get("actor"), f"days[{idx}].morning_seer_reports[{r_idx}].actor"),
                    target=_decode_pid(rep.get("target"), f"days[{idx}].morning_seer_reports[{r_idx}].target"),
                    color=_decode_color(rep.get("color"), f"days[{idx}].morning_seer_reports[{r_idx}].color"),
                )
            )

        medium_reports: list[DraftMediumReport] = []
        for r_idx, rep in enumerate(med_reps_raw):
            if not isinstance(rep, dict):
                raise InvalidInputError(f"days[{idx}].morning_medium_reports[{r_idx}] はオブジェクトである必要があります。")
            medium_reports.append(
                DraftMediumReport(
                    actor=_decode_pid(rep.get("actor"), f"days[{idx}].morning_medium_reports[{r_idx}].actor"),
                    target=_decode_pid(rep.get("target"), f"days[{idx}].morning_medium_reports[{r_idx}].target"),
                    color=_decode_color(rep.get("color"), f"days[{idx}].morning_medium_reports[{r_idx}].color"),
                )
            )

        bodyguard_cos: list[int] = []
        for b_idx, bg in enumerate(bg_cos_raw):
            bg_pid = _decode_pid(bg, f"days[{idx}].bodyguard_cos[{b_idx}]", allow_none=False)
            assert bg_pid is not None
            bodyguard_cos.append(bg_pid)

        night_mode_raw = item.get("night_mode", "unstarted")
        if night_mode_raw not in VALID_NIGHT_MODES:
            raise InvalidInputError(
                f"days[{idx}].night_mode が不正です: {night_mode_raw!r}（有効値: {VALID_NIGHT_MODES}）"
            )
        night_mode: NightMode = night_mode_raw

        days.append(
            DraftDayEvent(
                day=day_val,
                morning_seer_reports=seer_reports,
                morning_medium_reports=medium_reports,
                bodyguard_cos=bodyguard_cos,
                executed_player=_decode_pid(item.get("executed_player"), f"days[{idx}].executed_player"),
                check_continue_after_execution=_decode_bool(
                    item.get("check_continue_after_execution", True),
                    f"days[{idx}].check_continue_after_execution",
                ),
                night_mode=night_mode,
                attacked_player=_decode_pid(item.get("attacked_player"), f"days[{idx}].attacked_player"),
                check_continue_after_night=_decode_bool(
                    item.get("check_continue_after_night", True),
                    f"days[{idx}].check_continue_after_night",
                ),
            )
        )

    # perspective
    persp_raw = data.get("perspective", {})
    if not isinstance(persp_raw, dict):
        raise InvalidInputError("JSONフィールド 'perspective' はオブジェクトである必要があります。")

    ptype_val = persp_raw.get("perspective", PerspectiveType.GOD.value)
    if not isinstance(ptype_val, str):
        raise InvalidInputError(f"perspective.perspective が不正です: {ptype_val!r}")
    try:
        ptype = PerspectiveType(ptype_val)
    except ValueError as exc:
        raise InvalidInputError(f"perspective.perspective が不正です: {ptype_val!r}") from exc

    self_player = _decode_pid(persp_raw.get("self_player"), "perspective.self_player")
    partner_wolf = _decode_pid(persp_raw.get("partner_wolf"), "perspective.partner_wolf")

    def _decode_private_color_map(field_name: str) -> dict[int, tuple[int | None, Color]]:
        raw_map = persp_raw.get(field_name, {})
        if not isinstance(raw_map, dict):
            raise InvalidInputError(f"perspective.{field_name} はオブジェクトである必要があります。")
        out: dict[int, tuple[int | None, Color]] = {}
        for k, v in raw_map.items():
            day_k = _decode_int_key(k, f"perspective.{field_name}")
            if not isinstance(v, dict):
                raise InvalidInputError(
                    f"perspective.{field_name}[{k}] は {{'target', 'color'}} オブジェクトである必要があります。"
                )
            target = _decode_pid(v.get("target"), f"perspective.{field_name}[{k}].target")
            color = _decode_color(v.get("color"), f"perspective.{field_name}[{k}].color")
            out[day_k] = (target, color)
        return out

    def _decode_target_map(field_name: str) -> dict[int, int | None]:
        raw_map = persp_raw.get(field_name, {})
        if not isinstance(raw_map, dict):
            raise InvalidInputError(f"perspective.{field_name} はオブジェクトである必要があります。")
        out: dict[int, int | None] = {}
        for k, v in raw_map.items():
            day_k = _decode_int_key(k, f"perspective.{field_name}")
            out[day_k] = _decode_pid(v, f"perspective.{field_name}[{k}]")
        return out

    return UIDraftState(
        seer_claims=seer_claims,
        medium_cos=medium_cos,
        days=days,
        perspective=ptype,
        self_player=self_player,
        partner_wolf=partner_wolf,
        private_seer_results=_decode_private_color_map("private_seer_results"),
        private_medium_results=_decode_private_color_map("private_medium_results"),
        guard_targets=_decode_target_map("guard_targets"),
        attack_targets=_decode_target_map("attack_targets"),
    )
