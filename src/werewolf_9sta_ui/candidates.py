from __future__ import annotations

from dataclasses import dataclass

from werewolf_9sta import PLAYER_COUNT, PerspectiveType

from .state import UIDraftState

_ALL_PLAYERS: tuple[int, ...] = tuple(range(PLAYER_COUNT))


def _is_valid_pid(pid: int | None) -> bool:
    return not isinstance(pid, bool) and isinstance(pid, int) and 0 <= pid < PLAYER_COUNT


@dataclass(frozen=True)
class DayTimelineSnapshot:
    """各日 d における生存者集合・累積狩人CO・既占い履歴のスナップショット。"""

    day: int
    alive_start: frozenset[int]
    alive_exec: frozenset[int] | None
    alive_after_night: frozenset[int] | None
    executed_player: int | None
    attacked_player: int | None
    night_completed: bool
    cum_bg_cos_before_day: frozenset[int]
    cum_bg_cos_after_day: frozenset[int]
    seer_history_before_day: dict[int, frozenset[int]]
    seer_history_after_day: dict[int, frozenset[int]]


@dataclass(frozen=True)
class DraftTimeline:
    """UIDraftState 全体から算出した日次タイムライン情報。"""

    seer_cos: frozenset[int]
    medium_cos: frozenset[int]
    snapshots: dict[int, DayTimelineSnapshot]
    alive_latest: frozenset[int]
    cum_bg_cos_latest: frozenset[int]
    seer_history_latest: dict[int, frozenset[int]]


def compute_draft_timeline(draft: UIDraftState) -> DraftTimeline:
    """UIDraftState から各日の生存者集合・累積狩人CO・既占い履歴を順次算出する。"""
    seer_cos_set: set[int] = set()
    seer_history_by_night: dict[int, dict[int, int]] = {}

    for claim in draft.seer_claims:
        if _is_valid_pid(claim.actor):
            assert claim.actor is not None
            seer_cos_set.add(claim.actor)
            if _is_valid_pid(claim.target):
                assert claim.target is not None
                seer_history_by_night.setdefault(claim.actor, {})[1] = claim.target

    if draft.perspective is PerspectiveType.TRUE_SEER and _is_valid_pid(draft.self_player):
        assert draft.self_player is not None
        for night_day, (target, _) in draft.private_seer_results.items():
            if not isinstance(night_day, bool) and isinstance(night_day, int) and _is_valid_pid(target):
                assert target is not None
                seer_history_by_night.setdefault(draft.self_player, {}).setdefault(
                    night_day, target
                )

    medium_cos_set: set[int] = {m for m in draft.medium_cos if _is_valid_pid(m)}

    alive_current: frozenset[int] = frozenset(_ALL_PLAYERS)
    cum_bg_cos: frozenset[int] = frozenset()
    snapshots: dict[int, DayTimelineSnapshot] = {}

    for event in draft.days:
        day = event.day
        alive_start = alive_current
        cum_bg_before = cum_bg_cos

        # 朝報告前（d日目朝は d-1 日目夜の報告なので、night < d - 1 の履歴が既占い済み）
        report_night = day - 1
        history_before: dict[int, frozenset[int]] = {}
        all_seer_actors = seer_cos_set | set(seer_history_by_night.keys())
        for actor in all_seer_actors:
            nights_map = seer_history_by_night.get(actor, {})
            history_before[actor] = frozenset(
                t for n, t in nights_map.items() if n < report_night
            )

        # 朝報告の占い対象を report_night の履歴へ反映
        if day >= 3:
            for rep in event.morning_seer_reports:
                if _is_valid_pid(rep.actor) and _is_valid_pid(rep.target):
                    assert rep.actor is not None and rep.target is not None
                    seer_history_by_night.setdefault(rep.actor, {})[report_night] = rep.target

        history_after: dict[int, frozenset[int]] = {}
        all_seer_actors = seer_cos_set | set(seer_history_by_night.keys())
        for actor in all_seer_actors:
            nights_map = seer_history_by_night.get(actor, {})
            history_after[actor] = frozenset(
                t for n, t in nights_map.items() if n <= report_night
            )

        # 昼の狩人CO反映
        valid_day_bgs = {b for b in event.bodyguard_cos if _is_valid_pid(b)}
        cum_bg_after = cum_bg_before | frozenset(valid_day_bgs)

        # 昼処刑
        executed = event.executed_player if _is_valid_pid(event.executed_player) else None
        if executed is not None and executed in alive_start:
            alive_exec: frozenset[int] | None = alive_start - {executed}
        else:
            executed = None
            alive_exec = None

        # 夜結果
        attacked: int | None = None
        night_completed = False
        alive_after_night: frozenset[int] | None = None

        if alive_exec is not None:
            if event.night_mode == "gj":
                night_completed = True
                alive_after_night = alive_exec
            elif event.night_mode == "attacked":
                if _is_valid_pid(event.attacked_player) and event.attacked_player in alive_exec:
                    attacked = event.attacked_player
                    night_completed = True
                    alive_after_night = alive_exec - {attacked}

        snapshots[day] = DayTimelineSnapshot(
            day=day,
            alive_start=alive_start,
            alive_exec=alive_exec,
            alive_after_night=alive_after_night,
            executed_player=executed,
            attacked_player=attacked,
            night_completed=night_completed,
            cum_bg_cos_before_day=cum_bg_before,
            cum_bg_cos_after_day=cum_bg_after,
            seer_history_before_day=history_before,
            seer_history_after_day=history_after,
        )

        cum_bg_cos = cum_bg_after
        if alive_after_night is not None:
            alive_current = alive_after_night
        elif alive_exec is not None:
            alive_current = alive_exec

    latest_history: dict[int, frozenset[int]] = {
        actor: frozenset(nights_map.values())
        for actor, nights_map in seer_history_by_night.items()
    }

    return DraftTimeline(
        seer_cos=frozenset(seer_cos_set),
        medium_cos=frozenset(medium_cos_set),
        snapshots=snapshots,
        alive_latest=alive_current,
        cum_bg_cos_latest=cum_bg_cos,
        seer_history_latest=latest_history,
    )


def available_initial_seer_actors(
    draft: UIDraftState, *, include_current: int | None = None
) -> list[int]:
    """2日目280秒の占いCO候補（他占いCO・霊能COを除外）。"""
    used = {c.actor for c in draft.seer_claims if _is_valid_pid(c.actor)} | {
        m for m in draft.medium_cos if _is_valid_pid(m)
    }
    if include_current is not None:
        used.discard(include_current)
    return [p for p in _ALL_PLAYERS if p not in used]


def available_initial_seer_targets(actor: int | None) -> list[int]:
    """2日目280秒の初日白先候補（自分自身を除外）。"""
    return [p for p in _ALL_PLAYERS if p != actor]


def available_initial_medium_actors(
    draft: UIDraftState, *, include_current: int | None = None
) -> list[int]:
    """2日目280秒の霊能CO候補（占いCO・他霊能COを除外）。"""
    used = {c.actor for c in draft.seer_claims if _is_valid_pid(c.actor)} | {
        m for m in draft.medium_cos if _is_valid_pid(m)
    }
    if include_current is not None:
        used.discard(include_current)
    return [p for p in _ALL_PLAYERS if p not in used]


def available_bg_co_candidates(
    draft: UIDraftState,
    day: int,
    *,
    include_current: int | None = None,
) -> list[int]:
    """d日目昼に新規狩人CO可能な候補（生存者から占い/霊能COおよび過去狩人COを除外）。"""
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(day)
    if snap is None:
        return []
    forbidden = set(timeline.seer_cos | timeline.medium_cos | snap.cum_bg_cos_before_day)
    if include_current is not None:
        forbidden.discard(include_current)
    return sorted(p for p in snap.alive_start if p not in forbidden)


def available_morning_seer_actors(
    draft: UIDraftState,
    day: int,
    *,
    include_current: int | None = None,
) -> list[int]:
    """d日目朝（d >= 3）に占い報告可能な生存占いCO者。"""
    if day < 3:
        return []
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(day)
    if snap is None:
        return []

    day_event = next((e for e in draft.days if e.day == day), None)
    already_reported = (
        {r.actor for r in day_event.morning_seer_reports if _is_valid_pid(r.actor)}
        if day_event is not None
        else set()
    )
    if include_current is not None:
        already_reported.discard(include_current)

    return sorted(
        p for p in timeline.seer_cos if p in snap.alive_start and p not in already_reported
    )


def available_seer_report_targets(
    draft: UIDraftState,
    day: int,
    actor: int | None,
) -> list[int]:
    """d日目朝（d >= 3）の占い報告対象候補。

    前夜開始時生存者 A_{d-1}^{exec}（前夜襲撃死への占い有効・前日以前死亡者除外）から、
    報告者自身および報告者の過去占い済み対象（初日白＋前日までの自身報告）を除外する。
    """
    if day < 3 or not _is_valid_pid(actor):
        return []
    assert actor is not None
    timeline = compute_draft_timeline(draft)
    prev_snap = timeline.snapshots.get(day - 1)
    curr_snap = timeline.snapshots.get(day)
    if prev_snap is None or prev_snap.alive_exec is None or curr_snap is None:
        return []

    past_targets = curr_snap.seer_history_before_day.get(actor, frozenset())
    return sorted(
        p for p in prev_snap.alive_exec if p != actor and p not in past_targets
    )


def available_morning_medium_actors(
    draft: UIDraftState,
    day: int,
    *,
    include_current: int | None = None,
) -> list[int]:
    """d日目朝（d >= 3）に霊能報告可能な生存霊能CO者。"""
    if day < 3:
        return []
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(day)
    if snap is None:
        return []

    day_event = next((e for e in draft.days if e.day == day), None)
    already_reported = (
        {r.actor for r in day_event.morning_medium_reports if _is_valid_pid(r.actor)}
        if day_event is not None
        else set()
    )
    if include_current is not None:
        already_reported.discard(include_current)

    return sorted(
        p for p in timeline.medium_cos if p in snap.alive_start and p not in already_reported
    )


def available_medium_report_targets(draft: UIDraftState, day: int) -> list[int]:
    """d日目朝（d >= 3）の霊能報告対象候補（前日処刑者のみ）。"""
    if day < 3:
        return []
    timeline = compute_draft_timeline(draft)
    prev_snap = timeline.snapshots.get(day - 1)
    if prev_snap is None or prev_snap.executed_player is None:
        return []
    return [prev_snap.executed_player]


def available_execution_targets(draft: UIDraftState, day: int) -> list[int]:
    """d日目昼の処刑対象候補（A_d^{start}）。"""
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(day)
    if snap is None:
        return []
    return sorted(snap.alive_start)


def available_attack_targets(draft: UIDraftState, day: int) -> list[int]:
    """d日目夜の襲撃対象候補（A_d^{exec}）。"""
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(day)
    if snap is None or snap.alive_exec is None:
        return []
    return sorted(snap.alive_exec)


def eligible_guard_nights(draft: UIDraftState) -> list[int]:
    """狩人視点で護衛指定が必要な有効夜リスト（真狩人の生存夜・襲撃死当夜を含む）。"""
    if not _is_valid_pid(draft.self_player):
        return []
    assert draft.self_player is not None
    timeline = compute_draft_timeline(draft)
    return sorted(
        day
        for day, snap in timeline.snapshots.items()
        if snap.night_completed
        and snap.alive_exec is not None
        and draft.self_player in snap.alive_exec
    )


def available_guard_targets(draft: UIDraftState, night_day: int) -> list[int]:
    """狩人視点の護衛先候補（A_d^{exec} から自己護衛を除外）。"""
    if not _is_valid_pid(draft.self_player):
        return []
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(night_day)
    if snap is None or snap.alive_exec is None or draft.self_player not in snap.alive_exec:
        return []
    return sorted(p for p in snap.alive_exec if p != draft.self_player)


def eligible_wolf_nights(draft: UIDraftState) -> list[int]:
    """人狼視点で襲撃先入力の対象となる完了夜リスト。"""
    timeline = compute_draft_timeline(draft)
    return sorted(day for day, snap in timeline.snapshots.items() if snap.night_completed)


def available_wolf_attack_targets(draft: UIDraftState, night_day: int) -> list[int]:
    """人狼視点の襲撃先候補（A_d^{exec} から自プレイヤー・相方人狼を除外＝仲間噛み不可）。"""
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(night_day)
    if snap is None or snap.alive_exec is None:
        return []
    wolf_team = {p for p in (draft.self_player, draft.partner_wolf) if _is_valid_pid(p)}
    return sorted(p for p in snap.alive_exec if p not in wolf_team)


def eligible_private_seer_nights(draft: UIDraftState) -> list[int]:
    """真占い師視点で非公開占い結果を入力できる有効夜リスト（1日目＋襲撃死当夜含む生存完了夜）。"""
    if not _is_valid_pid(draft.self_player):
        return []
    assert draft.self_player is not None
    timeline = compute_draft_timeline(draft)
    nights = [1]
    nights.extend(
        sorted(
            day
            for day, snap in timeline.snapshots.items()
            if snap.night_completed
            and snap.alive_exec is not None
            and draft.self_player in snap.alive_exec
        )
    )
    return nights


def available_private_seer_targets(draft: UIDraftState, night_day: int) -> list[int]:
    """真占い師視点の非公開占い対象候補（自身および過去夜占い済みを除外）。"""
    if not _is_valid_pid(draft.self_player):
        return []
    assert draft.self_player is not None
    if night_day == 1:
        return [p for p in _ALL_PLAYERS if p != draft.self_player]

    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(night_day)
    if snap is None or snap.alive_exec is None or draft.self_player not in snap.alive_exec:
        return []

    past_targets: set[int] = set()
    for claim in draft.seer_claims:
        if claim.actor == draft.self_player and _is_valid_pid(claim.target):
            assert claim.target is not None
            past_targets.add(claim.target)
    for event in draft.days:
        report_night = event.day - 1
        if report_night < night_day:
            for rep in event.morning_seer_reports:
                if rep.actor == draft.self_player and _is_valid_pid(rep.target):
                    assert rep.target is not None
                    past_targets.add(rep.target)
    for n, (target, _) in draft.private_seer_results.items():
        if n < night_day and _is_valid_pid(target):
            assert target is not None
            past_targets.add(target)

    return sorted(
        p for p in snap.alive_exec if p != draft.self_player and p not in past_targets
    )


def eligible_private_medium_days(draft: UIDraftState) -> list[int]:
    """真霊能者視点で非公開霊能結果を入力できる処刑日リスト（襲撃死当日含む生存処刑日）。"""
    if not _is_valid_pid(draft.self_player):
        return []
    assert draft.self_player is not None
    timeline = compute_draft_timeline(draft)
    return sorted(
        day
        for day, snap in timeline.snapshots.items()
        if snap.alive_exec is not None and draft.self_player in snap.alive_exec
    )


def available_private_medium_targets(draft: UIDraftState, executed_day: int) -> list[int]:
    """真霊能者視点の非公開霊能対象候補（当該日の処刑者のみ）。"""
    if executed_day not in eligible_private_medium_days(draft):
        return []
    timeline = compute_draft_timeline(draft)
    snap = timeline.snapshots.get(executed_day)
    if snap is None or snap.executed_player is None:
        return []
    return [snap.executed_player]
