from __future__ import annotations

from .models import (
    PLAYER_COUNT,
    Color,
    DayEvent,
    Formation,
    GameStateInput,
    InitialCO,
    InvalidInputError,
    NightOutcome,
    PerspectiveContext,
    PerspectiveType,
)

_FORMATION_MAP: dict[tuple[int, int], Formation] = {
    (1, 1): Formation.F1_1,
    (2, 1): Formation.F2_1,
    (3, 1): Formation.F3_1,
    (2, 2): Formation.F2_2,
}


def _validate_pid(pid: object, context: str) -> int:
    if isinstance(pid, bool) or not isinstance(pid, int) or not (0 <= pid < PLAYER_COUNT):
        raise InvalidInputError(
            f"Invalid player id for {context}: {pid!r}. Expected int in 0..{PLAYER_COUNT - 1}."
        )
    return pid


def _validate_color(color: object, context: str) -> Color:
    if not isinstance(color, Color):
        raise InvalidInputError(f"Invalid color for {context}: {color!r}. Expected Color enum.")
    return color


def _validate_day_key(day: object, context: str) -> int:
    if isinstance(day, bool) or not isinstance(day, int):
        raise InvalidInputError(f"Invalid day key for {context}: {day!r}. Expected int.")
    return day


def detect_formation(initial_co: InitialCO) -> Formation:
    """2日目280秒の初期CO人数から Week1 対象の4陣形を判定する。"""
    key = (len(initial_co.seer_claims), len(initial_co.medium_cos))
    formation = _FORMATION_MAP.get(key)
    if formation is None:
        raise InvalidInputError(
            f"Unsupported formation {key[0]}-{key[1]}. "
            "Week1 supports only 1-1, 2-1, 3-1, and 2-2."
        )
    return formation


def _validate_initial_co(initial_co: InitialCO) -> tuple[Formation, set[int], set[int], dict[int, set[int]], dict[int, tuple[int, Color]]]:
    seer_cos: set[int] = set()
    seer_history: dict[int, set[int]] = {}
    initial_seer_map: dict[int, tuple[int, Color]] = {}

    for claim in initial_co.seer_claims:
        actor = _validate_pid(claim.actor, "initial_co.seer_claims.actor")
        target = _validate_pid(claim.target, "initial_co.seer_claims.target")
        color = _validate_color(claim.color, "initial_co.seer_claims.color")

        if actor in seer_cos:
            raise InvalidInputError(f"Duplicate seer CO actor in initial_co: {actor}.")
        if target == actor:
            raise InvalidInputError(f"Seer cannot divine self on day 1: actor={actor}.")
        if color is not Color.WHITE:
            raise InvalidInputError(
                f"Initial day-1 seer claim must be WHITE, got {color!r} from actor={actor}."
            )

        seer_cos.add(actor)
        seer_history[actor] = {target}
        initial_seer_map[actor] = (target, color)

    medium_cos: set[int] = set()
    for medium in initial_co.medium_cos:
        actor = _validate_pid(medium, "initial_co.medium_cos")
        if actor in medium_cos:
            raise InvalidInputError(f"Duplicate medium CO actor in initial_co: {actor}.")
        medium_cos.add(actor)

    overlap = seer_cos & medium_cos
    if overlap:
        raise InvalidInputError(f"Duplicate CO between seer and medium is forbidden: {sorted(overlap)}.")

    formation = detect_formation(initial_co)
    return formation, seer_cos, medium_cos, seer_history, initial_seer_map


def _validate_days(
    days: tuple[DayEvent, ...],
    seer_cos: set[int],
    medium_cos: set[int],
    seer_history: dict[int, set[int]],
) -> tuple[
    dict[int, frozenset[int]],
    dict[int, int],
    dict[int, NightOutcome],
    dict[int, dict[int, tuple[int, Color]]],
    dict[int, dict[int, tuple[int, Color]]],
]:
    alive_morning: set[int] = set(range(PLAYER_COUNT))
    cum_bg_cos: set[int] = set()
    co_seer_or_medium = seer_cos | medium_cos

    alive_exec_by_day: dict[int, frozenset[int]] = {}
    executed_by_day: dict[int, int] = {}
    night_outcome_by_day: dict[int, NightOutcome] = {}
    public_seer_by_night: dict[int, dict[int, tuple[int, Color]]] = {}
    public_medium_by_day: dict[int, dict[int, tuple[int, Color]]] = {}

    total_days = len(days)
    for idx, event in enumerate(days):
        expected_day = idx + 2
        if isinstance(event.day, bool) or not isinstance(event.day, int) or event.day != expected_day:
            raise InvalidInputError(
                f"Day events must be sequential starting at day 2. Expected day {expected_day}, got {event.day!r}."
            )

        is_final_day = idx == total_days - 1

        if event.day == 2:
            if event.morning_seer_reports:
                raise InvalidInputError("morning_seer_reports must be empty on day 2.")
            if event.morning_medium_reports:
                raise InvalidInputError("morning_medium_reports must be empty on day 2.")
        else:
            prev_day = event.day - 1
            alive_prev_night_start = alive_exec_by_day[prev_day]
            prev_executed = executed_by_day[prev_day]

            seen_seer_actors: set[int] = set()
            seer_reports_for_prev_night: dict[int, tuple[int, Color]] = {}
            for report in event.morning_seer_reports:
                actor = _validate_pid(report.actor, f"day {event.day} morning_seer_reports.actor")
                target = _validate_pid(report.target, f"day {event.day} morning_seer_reports.target")
                color = _validate_color(report.color, f"day {event.day} morning_seer_reports.color")

                if actor not in seer_cos:
                    raise InvalidInputError(f"Seer report actor {actor} is not in seer COs.")
                if actor not in alive_morning:
                    raise InvalidInputError(
                        f"Dead player {actor} cannot submit morning seer report on day {event.day}."
                    )
                if actor in seen_seer_actors:
                    raise InvalidInputError(
                        f"Duplicate morning seer report from actor {actor} on day {event.day}."
                    )
                if target not in alive_prev_night_start:
                    raise InvalidInputError(
                        f"Ineligible seer target {target} on day {event.day} morning "
                        f"(must be alive at start of night {prev_day})."
                    )
                if target == actor:
                    raise InvalidInputError(
                        f"Seer {actor} cannot divine self on night {prev_day}."
                    )
                if target in seer_history[actor]:
                    raise InvalidInputError(
                        f"Seer {actor} already divined target {target} before night {prev_day}."
                    )

                seen_seer_actors.add(actor)
                seer_history[actor].add(target)
                seer_reports_for_prev_night[actor] = (target, color)
            public_seer_by_night[prev_day] = seer_reports_for_prev_night

            seen_medium_actors: set[int] = set()
            medium_reports_for_prev_day: dict[int, tuple[int, Color]] = {}
            for report in event.morning_medium_reports:
                actor = _validate_pid(report.actor, f"day {event.day} morning_medium_reports.actor")
                target = _validate_pid(report.target, f"day {event.day} morning_medium_reports.target")
                color = _validate_color(report.color, f"day {event.day} morning_medium_reports.color")

                if actor not in medium_cos:
                    raise InvalidInputError(f"Medium report actor {actor} is not in medium COs.")
                if actor not in alive_morning:
                    raise InvalidInputError(
                        f"Dead player {actor} cannot submit morning medium report on day {event.day}."
                    )
                if actor in seen_medium_actors:
                    raise InvalidInputError(
                        f"Duplicate morning medium report from actor {actor} on day {event.day}."
                    )
                if target != prev_executed:
                    raise InvalidInputError(
                        f"Medium report target on day {event.day} must match day {prev_day} "
                        f"executed player {prev_executed}, got {target}."
                    )

                seen_medium_actors.add(actor)
                medium_reports_for_prev_day[actor] = (target, color)
            public_medium_by_day[prev_day] = medium_reports_for_prev_day

        for bg in event.bodyguard_cos:
            bg_pid = _validate_pid(bg, f"day {event.day} bodyguard_cos")
            if bg_pid not in alive_morning:
                raise InvalidInputError(
                    f"Dead player {bg_pid} cannot CO bodyguard on day {event.day}."
                )
            if bg_pid in co_seer_or_medium:
                raise InvalidInputError(
                    f"Player {bg_pid} cannot CO bodyguard after seer/medium CO (slide forbidden)."
                )
            if bg_pid in cum_bg_cos:
                raise InvalidInputError(
                    f"Duplicate bodyguard CO for player {bg_pid} on day {event.day}."
                )
            cum_bg_cos.add(bg_pid)

        if not is_final_day:
            if event.executed_player is None:
                raise InvalidInputError(
                    f"Non-final day {event.day} must specify executed_player."
                )
            if event.night_outcome is None:
                raise InvalidInputError(
                    f"Non-final day {event.day} must specify night_outcome."
                )
        elif event.executed_player is None and event.night_outcome is not None:
            raise InvalidInputError(
                f"Day {event.day} cannot specify night_outcome when executed_player is None."
            )

        if event.executed_player is not None:
            exec_pid = _validate_pid(event.executed_player, f"day {event.day} executed_player")
            if exec_pid not in alive_morning:
                raise InvalidInputError(
                    f"Executed player {exec_pid} is not alive on day {event.day}."
                )
            alive_exec = frozenset(alive_morning - {exec_pid})
            alive_exec_by_day[event.day] = alive_exec
            executed_by_day[event.day] = exec_pid

            if event.night_outcome is not None:
                night_outcome_by_day[event.day] = event.night_outcome
                attacked = event.night_outcome.attacked_player
                if attacked is not None:
                    attacked_pid = _validate_pid(
                        attacked, f"day {event.day} night_outcome.attacked_player"
                    )
                    if attacked_pid not in alive_exec:
                        raise InvalidInputError(
                            f"Attacked player {attacked_pid} is not alive at night {event.day}."
                        )
                    alive_morning = set(alive_exec - {attacked_pid})
                else:
                    alive_morning = set(alive_exec)

    return (
        alive_exec_by_day,
        executed_by_day,
        night_outcome_by_day,
        public_seer_by_night,
        public_medium_by_day,
    )


def _validate_perspective(
    perspective: PerspectiveContext,
    initial_seer_map: dict[int, tuple[int, Color]],
    alive_exec_by_day: dict[int, frozenset[int]],
    executed_by_day: dict[int, int],
    night_outcome_by_day: dict[int, NightOutcome],
    public_seer_by_night: dict[int, dict[int, tuple[int, Color]]],
    public_medium_by_day: dict[int, dict[int, tuple[int, Color]]],
) -> None:
    if not isinstance(perspective.perspective, PerspectiveType):
        raise InvalidInputError(f"Invalid perspective type: {perspective.perspective!r}.")

    ptype = perspective.perspective

    if ptype is PerspectiveType.GOD:
        if perspective.self_player is not None:
            raise InvalidInputError("GOD perspective must not set self_player.")
        if perspective.partner_wolf is not None:
            raise InvalidInputError("GOD perspective must not set partner_wolf.")
        if (
            perspective.private_seer_results
            or perspective.private_medium_results
            or perspective.guard_targets
            or perspective.attack_targets
        ):
            raise InvalidInputError("GOD perspective must not include private information dicts.")
        return

    self_pid = _validate_pid(perspective.self_player, "perspective.self_player")

    if ptype is not PerspectiveType.WEREWOLF:
        if perspective.partner_wolf is not None:
            raise InvalidInputError(f"partner_wolf is only valid for WEREWOLF perspective, got {ptype.value}.")
        if perspective.attack_targets:
            raise InvalidInputError(f"attack_targets is only valid for WEREWOLF perspective, got {ptype.value}.")
    if ptype is not PerspectiveType.BODYGUARD and perspective.guard_targets:
        raise InvalidInputError(f"guard_targets is only valid for BODYGUARD perspective, got {ptype.value}.")
    if ptype is not PerspectiveType.TRUE_SEER and perspective.private_seer_results:
        raise InvalidInputError(
            f"private_seer_results is only valid for TRUE_SEER perspective, got {ptype.value}."
        )
    if ptype is not PerspectiveType.TRUE_MEDIUM and perspective.private_medium_results:
        raise InvalidInputError(
            f"private_medium_results is only valid for TRUE_MEDIUM perspective, got {ptype.value}."
        )

    if ptype is PerspectiveType.WEREWOLF:
        partner_pid = _validate_pid(perspective.partner_wolf, "perspective.partner_wolf")
        if partner_pid == self_pid:
            raise InvalidInputError("partner_wolf must differ from self_player.")
        wolf_team = {self_pid, partner_pid}

        for raw_day, raw_target in perspective.attack_targets.items():
            day = _validate_day_key(raw_day, "perspective.attack_targets")
            if day not in night_outcome_by_day:
                raise InvalidInputError(
                    f"attack_targets contains non-existent night {day}."
                )
            target = _validate_pid(raw_target, f"perspective.attack_targets[{day}]")
            if target not in alive_exec_by_day[day]:
                raise InvalidInputError(
                    f"attack_targets[{day}]={target} is not alive at night {day}."
                )
            if target in wolf_team:
                raise InvalidInputError(
                    f"Werewolves cannot attack themselves or partner wolf (target={target}, night={day})."
                )

        for day, outcome in night_outcome_by_day.items():
            if outcome.attacked_player is None:
                if day not in perspective.attack_targets:
                    raise InvalidInputError(
                        f"WEREWOLF perspective requires attack_targets[{day}] on GJ night {day}."
                    )
            else:
                if day in perspective.attack_targets:
                    if perspective.attack_targets[day] != outcome.attacked_player:
                        raise InvalidInputError(
                            f"attack_targets[{day}]={perspective.attack_targets[day]} does not match "
                            f"night_outcome.attacked_player={outcome.attacked_player}."
                        )
                elif outcome.attacked_player in wolf_team:
                    raise InvalidInputError(
                        f"Werewolves cannot attack themselves or partner wolf "
                        f"(attacked_player={outcome.attacked_player}, night={day})."
                    )

    elif ptype is PerspectiveType.BODYGUARD:
        for raw_day, raw_target in perspective.guard_targets.items():
            day = _validate_day_key(raw_day, "perspective.guard_targets")
            if day not in night_outcome_by_day:
                raise InvalidInputError(
                    f"guard_targets contains non-existent night {day}."
                )
            _validate_pid(raw_target, f"perspective.guard_targets[{day}]")

        for day in night_outcome_by_day:
            alive_exec = alive_exec_by_day[day]
            if self_pid in alive_exec:
                if day not in perspective.guard_targets:
                    raise InvalidInputError(
                        f"BODYGUARD perspective requires guard_targets[{day}] when alive at night {day}."
                    )
                target = perspective.guard_targets[day]
                if target not in alive_exec:
                    raise InvalidInputError(
                        f"guard_targets[{day}]={target} is not alive at night {day}."
                    )
                if target == self_pid:
                    raise InvalidInputError(
                        f"Bodyguard cannot guard self (self_player={self_pid}, night={day})."
                    )
            else:
                if day in perspective.guard_targets:
                    raise InvalidInputError(
                        f"Dead bodyguard cannot specify guard_targets[{day}] on night {day}."
                    )

    elif ptype is PerspectiveType.TRUE_SEER:
        validated_private: dict[int, tuple[int, Color]] = {}
        for raw_day, result in perspective.private_seer_results.items():
            day = _validate_day_key(raw_day, "perspective.private_seer_results")
            if not isinstance(result, tuple) or len(result) != 2:
                raise InvalidInputError(
                    f"private_seer_results[{day}] must be a (target, color) tuple."
                )
            target = _validate_pid(result[0], f"private_seer_results[{day}].target")
            color = _validate_color(result[1], f"private_seer_results[{day}].color")

            if day == 1:
                if target == self_pid:
                    raise InvalidInputError("True seer cannot divine self on night 1.")
                if color is not Color.WHITE:
                    raise InvalidInputError("True seer night 1 private result must be WHITE.")
                if self_pid in initial_seer_map and initial_seer_map[self_pid] != (target, color):
                    raise InvalidInputError(
                        f"private_seer_results[1]={(target, color)} conflicts with "
                        f"initial_co claim {initial_seer_map[self_pid]}."
                    )
            else:
                if day not in night_outcome_by_day or self_pid not in alive_exec_by_day[day]:
                    raise InvalidInputError(
                        f"private_seer_results contains invalid night {day} for seer {self_pid}."
                    )
                if target not in alive_exec_by_day[day]:
                    raise InvalidInputError(
                        f"private_seer_results[{day}] target {target} is not alive at night {day}."
                    )
                if target == self_pid:
                    raise InvalidInputError(
                        f"True seer {self_pid} cannot divine self on night {day}."
                    )
                pub_map = public_seer_by_night.get(day, {})
                if self_pid in pub_map and pub_map[self_pid] != (target, color):
                    raise InvalidInputError(
                        f"private_seer_results[{day}]={(target, color)} conflicts with "
                        f"public report {pub_map[self_pid]}."
                    )

            validated_private[day] = (target, color)

        # 公開・非公開を統合して、過去の夜と占い対象が重複していないことを検証する
        combined_targets: dict[int, int] = {}
        if self_pid in initial_seer_map:
            combined_targets[1] = initial_seer_map[self_pid][0]
        for night_day, pub_map in public_seer_by_night.items():
            if self_pid in pub_map:
                combined_targets[night_day] = pub_map[self_pid][0]
        for night_day, (target, _) in validated_private.items():
            combined_targets[night_day] = target

        seen_targets: set[int] = set()
        for night_day in sorted(combined_targets):
            target = combined_targets[night_day]
            if target in seen_targets:
                raise InvalidInputError(
                    f"True seer {self_pid} divined target {target} more than once (night {night_day})."
                )
            seen_targets.add(target)

    elif ptype is PerspectiveType.TRUE_MEDIUM:
        for raw_day, result in perspective.private_medium_results.items():
            day = _validate_day_key(raw_day, "perspective.private_medium_results")
            if not isinstance(result, tuple) or len(result) != 2:
                raise InvalidInputError(
                    f"private_medium_results[{day}] must be a (target, color) tuple."
                )
            target = _validate_pid(result[0], f"private_medium_results[{day}].target")
            color = _validate_color(result[1], f"private_medium_results[{day}].color")

            if day not in alive_exec_by_day or self_pid not in alive_exec_by_day[day]:
                raise InvalidInputError(
                    f"private_medium_results contains invalid day {day} for medium {self_pid}."
                )
            if target != executed_by_day[day]:
                raise InvalidInputError(
                    f"private_medium_results[{day}] target {target} must match "
                    f"day {day} executed player {executed_by_day[day]}."
                )
            pub_map = public_medium_by_day.get(day, {})
            if self_pid in pub_map and pub_map[self_pid] != (target, color):
                raise InvalidInputError(
                    f"private_medium_results[{day}]={(target, color)} conflicts with "
                    f"public report {pub_map[self_pid]}."
                )


def validate_game_state(game: GameStateInput) -> Formation:
    """GameStateInput 全体の整合性を検証し、判定された Formation を返す。"""
    formation, seer_cos, medium_cos, seer_history, initial_seer_map = _validate_initial_co(
        game.initial_co
    )
    (
        alive_exec_by_day,
        executed_by_day,
        night_outcome_by_day,
        public_seer_by_night,
        public_medium_by_day,
    ) = _validate_days(game.days, seer_cos, medium_cos, seer_history)
    _validate_perspective(
        perspective=game.perspective,
        initial_seer_map=initial_seer_map,
        alive_exec_by_day=alive_exec_by_day,
        executed_by_day=executed_by_day,
        night_outcome_by_day=night_outcome_by_day,
        public_seer_by_night=public_seer_by_night,
        public_medium_by_day=public_medium_by_day,
    )
    return formation
