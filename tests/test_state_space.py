from __future__ import annotations

import numpy as np
import pytest

from werewolf_9sta import (
    PLAYER_COUNT,
    ROLE_COUNTS,
    TOTAL_STATES,
    BoardContradictionError,
    Color,
    DayEvent,
    Formation,
    GameStateInput,
    InitialCO,
    InitialSeerClaim,
    InvalidInputError,
    NightOutcome,
    PerspectiveContext,
    PerspectiveType,
    Role,
    get_state_space,
    parse_player_label,
    player_label,
)


def test_total_state_count_shapes_dtypes_and_cache() -> None:
    space = get_state_space()
    assert space is get_state_space()

    assert space.assignments.shape == (TOTAL_STATES, PLAYER_COUNT)
    assert space.assignments.shape == (30_240, 9)
    assert space.seer_idx.shape == (30_240,)
    assert space.medium_idx.shape == (30_240,)
    assert space.bodyguard_idx.shape == (30_240,)
    assert space.madman_idx.shape == (30_240,)
    assert space.wolf_pairs.shape == (30_240, 2)

    for arr in (
        space.assignments,
        space.seer_idx,
        space.medium_idx,
        space.bodyguard_idx,
        space.madman_idx,
        space.wolf_pairs,
    ):
        assert arr.dtype == np.int8
        assert not arr.flags.writeable


def test_all_assignments_are_unique() -> None:
    space = get_state_space()
    # 各行は 9 要素の int8 (0..5) なので、6進整数キーで厳密かつ高速に一意性を検証する
    powers = (6 ** np.arange(PLAYER_COUNT, dtype=np.int64))
    encoded = space.assignments.astype(np.int64) @ powers
    assert np.unique(encoded).size == 30_240


def test_role_counts_per_assignment() -> None:
    space = get_state_space()
    expected = {
        Role.VILLAGER: 3,
        Role.SEER: 1,
        Role.MEDIUM: 1,
        Role.BODYGUARD: 1,
        Role.WEREWOLF: 2,
        Role.MADMAN: 1,
    }
    assert dict(ROLE_COUNTS) == expected

    for role, count in expected.items():
        per_row_counts = np.sum(space.assignments == int(role), axis=1)
        assert np.all(per_row_counts == count)


def test_auxiliary_arrays_match_assignments() -> None:
    space = get_state_space()
    row_ids = np.arange(TOTAL_STATES)

    # 各補助配列が指すプレイヤーが assignments 上で該当役職と完全一致する
    assert np.all(space.assignments[row_ids, space.seer_idx] == Role.SEER)
    assert np.all(space.assignments[row_ids, space.medium_idx] == Role.MEDIUM)
    assert np.all(space.assignments[row_ids, space.bodyguard_idx] == Role.BODYGUARD)
    assert np.all(space.assignments[row_ids, space.madman_idx] == Role.MADMAN)

    # 人狼ペアは常に昇順 (w0 < w1) かつ assignments 上で人狼である
    assert np.all(space.wolf_pairs[:, 0] < space.wolf_pairs[:, 1])
    assert np.all(space.assignments[row_ids, space.wolf_pairs[:, 0]] == Role.WEREWOLF)
    assert np.all(space.assignments[row_ids, space.wolf_pairs[:, 1]] == Role.WEREWOLF)

    # 逆方向の確認: assignments から抽出した役職位置が補助配列と全行一致する
    assert np.array_equal(np.argmax(space.assignments == Role.SEER, axis=1), space.seer_idx)
    assert np.array_equal(np.argmax(space.assignments == Role.MEDIUM, axis=1), space.medium_idx)
    assert np.array_equal(
        np.argmax(space.assignments == Role.BODYGUARD, axis=1), space.bodyguard_idx
    )
    assert np.array_equal(np.argmax(space.assignments == Role.MADMAN, axis=1), space.madman_idx)

    wolf_rows, wolf_cols = np.where(space.assignments == Role.WEREWOLF)
    assert wolf_rows.size == TOTAL_STATES * 2
    assert np.array_equal(wolf_cols.reshape(TOTAL_STATES, 2), space.wolf_pairs)


def test_player_label_round_trip() -> None:
    expected_pairs = [(i, f"P{i + 1}") for i in range(PLAYER_COUNT)]
    for pid, label in expected_pairs:
        assert player_label(pid) == label
        assert parse_player_label(label) == pid


@pytest.mark.parametrize("bad_pid", [-1, 9, 100, True, False, "0", None, 1.0])
def test_player_label_invalid_raises(bad_pid: object) -> None:
    with pytest.raises(InvalidInputError):
        player_label(bad_pid)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_label",
    ["P0", "P10", "P-1", "p1", "1", "P01", " P1", "P1 ", "P1\n", "", "X1", 1, None],
)
def test_parse_player_label_invalid_raises(bad_label: object) -> None:
    with pytest.raises(InvalidInputError):
        parse_player_label(bad_label)  # type: ignore[arg-type]


def test_models_enums_and_defaults() -> None:
    assert issubclass(InvalidInputError, ValueError)
    assert issubclass(BoardContradictionError, ValueError)
    assert [f.value for f in Formation] == ["1-1", "2-1", "3-1", "2-2"]
    assert len(PerspectiveType) == 7

    claim = InitialSeerClaim(actor=0, target=1)
    assert claim.color is Color.WHITE

    day2 = DayEvent(day=2, executed_player=3, night_outcome=NightOutcome(attacked_player=None))
    assert day2.morning_seer_reports == ()
    assert day2.morning_medium_reports == ()
    assert day2.bodyguard_cos == ()
    assert day2.check_continue_after_execution is True
    assert day2.check_continue_after_night is True

    state_a = GameStateInput(initial_co=InitialCO(seer_claims=(claim,), medium_cos=(2,)))
    state_b = GameStateInput(initial_co=InitialCO(seer_claims=(claim,), medium_cos=(2,)))
    assert state_a.perspective == PerspectiveContext()
    assert state_a.perspective is not state_b.perspective
    assert state_a.perspective.private_seer_results is not state_b.perspective.private_seer_results
