from __future__ import annotations

import json

import numpy as np
import pytest
from test_invariants import TOL, assert_mathematical_invariants

from werewolf_9sta import (
    Color,
    Formation,
    InvalidInputError,
    PerspectiveType,
    Role,
    run_inference,
)
from werewolf_9sta_ui import (
    PRESETS,
    SCHEMA_VERSION,
    DraftDayEvent,
    DraftSeerClaim,
    UIDraftState,
    draft_from_json,
    draft_to_game_state,
    draft_to_json,
    get_preset,
    list_presets,
)


def test_all_eight_presets_match_v1_2_exact_benchmarks() -> None:
    expected_keys = (
        "bm1",
        "bm2",
        "bm3_god",
        "bm3_medium_white",
        "bm3_medium_black",
        "bm3_villager_p6",
        "bm4",
        "bm5",
    )
    assert tuple(p.key for p in list_presets()) == expected_keys
    assert len(PRESETS) == 8

    # BM1
    r1 = run_inference(draft_to_game_state(get_preset("bm1")))
    assert_mathematical_invariants(r1)
    assert r1.formation is Formation.F2_1
    assert r1.valid_state_count_pub == 100
    assert r1.role_probabilities[0][Role.SEER] == pytest.approx(3 / 5, abs=TOL)
    assert r1.role_probabilities[1][Role.SEER] == pytest.approx(2 / 5, abs=TOL)
    assert r1.role_probabilities[3][Role.WEREWOLF] == pytest.approx(1 / 5, abs=TOL)
    for pid in range(4, 9):
        assert r1.role_probabilities[pid][Role.WEREWOLF] == pytest.approx(9 / 25, abs=TOL)

    # BM2
    r2 = run_inference(draft_to_game_state(get_preset("bm2")))
    assert_mathematical_invariants(r2)
    assert r2.formation is Formation.F3_1
    assert r2.valid_state_count_pub == 104
    assert r2.role_probabilities[0][Role.SEER] == pytest.approx(5 / 13, abs=TOL)
    assert r2.role_probabilities[0][Role.MADMAN] == pytest.approx(4 / 13, abs=TOL)
    assert r2.role_probabilities[0][Role.WEREWOLF] == pytest.approx(4 / 13, abs=TOL)
    for pid in (1, 2):
        assert r2.role_probabilities[pid][Role.SEER] == pytest.approx(4 / 13, abs=TOL)
        assert r2.role_probabilities[pid][Role.MADMAN] == pytest.approx(9 / 26, abs=TOL)
        assert r2.role_probabilities[pid][Role.WEREWOLF] == pytest.approx(9 / 26, abs=TOL)
    assert r2.role_probabilities[4][Role.WEREWOLF] == pytest.approx(1 / 13, abs=TOL)
    for pid in range(5, 9):
        assert r2.role_probabilities[pid][Role.WEREWOLF] == pytest.approx(3 / 13, abs=TOL)

    # BM3-a (GOD)
    r3a = run_inference(draft_to_game_state(get_preset("bm3_god")))
    assert_mathematical_invariants(r3a)
    assert r3a.role_probabilities[0][Role.SEER] == pytest.approx(4 / 9, abs=TOL)
    assert r3a.role_probabilities[1][Role.SEER] == pytest.approx(5 / 9, abs=TOL)
    assert r3a.prob_2lw == pytest.approx(49 / 81, abs=TOL)
    assert r3a.prob_1lw == pytest.approx(32 / 81, abs=TOL)
    assert r3a.conditional_alive_2w_pair_probabilities is not None
    assert len(r3a.conditional_alive_2w_pair_probabilities) == 7
    assert r3a.conditional_1lw_probabilities is not None
    for pid in (5, 6, 7, 8):
        assert r3a.conditional_1lw_probabilities[pid] == pytest.approx(1 / 4, abs=TOL)

    # BM3-b (真霊能P3・P5白)
    r3w = run_inference(draft_to_game_state(get_preset("bm3_medium_white")))
    assert_mathematical_invariants(r3w)
    assert r3w.role_probabilities[0][Role.SEER] == pytest.approx(4 / 7, abs=TOL)
    assert r3w.role_probabilities[5][Role.WEREWOLF] == pytest.approx(4 / 7, abs=TOL)
    assert r3w.prob_2lw == pytest.approx(1.0, abs=TOL)
    assert r3w.prob_1lw == pytest.approx(0.0, abs=TOL)

    # BM3-b (真霊能P3・P5黒)
    r3b = run_inference(draft_to_game_state(get_preset("bm3_medium_black")))
    assert_mathematical_invariants(r3b)
    assert r3b.role_probabilities[0][Role.SEER] == pytest.approx(1 / 4, abs=TOL)
    assert r3b.role_probabilities[5][Role.WEREWOLF] == pytest.approx(1 / 4, abs=TOL)
    assert r3b.prob_2lw == pytest.approx(0.0, abs=TOL)
    assert r3b.prob_1lw == pytest.approx(1.0, abs=TOL)

    # BM3-c (市民P6誤爆黒)
    r3c = run_inference(draft_to_game_state(get_preset("bm3_villager_p6")))
    assert_mathematical_invariants(r3c)
    assert r3c.valid_state_count_view == 15
    assert r3c.role_probabilities[0][Role.SEER] == pytest.approx(0.0, abs=TOL)
    assert r3c.role_probabilities[1][Role.SEER] == pytest.approx(1.0, abs=TOL)
    assert r3c.role_probabilities[4][Role.WEREWOLF] == pytest.approx(9 / 16, abs=TOL)
    assert r3c.prob_1lw == pytest.approx(9 / 16, abs=TOL)
    assert r3c.prob_2lw == pytest.approx(7 / 16, abs=TOL)

    # BM4 (GJ)
    r4 = run_inference(draft_to_game_state(get_preset("bm4")))
    assert_mathematical_invariants(r4)
    assert r4.role_probabilities[0][Role.SEER] == pytest.approx(4 / 7, abs=TOL)
    assert r4.role_probabilities[1][Role.SEER] == pytest.approx(3 / 7, abs=TOL)
    assert r4.role_probabilities[3][Role.BODYGUARD] == pytest.approx(2 / 7, abs=TOL)
    assert r4.role_probabilities[5][Role.BODYGUARD] == pytest.approx(1 / 7, abs=TOL)
    for pid in (6, 7, 8):
        assert r4.role_probabilities[pid][Role.BODYGUARD] == pytest.approx(4 / 21, abs=TOL)
    assert r4.role_probabilities[4][Role.BODYGUARD] == pytest.approx(0.0, abs=TOL)

    # BM5 (2-2霊能割れ・v1.2厳密解)
    r5 = run_inference(draft_to_game_state(get_preset("bm5")))
    assert_mathematical_invariants(r5)
    assert r5.formation is Formation.F2_2
    assert r5.role_probabilities[0][Role.SEER] == pytest.approx(133 / 416, abs=TOL)
    assert r5.role_probabilities[1][Role.SEER] == pytest.approx(283 / 416, abs=TOL)
    assert r5.prob_2lw == pytest.approx(133 / 208, abs=TOL)
    assert r5.prob_1lw == pytest.approx(75 / 208, abs=TOL)
    assert set(r5.all_2w_pair_probabilities.keys()) == {(3, 7), (3, 8), (2, 5)}
    assert r5.all_2w_pair_probabilities[(3, 7)] == pytest.approx(133 / 416, abs=TOL)
    assert r5.all_2w_pair_probabilities[(3, 8)] == pytest.approx(133 / 416, abs=TOL)
    assert r5.all_2w_pair_probabilities[(2, 5)] == pytest.approx(75 / 208, abs=TOL)
    assert r5.conditional_alive_2w_pair_probabilities is not None
    assert r5.conditional_alive_2w_pair_probabilities[(3, 7)] == pytest.approx(0.5, abs=TOL)
    assert r5.conditional_alive_2w_pair_probabilities[(3, 8)] == pytest.approx(0.5, abs=TOL)
    assert r5.conditional_1lw_probabilities is not None
    assert r5.conditional_1lw_probabilities[2] == pytest.approx(1.0, abs=TOL)


@pytest.mark.parametrize("preset_info", PRESETS, ids=lambda p: p.key)
def test_all_presets_json_round_trip_exact_match(preset_info) -> None:
    original = get_preset(preset_info.key)
    raw = draft_to_json(original)

    # スキーマバージョンと P1〜P9 可読表記を検証
    parsed_raw = json.loads(raw)
    assert parsed_raw["schema_version"] == SCHEMA_VERSION
    assert parsed_raw["initial_co"]["seer_claims"][0]["actor"] == "P1"

    restored = draft_from_json(raw)
    assert restored == original

    res_orig = run_inference(draft_to_game_state(original))
    res_rest = run_inference(draft_to_game_state(restored))
    assert np.allclose(res_orig.belief_pub, res_rest.belief_pub, atol=1e-12, rtol=0.0)
    assert np.allclose(res_orig.belief_view, res_rest.belief_view, atol=1e-12, rtol=0.0)


def test_json_round_trip_with_bg_cos_and_private_dicts() -> None:
    draft = UIDraftState(
        seer_claims=[DraftSeerClaim(0, 2, Color.WHITE), DraftSeerClaim(1, 3, Color.WHITE)],
        medium_cos=[2],
        days=[
            DraftDayEvent(
                day=2,
                bodyguard_cos=[4],
                executed_player=5,
                check_continue_after_execution=False,
                night_mode="gj",
                attacked_player=None,
                check_continue_after_night=True,
            )
        ],
        perspective=PerspectiveType.WEREWOLF,
        self_player=7,
        partner_wolf=8,
        private_seer_results={1: (2, Color.WHITE)},
        private_medium_results={2: (5, Color.WHITE)},
        guard_targets={2: 2},
        attack_targets={2: 2},
    )
    raw = draft_to_json(draft)
    assert '"P8"' in raw
    assert '"P9"' in raw
    restored = draft_from_json(raw)
    assert restored == draft


@pytest.mark.parametrize(
    "bad_json",
    [
        "{not valid json",
        "[]",
        json.dumps({"schema_version": "2.0", "initial_co": {"seer_claims": [], "medium_cos": []}}),
        json.dumps({"initial_co": {"seer_claims": [], "medium_cos": []}}),
        json.dumps(
            {
                "schema_version": "1.0",
                "initial_co": {
                    "seer_claims": [{"actor": "P0", "target": "P3", "color": "white"}],
                    "medium_cos": ["P3"],
                },
            }
        ),
        json.dumps(
            {
                "schema_version": "1.0",
                "initial_co": {
                    "seer_claims": [{"actor": "P1", "target": "P10", "color": "white"}],
                    "medium_cos": ["P3"],
                },
            }
        ),
        json.dumps(
            {
                "schema_version": "1.0",
                "initial_co": {"seer_claims": [], "medium_cos": []},
                "days": [{"day": 2, "night_mode": "invalid_mode"}],
            }
        ),
        json.dumps(
            {
                "schema_version": "1.0",
                "initial_co": {"seer_claims": [], "medium_cos": []},
                "perspective": {"perspective": "unknown_role"},
            }
        ),
    ],
)
def test_invalid_json_raises_invalid_input_error(bad_json: str) -> None:
    with pytest.raises(InvalidInputError):
        draft_from_json(bad_json)


def test_unknown_preset_key_raises() -> None:
    with pytest.raises(InvalidInputError):
        get_preset("nonexistent_preset")
