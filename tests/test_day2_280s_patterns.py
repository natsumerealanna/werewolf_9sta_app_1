from __future__ import annotations

import importlib.util
import itertools
import sys
from fractions import Fraction
from pathlib import Path

from test_invariants import assert_mathematical_invariants

from werewolf_9sta import (
    PLAYER_COUNT,
    Color,
    Formation,
    GameStateInput,
    InitialCO,
    InitialSeerClaim,
    PerspectiveContext,
    PerspectiveType,
    Role,
    run_inference,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT_DIR / "scripts" / "generate_day2_280s_patterns.py"
DOC_PATH = ROOT_DIR / "docs" / "day2_280s_all_patterns.md"


def _load_generator_module():
    spec = importlib.util.spec_from_file_location("generate_day2_280s_patterns", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


GEN = _load_generator_module()


def test_orbit_counts_and_exhaustive_partition_of_8_power_k() -> None:
    expected_counts = {
        Formation.F1_1: 2,
        Formation.F2_1: 7,
        Formation.F2_2: 8,
        Formation.F3_1: 20,
    }

    for cfg in GEN.FORMATION_CONFIGS:
        orbits = GEN.enumerate_canonical_orbits(cfg)
        assert len(orbits) == expected_counts[cfg.formation]
        assert sum(orbits.values()) == (PLAYER_COUNT - 1) ** len(cfg.seer_cos)

        # 全 8^{|S|} 通りの配置が必ず一意の代表元へ分類され、代表元自体は不動点であること
        for canon in orbits:
            assert GEN.canonicalize_targets(canon, cfg) == canon

    # 3-1 について全 8^3 = 512 通りに対する置換不変性（S_3 × S_1 × S_5 の生成元）を検証
    cfg_31 = GEN.FORMATION_CONFIG_MAP[Formation.F3_1]
    target_choices = [[p for p in range(PLAYER_COUNT) if p != s] for s in cfg_31.seer_cos]
    seen_canons: set[tuple[int, ...]] = set()

    # 置換生成元: 占(0<->1, 1<->2), グレー(4<->5, 4->5->6->7->8->4)
    generators = [
        {0: 1, 1: 0, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8},
        {0: 0, 1: 2, 2: 1, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8},
        {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 4, 6: 6, 7: 7, 8: 8},
        {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 6, 6: 7, 7: 8, 8: 4},
    ]

    count_512 = 0
    for raw in itertools.product(*target_choices):
        count_512 += 1
        c0 = GEN.canonicalize_targets(raw, cfg_31)
        seen_canons.add(c0)
        for gmap in generators:
            inv_s = {gmap[s]: s for s in cfg_31.seer_cos}
            transformed = tuple(gmap[raw[inv_s[s]]] for s in cfg_31.seer_cos)
            assert GEN.canonicalize_targets(transformed, cfg_31) == c0

    assert count_512 == 512
    assert len(seen_canons) == 20


def test_all_37_patterns_match_engine_fraction_and_invariants() -> None:
    all_evals = GEN.evaluate_all_patterns()
    total_patterns = sum(len(v) for v in all_evals.values())
    assert total_patterns == 37

    for cfg in GEN.FORMATION_CONFIGS:
        evals = all_evals[cfg.formation]
        # 同一陣形内で日本語パターン名に重複がないこと
        assert len({e.label for e in evals}) == len(evals)

        for ev in evals:
            game = GameStateInput(
                initial_co=InitialCO(
                    seer_claims=tuple(
                        InitialSeerClaim(actor=s, target=t, color=Color.WHITE)
                        for s, t in zip(cfg.seer_cos, ev.targets, strict=True)
                    ),
                    medium_cos=cfg.medium_cos,
                ),
                days=(),
                perspective=PerspectiveContext(perspective=PerspectiveType.GOD),
            )
            res = run_inference(game)
            assert_mathematical_invariants(res, game_continuing=True)

            assert res.valid_state_count_pub == ev.valid_state_count
            for pid in range(PLAYER_COUNT):
                for role in Role:
                    assert abs(res.role_probabilities[pid][role] - float(ev.role_probs[pid][role])) <= 1e-12
            for k, frac in ev.co_probs.items():
                assert abs(res.co_assignment_probabilities[k] - float(frac)) <= 1e-12
            for k, frac in ev.pair_probs.items():
                assert abs(res.all_2w_pair_probabilities[k] - float(frac)) <= 1e-12


def test_bm1_and_bm2_exact_fractions_present() -> None:
    all_evals = GEN.evaluate_all_patterns()

    # BM1: 2-1 片方霊能白・片方グレー白 (P1->P3, P2->P4)
    bm1_list = [e for e in all_evals[Formation.F2_1] if e.benchmark_tag == "★BM1"]
    assert len(bm1_list) == 1
    bm1 = bm1_list[0]
    assert bm1.valid_state_count == 100
    assert bm1.role_probs[0][Role.SEER] == Fraction(3, 5)
    assert bm1.role_probs[1][Role.SEER] == Fraction(2, 5)
    assert bm1.gray_wolf_probs[1] == Fraction(1, 5)
    assert bm1.gray_wolf_probs[0] == Fraction(9, 25)

    # BM2: 3-1 霊能白1＋同グレー白被り2 (P1->P4, P2->P5, P3->P5)
    bm2_list = [e for e in all_evals[Formation.F3_1] if e.benchmark_tag == "★BM2"]
    assert len(bm2_list) == 1
    bm2 = bm2_list[0]
    assert bm2.valid_state_count == 104
    assert bm2.role_probs[0][Role.SEER] == Fraction(5, 13)
    assert bm2.role_probs[0][Role.MADMAN] == Fraction(4, 13)
    assert bm2.role_probs[0][Role.WEREWOLF] == Fraction(4, 13)
    for pid in (1, 2):
        assert bm2.role_probs[pid][Role.SEER] == Fraction(4, 13)
        assert bm2.role_probs[pid][Role.MADMAN] == Fraction(9, 26)
        assert bm2.role_probs[pid][Role.WEREWOLF] == Fraction(9, 26)
    assert bm2.gray_wolf_probs[2] == Fraction(1, 13)
    assert bm2.gray_wolf_probs[0] == Fraction(3, 13)


def test_generated_markdown_is_up_to_date_and_deterministic() -> None:
    assert DOC_PATH.exists()
    expected_md = GEN.render_markdown(GEN.evaluate_all_patterns())
    actual_md = DOC_PATH.read_text(encoding="utf-8")
    assert actual_md == expected_md
