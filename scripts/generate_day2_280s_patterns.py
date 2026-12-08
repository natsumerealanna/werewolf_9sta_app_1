from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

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
    formation_mask,
    get_state_space,
    player_label,
    run_inference,
)

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "day2_280s_all_patterns.md"
VERIFY_TOL: float = 1e-12


@dataclass(frozen=True)
class FormationConfig:
    formation: Formation
    seer_cos: tuple[int, ...]
    medium_cos: tuple[int, ...]
    grays: tuple[int, ...]
    base_state_count: int


FORMATION_CONFIGS: tuple[FormationConfig, ...] = (
    FormationConfig(
        formation=Formation.F1_1,
        seer_cos=(0,),
        medium_cos=(1,),
        grays=(2, 3, 4, 5, 6, 7, 8),
        base_state_count=420,
    ),
    FormationConfig(
        formation=Formation.F2_1,
        seer_cos=(0, 1),
        medium_cos=(2,),
        grays=(3, 4, 5, 6, 7, 8),
        base_state_count=120,
    ),
    FormationConfig(
        formation=Formation.F2_2,
        seer_cos=(0, 1),
        medium_cos=(2, 3),
        grays=(4, 5, 6, 7, 8),
        base_state_count=80,
    ),
    FormationConfig(
        formation=Formation.F3_1,
        seer_cos=(0, 1, 2),
        medium_cos=(3,),
        grays=(4, 5, 6, 7, 8),
        base_state_count=120,
    ),
)

FORMATION_CONFIG_MAP: dict[Formation, FormationConfig] = {
    cfg.formation: cfg for cfg in FORMATION_CONFIGS
}


@dataclass(frozen=True)
class PatternEvaluation:
    pattern_id: str
    formation: Formation
    targets: tuple[int, ...]
    orbit_size: int
    label: str
    subgroup: str
    benchmark_tag: str
    valid_state_count: int
    role_probs: dict[int, dict[Role, Fraction]]
    co_probs: dict[tuple[tuple[int, Role], ...], Fraction]
    pair_probs: dict[tuple[int, int], Fraction]
    seer_ratio_str: str
    gray_wolf_probs: dict[int, Fraction | None]  # keys: 1, 2, 3, 0 (0=未接触完全グレー)


def canonicalize_targets(
    targets: tuple[int, ...],
    cfg: FormationConfig,
) -> tuple[int, ...]:
    """対称群 S_{|S|} × S_{|M|} × S_{|G|} のもとで辞書順最小の代表タプルを返す。"""
    k = len(cfg.seer_cos)
    seer_set = set(cfg.seer_cos)
    medium_set = set(cfg.medium_cos)
    gray_set = set(cfg.grays)

    best: tuple[int, ...] | None = None
    for perm in itertools.permutations(cfg.seer_cos):
        # perm[new_idx] = old_seer_id -> inverse map: old_seer_id -> new_seer_id
        seer_map = {old_s: cfg.seer_cos[new_i] for new_i, old_s in enumerate(perm)}
        medium_map: dict[int, int] = {}
        gray_map: dict[int, int] = {}
        next_m_idx = 0
        next_g_idx = 0

        candidate: list[int] = []
        for new_i in range(k):
            old_s = perm[new_i]
            old_pos = cfg.seer_cos.index(old_s)
            t = targets[old_pos]
            if t in seer_set:
                mapped_t = seer_map[t]
            elif t in medium_set:
                if t not in medium_map:
                    medium_map[t] = cfg.medium_cos[next_m_idx]
                    next_m_idx += 1
                mapped_t = medium_map[t]
            elif t in gray_set:
                if t not in gray_map:
                    gray_map[t] = cfg.grays[next_g_idx]
                    next_g_idx += 1
                mapped_t = gray_map[t]
            else:
                raise ValueError(f"Unexpected target {t}")
            candidate.append(mapped_t)

        cand_tuple = tuple(candidate)
        if best is None or cand_tuple < best:
            best = cand_tuple

    assert best is not None
    return best


def enumerate_canonical_orbits(cfg: FormationConfig) -> dict[tuple[int, ...], int]:
    """全 8^{|S|} 通りの初日白先配置を厳密列挙し、代表タプル -> 軌道サイズ の辞書を返す。"""
    target_choices = [
        [p for p in range(PLAYER_COUNT) if p != s] for s in cfg.seer_cos
    ]
    orbits: dict[tuple[int, ...], int] = {}
    for raw_targets in itertools.product(*target_choices):
        canon = canonicalize_targets(raw_targets, cfg)
        orbits[canon] = orbits.get(canon, 0) + 1
    return dict(sorted(orbits.items()))


def _exact_fraction_inference(
    cfg: FormationConfig,
    targets: tuple[int, ...],
) -> tuple[
    int,
    dict[int, dict[Role, Fraction]],
    dict[tuple[tuple[int, Role], ...], Fraction],
    dict[tuple[int, int], Fraction],
    dict[int, Fraction],
]:
    """fractions.Fraction による独立した厳密有理数集計（全30,240通り走査）。"""
    space = get_state_space()
    initial_co = InitialCO(
        seer_claims=tuple(
            InitialSeerClaim(actor=s, target=t, color=Color.WHITE)
            for s, t in zip(cfg.seer_cos, targets, strict=True)
        ),
        medium_cos=cfg.medium_cos,
    )
    f_mask = formation_mask(space, initial_co, cfg.formation)

    role_num: dict[int, dict[Role, Fraction]] = {
        pid: {role: Fraction(0, 1) for role in Role} for pid in range(PLAYER_COUNT)
    }
    co_players = tuple(sorted(cfg.seer_cos + cfg.medium_cos))
    co_num: dict[tuple[tuple[int, Role], ...], Fraction] = {}
    pair_num: dict[tuple[int, int], Fraction] = {}
    seer_true_weights: dict[int, Fraction] = {s: Fraction(0, 1) for s in cfg.seer_cos}

    total_z = Fraction(0, 1)
    valid_count = 0
    assignments = space.assignments
    wolf_pairs = space.wolf_pairs

    for idx in range(len(assignments)):
        if not f_mask[idx]:
            continue
        w = Fraction(1, 1)
        for s, t in zip(cfg.seer_cos, targets, strict=True):
            if int(assignments[idx, s]) == int(Role.SEER):
                if int(assignments[idx, t]) == int(Role.WEREWOLF):
                    w = Fraction(0, 1)
                    break
                w *= Fraction(1, 6)
            else:
                w *= Fraction(1, 8)

        if w == 0:
            continue

        valid_count += 1
        total_z += w

        true_seer = int(space.seer_idx[idx])
        seer_true_weights[true_seer] += w

        for pid in range(PLAYER_COUNT):
            r = Role(int(assignments[idx, pid]))
            role_num[pid][r] += w

        co_key = tuple((pid, Role(int(assignments[idx, pid]))) for pid in co_players)
        co_num[co_key] = co_num.get(co_key, Fraction(0, 1)) + w

        pair_key = (int(wolf_pairs[idx, 0]), int(wolf_pairs[idx, 1]))
        pair_num[pair_key] = pair_num.get(pair_key, Fraction(0, 1)) + w

    assert total_z > 0
    role_probs = {
        pid: {role: val / total_z for role, val in rmap.items()}
        for pid, rmap in role_num.items()
    }
    co_probs = {k: v / total_z for k, v in co_num.items() if v > 0}
    pair_probs = {k: v / total_z for k, v in pair_num.items() if v > 0}

    return valid_count, role_probs, co_probs, pair_probs, seer_true_weights


def _format_seer_ratio(cfg: FormationConfig, seer_weights: dict[int, Fraction]) -> str:
    """各占いCOが真になる重みの最簡整数比文字列を生成する。"""
    if len(cfg.seer_cos) == 1:
        return f"{player_label(cfg.seer_cos[0])}真確定 (1)"

    denoms = [seer_weights[s].denominator for s in cfg.seer_cos]
    lcm_d = math.lcm(*denoms)
    ints = [int(seer_weights[s] * lcm_d) for s in cfg.seer_cos]
    g = math.gcd(*ints)
    reduced = [x // g for x in ints]
    ratio = ":".join(str(x) for x in reduced)
    labels = ":".join(f"{player_label(s)}真" for s in cfg.seer_cos)
    return f"{labels} = {ratio}"


def _classify_pattern(
    cfg: FormationConfig,
    targets: tuple[int, ...],
) -> tuple[str, str, str]:
    """(日本語パターン名, サブグループ名, ベンチマークタグ) を構造から自動生成する。"""
    seer_set = set(cfg.seer_cos)
    medium_set = set(cfg.medium_cos)
    gray_set = set(cfg.grays)

    n_counter = sum(1 for t in targets if t in seer_set)
    n_med = sum(1 for t in targets if t in medium_set)
    n_gray = sum(1 for t in targets if t in gray_set)
    gray_counts = sorted(Counter(t for t in targets if t in gray_set).values(), reverse=True)
    med_counts = sorted(Counter(t for t in targets if t in medium_set).values(), reverse=True)

    # 1-1
    if cfg.formation is Formation.F1_1:
        if n_med == 1:
            return "霊能白", "全パターン", ""
        return "グレー白", "全パターン", ""

    # 2-1
    if cfg.formation is Formation.F2_1:
        if n_counter == 2:
            return "相互対抗白", "全パターン", ""
        if n_counter == 1 and n_med == 1:
            return "片方対抗白・片方霊能白", "全パターン", ""
        if n_counter == 1 and n_gray == 1:
            return "片方対抗白・片方グレー白", "全パターン", ""
        if n_med == 2:
            return "両霊能白被り", "全パターン", ""
        if n_med == 1 and n_gray == 1:
            return "片方霊能白・片方グレー白", "全パターン", "★BM1"
        if gray_counts == [2]:
            return "同グレー白被り", "全パターン", ""
        return "両別グレー白", "全パターン", ""

    # 2-2
    if cfg.formation is Formation.F2_2:
        if n_counter == 2:
            return "相互対抗白", "全パターン", ""
        if n_counter == 1 and n_med == 1:
            return "片方対抗白・片方霊能白", "全パターン", ""
        if n_counter == 1 and n_gray == 1:
            return "片方対抗白・片方グレー白", "全パターン", ""
        if med_counts == [2]:
            return "同霊能白被り", "全パターン", ""
        if med_counts == [1, 1]:
            return "両別霊能白", "全パターン", ""
        if n_med == 1 and n_gray == 1:
            return "片方霊能白・片方グレー白", "全パターン", ""
        if gray_counts == [2]:
            return "同グレー白被り", "全パターン", ""
        return "両別グレー白", "全パターン", ""

    # 3-1: 対抗白の本数で3グループ分類 + グラフ構造で精密命名
    if n_counter == 0:
        subgroup = "① 対抗白なし（霊能・グレー白のみ）"
        if n_med == 3:
            return "3霊能白被り", subgroup, ""
        if n_med == 2 and n_gray == 1:
            return "霊能白被り2＋グレー白1", subgroup, ""
        if n_med == 1 and gray_counts == [2]:
            return "霊能白1＋同グレー白被り2", subgroup, "★BM2"
        if n_med == 1 and gray_counts == [1, 1]:
            return "霊能白1＋別グレー白2", subgroup, ""
        if gray_counts == [3]:
            return "同グレー3白被り", subgroup, ""
        if gray_counts == [2, 1]:
            return "同グレー2白被り＋別グレー白1", subgroup, ""
        return "3別グレー白", subgroup, ""

    if n_counter == 1:
        subgroup = "② 対抗白1本"
        # 対抗白の矢印: u -> v (u, v in S) に対して、被白者 v と残り第3者 w の白先を区別する
        u, v = next((s, t) for s, t in zip(cfg.seer_cos, targets, strict=True) if t in seer_set)
        w = next(s for s in cfg.seer_cos if s != u and s != v)
        t_v = targets[cfg.seer_cos.index(v)]
        t_w = targets[cfg.seer_cos.index(w)]

        if n_med == 2:
            return "対抗白1＋霊能白被り2", subgroup, ""
        if n_med == 1 and n_gray == 1:
            if t_v in medium_set:
                return "対抗白1（被白者が霊能白）＋他グレー白1", subgroup, ""
            return "対抗白1（被白者がグレー白）＋他霊能白1", subgroup, ""
        # n_gray == 2
        if t_v == t_w:
            return "対抗白1＋同グレー2白被り", subgroup, ""
        return "対抗白1＋別グレー白2", subgroup, ""

    # n_counter >= 2
    subgroup = "③ 対抗白2本以上"
    counter_edges = [
        (s, t) for s, t in zip(cfg.seer_cos, targets, strict=True) if t in seer_set
    ]
    if n_counter == 2:
        # 対抗白2本の有向グラフ構造を分類:
        # (a) 相互白 u <-> v（第3者 w が霊能またはグレー白）
        # (b) 連鎖 u -> v -> w（w が霊能またはグレー白）
        # (c) 集中 u -> w, v -> w（被2白者 w が霊能またはグレー白）
        edge_set = set(counter_edges)
        non_counter_target = next(t for t in targets if t not in seer_set)
        tail_desc = "霊能白1" if non_counter_target in medium_set else "グレー白1"

        has_mutual = any((v, u) in edge_set for u, v in counter_edges)
        in_deg = Counter(v for _, v in counter_edges)
        if has_mutual:
            return f"対抗相互白＋他{tail_desc}", subgroup, ""
        if max(in_deg.values()) == 2:
            return f"対抗2集中白（被2白者が{tail_desc}）", subgroup, ""
        return f"対抗2連鎖白（終端が{tail_desc}）", subgroup, ""

    # n_counter == 3（全員対抗白）
    edge_set = set(counter_edges)
    has_mutual = any((v, u) in edge_set for u, v in counter_edges)
    if has_mutual:
        return "対抗3本（相互白＋片側合流）", subgroup, ""
    return "対抗3本（三すくみ循環白）", subgroup, ""


def evaluate_all_patterns() -> dict[Formation, list[PatternEvaluation]]:
    """全4陣形の全代表パターンを列挙し、run_inference と Fraction の二重検算を実施する。"""
    results: dict[Formation, list[PatternEvaluation]] = {}

    for cfg in FORMATION_CONFIGS:
        orbits = enumerate_canonical_orbits(cfg)
        assert sum(orbits.values()) == (PLAYER_COUNT - 1) ** len(cfg.seer_cos)

        # サブグループ順 → 辞書順で安定ソート
        raw_items: list[tuple[tuple[int, ...], int, str, str, str]] = []
        for targets, orbit_size in orbits.items():
            label, subgroup, bm_tag = _classify_pattern(cfg, targets)
            raw_items.append((targets, orbit_size, label, subgroup, bm_tag))

        subgroup_order = {
            "全パターン": 0,
            "① 対抗白なし（霊能・グレー白のみ）": 1,
            "② 対抗白1本": 2,
            "③ 対抗白2本以上": 3,
        }
        raw_items.sort(key=lambda item: (subgroup_order[item[3]], item[0]))

        evals: list[PatternEvaluation] = []
        prefix = cfg.formation.value.replace("-", "_")
        for idx, (targets, orbit_size, label, subgroup, bm_tag) in enumerate(raw_items, start=1):
            pattern_id = f"F{prefix}-{idx:02d}"

            # 1. 第一世代コアエンジン run_inference 実行
            game = GameStateInput(
                initial_co=InitialCO(
                    seer_claims=tuple(
                        InitialSeerClaim(actor=s, target=t, color=Color.WHITE)
                        for s, t in zip(cfg.seer_cos, targets, strict=True)
                    ),
                    medium_cos=cfg.medium_cos,
                ),
                days=(),
                perspective=PerspectiveContext(perspective=PerspectiveType.GOD),
            )
            eng_res = run_inference(game)

            # 2. 独立した Fraction 厳密計算
            valid_count, role_probs, co_probs, pair_probs, seer_weights = (
                _exact_fraction_inference(cfg, targets)
            )

            # 3. 二重検算アサート（全確率 1e-12 以内で完全一致）
            assert eng_res.valid_state_count_pub == valid_count
            assert eng_res.valid_state_count_view == valid_count
            for pid in range(PLAYER_COUNT):
                for role in Role:
                    assert abs(eng_res.role_probabilities[pid][role] - float(role_probs[pid][role])) <= VERIFY_TOL
            assert set(eng_res.co_assignment_probabilities.keys()) == set(co_probs.keys())
            for k, frac in co_probs.items():
                assert abs(eng_res.co_assignment_probabilities[k] - float(frac)) <= VERIFY_TOL
            assert set(eng_res.all_2w_pair_probabilities.keys()) == set(pair_probs.keys())
            for k, frac in pair_probs.items():
                assert abs(eng_res.all_2w_pair_probabilities[k] - float(frac)) <= VERIFY_TOL

            # 4. グレー側・被白数別の1人あたり人狼確率を集計し、同被白数グレーの完全対称性をアサート
            incoming_white = Counter(t for t in targets if t in set(cfg.grays))
            gray_wolf_probs: dict[int, Fraction | None] = {1: None, 2: None, 3: None, 0: None}
            for k_white in (1, 2, 3, 0):
                members = [g for g in cfg.grays if incoming_white.get(g, 0) == k_white]
                if members:
                    first_val = role_probs[members[0]][Role.WEREWOLF]
                    for m in members[1:]:
                        assert role_probs[m][Role.WEREWOLF] == first_val
                    gray_wolf_probs[k_white] = first_val

            evals.append(
                PatternEvaluation(
                    pattern_id=pattern_id,
                    formation=cfg.formation,
                    targets=targets,
                    orbit_size=orbit_size,
                    label=label,
                    subgroup=subgroup,
                    benchmark_tag=bm_tag,
                    valid_state_count=valid_count,
                    role_probs=role_probs,
                    co_probs=co_probs,
                    pair_probs=pair_probs,
                    seer_ratio_str=_format_seer_ratio(cfg, seer_weights),
                    gray_wolf_probs=gray_wolf_probs,
                )
            )

        results[cfg.formation] = evals

    return results


def _fmt_frac(val: Fraction | None) -> str:
    if val is None:
        return "—"
    pct = float(val) * 100.0
    if val.denominator == 1:
        return f"`{val.numerator}` ({pct:.2f}%)"
    return f"`{val.numerator}/{val.denominator}` ({pct:.2f}%)"


def _fmt_frac_compact(val: Fraction) -> str:
    pct = float(val) * 100.0
    if val.denominator == 1:
        return f"`{val.numerator}` ({pct:.2f}%)"
    return f"`{val.numerator}/{val.denominator}` ({pct:.2f}%)"


def _fmt_claims(cfg: FormationConfig, targets: tuple[int, ...]) -> str:
    return ", ".join(
        f"{player_label(s)}→{player_label(t)}"
        for s, t in zip(cfg.seer_cos, targets, strict=True)
    )


def _display_name(ev: PatternEvaluation) -> str:
    if ev.benchmark_tag:
        return f"{ev.label} **{ev.benchmark_tag}**"
    return ev.label


def render_markdown(all_evals: dict[Formation, list[PatternEvaluation]]) -> str:
    lines: list[str] = []

    lines.append("# 9スタ 2日目280秒直後（神視点）全代表パターン厳密確率一覧表")
    lines.append("")
    lines.append(
        "本書は第一世代アプリ（`werewolf_9sta`）の厳密ベイズ推論エンジンと独立した有理数計算（`fractions.Fraction`）の二重検算により、"
        "Week1 対象4陣形（`1-1`, `2-1`, `2-2`, `3-1`）の **2日目280秒直後（`days=()`・神視点）における全置換同型代表パターン** を漏れなく自動生成した厳密一覧である。"
    )
    lines.append("")
    lines.append("> 本ファイルは `uv run python scripts/generate_day2_280s_patterns.py` により決定論的に自動生成されている。")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 1. 前提条件サマリー
    lines.append("## 1. 計算前提・陣形別パターン総数サマリー")
    lines.append("")
    lines.append("- **評価時点**：2日目 280秒直後（一斉CO・初日白公開直後、`days=()`）")
    lines.append("- **観測視点**：神視点（`PerspectiveType.GOD`、公開情報のみ）")
    lines.append("- **行動モデル**：Week1 一様行動モデル（真占い非狼白 `1/6`、真占い狼白 `0`、偽占い白 `1/8`）")
    lines.append("- **同型同一視**：対称群 $S_{|S_{\\text{CO}}|} \\times S_{|M_{\\text{CO}}|} \\times S_{\\text{gray}}$ により、プレイヤー番号の付け替えで一致する白先配置を1つの代表パターンへ集約")
    lines.append("- **グレー人狼確率の厳密対称性**：同一パターン内で被白数 $k \\in \\{0, 1, 2, 3\\}$ が等しいグレープレイヤー同士は、対抗白の有無にかかわらず1人あたり人狼確率が厳密に一致する（全パターンで検証済み）")
    lines.append("")

    lines.append("### 陣形別 代表パターン総数と固定プレイヤー配置")
    lines.append("")
    lines.append("| 陣形 | 占いCO固定 | 霊能CO固定 | グレー固定 | 陣形基本配役数 | 生配置数 $8^{|S|}$ | 代表パターン数 |")
    lines.append("| :---: | --- | --- | --- | ---: | ---: | ---: |")
    total_patterns = 0
    for cfg in FORMATION_CONFIGS:
        evals = all_evals[cfg.formation]
        total_patterns += len(evals)
        s_str = ", ".join(player_label(p) for p in cfg.seer_cos)
        m_str = ", ".join(player_label(p) for p in cfg.medium_cos)
        g_str = f"{player_label(cfg.grays[0])}〜{player_label(cfg.grays[-1])}（{len(cfg.grays)}名）"
        raw_count = (PLAYER_COUNT - 1) ** len(cfg.seer_cos)
        lines.append(
            f"| `{cfg.formation.value}` | {s_str} | {m_str} | {g_str} | "
            f"{cfg.base_state_count} | {raw_count} | **{len(evals)}** |"
        )
    lines.append(f"| **合計** | — | — | — | — | — | **{total_patterns}** |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 2. 陣形別・全代表パターン厳密解一覧表
    lines.append("## 2. 陣形別・全代表パターン厳密解一覧表")
    lines.append("")

    # 2.1 1-1
    cfg_11 = FORMATION_CONFIG_MAP[Formation.F1_1]
    lines.append("### 2.1 `1-1` 陣形（真-真・全2パターン）")
    lines.append("")
    lines.append("- 固定配置：占いCO = `P1`（真確定 `100.00%`）、霊能CO = `P2`（真確定 `100.00%`）、グレー = `P3〜P9`（7名・人狼2名）")
    lines.append("")
    lines.append(
        "| ID | パターン名 | 白先例 | 軌道数 | 有効配役数 | P1真 / P2真 | 1白グレー狼 | 完全グレー狼 | 重み比 |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | --- | --- | --- | --- |")
    for ev in all_evals[Formation.F1_1]:
        lines.append(
            f"| `{ev.pattern_id}` | {_display_name(ev)} | `{_fmt_claims(cfg_11, ev.targets)}` | "
            f"{ev.orbit_size} | {ev.valid_state_count} | "
            f"`1` (100.00%) / `1` (100.00%) | "
            f"{_fmt_frac(ev.gray_wolf_probs[1])} | {_fmt_frac(ev.gray_wolf_probs[0])} | "
            f"`{ev.seer_ratio_str}` |"
        )
    lines.append("")

    # 2.2 2-1
    cfg_21 = FORMATION_CONFIG_MAP[Formation.F2_1]
    lines.append("### 2.2 `2-1` 陣形（真狂-真・全7パターン）")
    lines.append("")
    lines.append("- 固定配置：占いCO = `P1, P2`（真1・狂1）、霊能CO = `P3`（真確定 `100.00%`）、グレー = `P4〜P9`（6名・人狼2名）")
    lines.append("")
    lines.append(
        "| ID | パターン名 | 白先例 | 軌道数 | 有効配役数 | P1真占い | P2真占い | 1白グレー狼 | 2白グレー狼 | 完全グレー狼 | 真占い重み比 |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |")
    for ev in all_evals[Formation.F2_1]:
        lines.append(
            f"| `{ev.pattern_id}` | {_display_name(ev)} | `{_fmt_claims(cfg_21, ev.targets)}` | "
            f"{ev.orbit_size} | {ev.valid_state_count} | "
            f"{_fmt_frac(ev.role_probs[0][Role.SEER])} | {_fmt_frac(ev.role_probs[1][Role.SEER])} | "
            f"{_fmt_frac(ev.gray_wolf_probs[1])} | {_fmt_frac(ev.gray_wolf_probs[2])} | "
            f"{_fmt_frac(ev.gray_wolf_probs[0])} | `{ev.seer_ratio_str}` |"
        )
    lines.append("")

    # 2.3 2-2
    cfg_22 = FORMATION_CONFIG_MAP[Formation.F2_2]
    lines.append("### 2.3 `2-2` 陣形（真狂-真狼・全8パターン）")
    lines.append("")
    lines.append("- 固定配置：占いCO = `P1, P2`（真1・狂1）、霊能CO = `P3, P4`（真1・狼1）、グレー = `P5〜P9`（5名・人狼1名）")
    lines.append("- 注：`P3` 真霊能確率は `P4` 人狼確率と一致し、`P4` 真霊能確率は `P3` 人狼確率と一致する。")
    lines.append("")
    lines.append(
        "| ID | パターン名 | 白先例 | 軌道数 | 有効配役数 | P1真占い | P2真占い | P3真霊(=P4狼) | P4真霊(=P3狼) | 1白グレー狼 | 2白グレー狼 | 完全グレー狼 | 真占い重み比 |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- |")
    for ev in all_evals[Formation.F2_2]:
        lines.append(
            f"| `{ev.pattern_id}` | {_display_name(ev)} | `{_fmt_claims(cfg_22, ev.targets)}` | "
            f"{ev.orbit_size} | {ev.valid_state_count} | "
            f"{_fmt_frac(ev.role_probs[0][Role.SEER])} | {_fmt_frac(ev.role_probs[1][Role.SEER])} | "
            f"{_fmt_frac(ev.role_probs[2][Role.MEDIUM])} | {_fmt_frac(ev.role_probs[3][Role.MEDIUM])} | "
            f"{_fmt_frac(ev.gray_wolf_probs[1])} | {_fmt_frac(ev.gray_wolf_probs[2])} | "
            f"{_fmt_frac(ev.gray_wolf_probs[0])} | `{ev.seer_ratio_str}` |"
        )
    lines.append("")

    # 2.4 3-1（サブセクション分け）
    cfg_31 = FORMATION_CONFIG_MAP[Formation.F3_1]
    evals_31 = all_evals[Formation.F3_1]
    lines.append(f"### 2.4 `3-1` 陣形（真狂狼-真・全{len(evals_31)}パターン）")
    lines.append("")
    lines.append("- 固定配置：占いCO = `P1, P2, P3`（真1・狂1・狼1）、霊能CO = `P4`（真確定 `100.00%`）、グレー = `P5〜P9`（5名・人狼1名）")
    lines.append("- 表中の各占いCO列は **真 / 狂 / 狼** の順で厳密既約分数（%）を併記している。")
    lines.append("")

    subgroups_31 = [
        "① 対抗白なし（霊能・グレー白のみ）",
        "② 対抗白1本",
        "③ 対抗白2本以上",
    ]
    for sg in subgroups_31:
        sub_evals = [e for e in evals_31 if e.subgroup == sg]
        lines.append(f"#### {sg}（{len(sub_evals)}パターン）")
        lines.append("")
        lines.append(
            "| ID | パターン名 | 白先例 | 軌道数 | 有効配役数 | P1（真 / 狂 / 狼） | P2（真 / 狂 / 狼） | P3（真 / 狂 / 狼） | 1白G狼 | 2白G狼 | 3白G狼 | 完全G狼 | 真占い重み比 |"
        )
        lines.append(
            "| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        for ev in sub_evals:
            def _seer_triplet(pid: int) -> str:
                rp = ev.role_probs[pid]
                return (
                    f"{_fmt_frac_compact(rp[Role.SEER])} / "
                    f"{_fmt_frac_compact(rp[Role.MADMAN])} / "
                    f"{_fmt_frac_compact(rp[Role.WEREWOLF])}"
                )

            lines.append(
                f"| `{ev.pattern_id}` | {_display_name(ev)} | `{_fmt_claims(cfg_31, ev.targets)}` | "
                f"{ev.orbit_size} | {ev.valid_state_count} | "
                f"{_seer_triplet(0)} | {_seer_triplet(1)} | {_seer_triplet(2)} | "
                f"{_fmt_frac(ev.gray_wolf_probs[1])} | {_fmt_frac(ev.gray_wolf_probs[2])} | "
                f"{_fmt_frac(ev.gray_wolf_probs[3])} | {_fmt_frac(ev.gray_wolf_probs[0])} | "
                f"`{ev.seer_ratio_str}` |"
            )
        lines.append("")

    lines.append("---")
    lines.append("")

    # 3. 陣形別の注目ポイント（データから自動集計）
    lines.append("## 3. 陣形別の注目ポイント（自動集計：極値比較）")
    lines.append("")
    lines.append(
        "| 陣形 | 真占い確率差が最大のパターン | 1人あたり人狼確率が最低の白先グレー | 1人あたり人狼確率が最高の完全グレー |"
    )
    lines.append("| :---: | --- | --- | --- |")

    for cfg in FORMATION_CONFIGS:
        evals = all_evals[cfg.formation]

        # 真占い確率差（max - min）が最大のパターン
        if len(cfg.seer_cos) == 1:
            max_gap_str = "常に真確定（差なし）"
        else:
            def _seer_gap(e: PatternEvaluation) -> Fraction:
                vals = [e.role_probs[s][Role.SEER] for s in cfg.seer_cos]
                return max(vals) - min(vals)

            max_gap = max(_seer_gap(e) for e in evals)
            top_gap_patterns = [e for e in evals if _seer_gap(e) == max_gap]
            names = " / ".join(f"`{e.pattern_id}` {e.label}" for e in top_gap_patterns)
            max_gap_str = f"{names}（最大差 {_fmt_frac(max_gap)}）"

        # 最低人狼確率の白先グレー（k in {1, 2, 3}）
        white_gray_candidates: list[tuple[Fraction, PatternEvaluation, int]] = []
        for e in evals:
            for k in (1, 2, 3):
                v = e.gray_wolf_probs[k]
                if v is not None:
                    white_gray_candidates.append((v, e, k))
        min_w = min(item[0] for item in white_gray_candidates)
        min_items = [item for item in white_gray_candidates if item[0] == min_w]
        min_str = (
            " / ".join(f"`{e.pattern_id}` {e.label}（{k}白グレー）" for _, e, k in min_items)
            + f"：{_fmt_frac(min_w)}"
        )

        # 最高人狼確率の完全グレー（k == 0）
        pure_gray_candidates = [
            (e.gray_wolf_probs[0], e)
            for e in evals
            if e.gray_wolf_probs[0] is not None
        ]
        max_pg = max(item[0] for item in pure_gray_candidates if item[0] is not None)
        max_pg_items = [e for v, e in pure_gray_candidates if v == max_pg]
        max_pg_str = (
            " / ".join(f"`{e.pattern_id}` {e.label}" for e in max_pg_items)
            + f"：{_fmt_frac(max_pg)}"
        )

        lines.append(
            f"| `{cfg.formation.value}` | {max_gap_str} | {min_str} | {max_pg_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    all_evals = evaluate_all_patterns()
    markdown = render_markdown(all_evals)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(markdown, encoding="utf-8")

    summary = ", ".join(
        f"{cfg.formation.value}={len(all_evals[cfg.formation])}"
        for cfg in FORMATION_CONFIGS
    )
    print(f"Generated {OUTPUT_PATH} ({summary})")


if __name__ == "__main__":
    main()
