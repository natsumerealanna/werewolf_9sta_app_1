# Week1 実装仕様書（`werewolf_9sta`）

本ドキュメントは、人狼ジャッジメント 9人スタンダード村（9スタ）厳密確率計算エンジン `werewolf_9sta` の Week1 コア実装（`src/werewolf_9sta/` および `tests/`）に対応する実装仕様書である。Week2（CLI / UI / API 層）および Week3（パラメータ化行動モデル $\theta$ 拡張）の開発インターフェース定義を兼ねる。

---

## 1. プロジェクト構成と実行環境

- **パッケージ名**: `werewolf-9sta`（インポート名：`werewolf_9sta`）
- **バージョン**: `0.1.0`
- **Python**: `>=3.11`（検証環境: CPython 3.14.6）
- **パッケージ管理 / ビルド**: `uv` / `src` レイアウト / `hatchling`
- **依存関係**:
  - 実行依存: `numpy>=1.26`
  - 開発依存（`dependency-groups.dev`）: `pytest>=8.0`

### ディレクトリ構成

```text
jinro_apri_1/
├── pyproject.toml
├── uv.lock
├── .agent/
│   └── rules/
│       └── spec_guardrails.md       # 開発不変ルール7項目
├── docs/
│   ├── week1_implementation_spec.md # 本ドキュメント
│   └── week1_probability_spec_v1.2.md
├── src/
│   └── werewolf_9sta/
│       ├── __init__.py              # 公開APIエクスポート
│       ├── models.py                # 定数・Enum・入出力dataclass・例外
│       ├── state_space.py           # 全30,240通り状態空間生成・キャッシュ
│       ├── validators.py            # 入力整合性検証・陣形判定
│       ├── rules.py                 # 決定論的論理制約 I_rule
│       ├── likelihood.py            # 行動尤度モデル L_act（Protocol + Week1実装）
│       ├── aggregator.py            # 周辺化・2層2wペア集計
│       └── engine.py                # 2系統ベイズ更新エンジン
└── tests/
    ├── test_state_space.py
    ├── test_rules_and_validators.py
    ├── test_engine_smoke.py
    ├── test_invariants.py
    ├── test_benchmarks.py
    └── test_edge_cases.py
```

---

## 2. アーキテクチャとデータフロー

```mermaid
flowchart LR
    Input["GameStateInput"] --> Val["validators.validate_game_state"]
    Val -->|"Formation / InvalidInputError"| Eng["engine.InferenceEngine.evaluate"]
    SS["state_space.get_state_space (30,240 states)"] --> Eng
    Rules["rules (I_rule masks)"] --> Eng
    Like["likelihood.LikelihoodModel (L_act)"] --> Eng
    Eng -->|"w_pub, w_view (normalized) / BoardContradictionError"| Agg["aggregator.aggregate_result"]
    Agg --> Output["InferenceResult"]
```

| モジュール | 主な公開シンボル | 責務 |
| --- | --- | --- |
| `models.py` | `Role`, `Color`, `Formation`, `PerspectiveType`, `GameStateInput`, `InferenceResult`, `InvalidInputError`, `BoardContradictionError`, `player_label`, `parse_player_label` | 型定義・不変データ構造・ラベル変換・例外定義 |
| `state_space.py` | `StateSpace`, `get_state_space` | 全30,240通りの決定論的生成と読み取り専用キャッシュ |
| `validators.py` | `detect_formation`, `validate_game_state` | ルール違反・対象外陣形・時系列矛盾・視点非公開情報矛盾の検出 |
| `rules.py` | `perspective_hand_mask`, `formation_mask`, `day_constraints_mask`, `game_continue_mask` | 全30,240状態に対するベクトル化ブール制約マスク |
| `likelihood.py` | `LikelihoodModel`, `UniformLikelihoodModel`, `compute_valid_colors_pub` | 行動尤度計算と公開盤面基準の自爆回避集合 $R_{\text{valid}}$ 算出 |
| `engine.py` | `InferenceEngine`, `run_inference` | `w_pub` / `w_view` 2系統並走の逐次ベイズ更新とステップ正規化 |
| `aggregator.py` | `aggregate_result` | `belief_view` からの全出力指標・2層2wペア確率の集計 |

---

## 3. データモデル仕様（`models.py`）

すべてのデータモデルは `@dataclass(frozen=True)` で不変オブジェクトとして定義されている。

### 3.1 定数とプレイヤーID規約
- `PLAYER_COUNT: int = 9`（内部表現は `0`〜`8`）
- `TOTAL_STATES: int = 30_240`
- `ROLE_COUNTS: MappingProxyType[Role, int]`：`{VILLAGER: 3, SEER: 1, MEDIUM: 1, BODYGUARD: 1, WEREWOLF: 2, MADMAN: 1}`
- `player_label(pid: int) -> str`：`0`〜`8` を `"P1"`〜`"P9"` に変換。`bool`・非 `int`・範囲外は `InvalidInputError`。
- `parse_player_label(label: str) -> int`：`"P1"`〜`"P9"` の完全一致のみ許容し `0`〜`8` に変換。それ以外は `InvalidInputError`。

### 3.2 Enum
- `Role(IntEnum)`: `VILLAGER=0`, `SEER=1`, `MEDIUM=2`, `BODYGUARD=3`, `WEREWOLF=4`, `MADMAN=5`
- `Color(str, Enum)`: `WHITE="white"`, `BLACK="black"`
- `Formation(str, Enum)`: `F1_1="1-1"`, `F2_1="2-1"`, `F3_1="3-1"`, `F2_2="2-2"`
- `PerspectiveType(str, Enum)`: `GOD="god"`, `VILLAGER="villager"`, `BODYGUARD="bodyguard"`, `TRUE_SEER="true_seer"`, `TRUE_MEDIUM="true_medium"`, `MADMAN="madman"`, `WEREWOLF="werewolf"`

### 3.3 入力データモデル
- `InitialSeerClaim(actor: int, target: int, color: Color = Color.WHITE)`
- `InitialCO(seer_claims: tuple[InitialSeerClaim, ...], medium_cos: tuple[int, ...])`
- `SeerReport(actor: int, target: int, color: Color)`
- `MediumReport(actor: int, target: int, color: Color)`
- `NightOutcome(attacked_player: int | None)`（`None` は GJ）
- `DayEvent`:
  - `day: int`（`2` からの連番）
  - `morning_seer_reports: tuple[SeerReport, ...] = ()`
  - `morning_medium_reports: tuple[MediumReport, ...] = ()`
  - `bodyguard_cos: tuple[int, ...] = ()`
  - `executed_player: int | None = None`（最終日の処刑前評価時は `None`）
  - `check_continue_after_execution: bool = True`
  - `night_outcome: NightOutcome | None = None`（最終日の夜進行前評価時は `None`）
  - `check_continue_after_night: bool = True`
- `PerspectiveContext`:
  - `perspective: PerspectiveType = PerspectiveType.GOD`
  - `self_player: int | None = None`
  - `partner_wolf: int | None = None`
  - `private_seer_results: dict[int, tuple[int, Color]] = field(default_factory=dict)`（`night_day -> (target, color)`）
  - `private_medium_results: dict[int, tuple[int, Color]] = field(default_factory=dict)`（`executed_day -> (executed_player, color)`）
  - `guard_targets: dict[int, int] = field(default_factory=dict)`（`night_day -> target`）
  - `attack_targets: dict[int, int] = field(default_factory=dict)`（`night_day -> target`）
- `GameStateInput`:
  - `initial_co: InitialCO`
  - `days: tuple[DayEvent, ...] = ()`
  - `perspective: PerspectiveContext = field(default_factory=PerspectiveContext)`

### 3.4 出力データモデル（`InferenceResult`）

| フィールド | 型 | 内容 |
| --- | --- | --- |
| `formation` | `Formation` | 判定された陣形 |
| `belief_pub` | `np.ndarray` | 公開盤面の正規化済み事後分布 `(30240,)`, `float64` |
| `belief_view` | `np.ndarray` | 観測者視点の正規化済み事後分布 `(30240,)`, `float64` |
| `valid_state_count_pub` | `int` | `belief_pub > 0.0` の状態数 |
| `valid_state_count_view` | `int` | `belief_view > 0.0` の状態数 |
| `alive_players` | `tuple[int, ...]` | 評価時点の生存者ID（昇順） |
| `executed_players` | `tuple[int, ...]` | 評価時点までの処刑者ID（処刑順） |
| `role_probabilities` | `dict[int, dict[Role, float]]` | 全9名×全6役職の周辺確率 |
| `co_assignment_probabilities` | `dict[tuple[tuple[int, Role], ...], float]` | 昇順 `seer_cos \| medium_cos` の役職割当パターン確率（`> 0` のみ） |
| `prob_2lw` | `float` | 生存者中に人狼2名が残存する確率 |
| `prob_1lw` | `float` | 生存者中に人狼1名が残存する確率 |
| `all_2w_pair_probabilities` | `dict[tuple[int, int], float]` | 正規化ペア `(i, j)` (`i < j`) ごとの全体2w確率（`> 0` のみ、総和 1.0） |
| `conditional_alive_2w_pair_probabilities` | `dict[tuple[int, int], float] \| None` | 未確定盤面時の2LW前提・生者のみ2wペア確率（確定盤面は `None`） |
| `conditional_1lw_probabilities` | `dict[int, float] \| None` | 未確定盤面時の1LW前提・全生存者1LW確率（`0.0` も明示格納。確定盤面は `None`） |

### 3.5 例外クラス
- `InvalidInputError(ValueError)`: 対象外陣形・重複CO・ID範囲外・時系列不整合・視点情報矛盾などの入力エラー。
- `BoardContradictionError(ValueError)`: 更新ステップで `w_pub` または `w_view` の総和 `Z <= 0.0`（または非有限）となった盤面破綻エラー。系統名（`pub` / `view`）とフェーズ名をメッセージに含める。

---

## 4. 状態空間生成仕様（`state_space.py`）

- **直接組み合わせ列挙**：`itertools.combinations(range(9), 2)`（36組、常に `w0 < w1`）それぞれに対し、残り7名から `itertools.permutations(..., 4)`（840順列）で `(SEER, MEDIUM, BODYGUARD, MADMAN)` を割り当て、残り3名を `VILLAGER` とする（`36 * 840 = 30,240` 通り）。
- **保持配列**（すべて `dtype=np.int8`、かつ `setflags(write=False)` で読み取り専用）：
  - `assignments`: `(30240, 9)`
  - `seer_idx`, `medium_idx`, `bodyguard_idx`, `madman_idx`: 各 `(30240,)`
  - `wolf_pairs`: `(30240, 2)`（常に `wolf_pairs[:, 0] < wolf_pairs[:, 1]`）
- **キャッシュ**: `get_state_space() -> StateSpace` を `@functools.lru_cache(maxsize=1)` で提供。

---

## 5. バリデーション仕様（`validators.py`）

`validate_game_state(game: GameStateInput) -> Formation` は以下を順に検証する。

1. **初期CO検証（`_validate_initial_co`, `detect_formation`）**:
   - ID有効性（`0..8`, `bool` 拒否）、`seer_claims` 内・`medium_cos` 内の重複禁止、`S_CO ∩ M_CO = ∅`、Week1対象4陣形のみ許可、全初日主張が `Color.WHITE` かつ `target != actor`。
2. **日次進行検証（`_validate_days`）**:
   - `day` が `2, 3, ..., 1 + len(days)` の連番。途中日は `executed_player`・`night_outcome` 必須、最終日のみ `executed_player=None`（かつ `night_outcome=None`）または `night_outcome=None` を許容。
   - `day == 2` は朝報告が空であること。
   - `day >= 3` の占い報告：`actor in S_CO ∩ alive_morning`、同日重複禁止、`target in A_{d-1}^{exec}`（前夜襲撃死への占い有効）、`target != actor`、自身の過去占い先との重複禁止（他占いの既占い先への重ね占いは有効）。
   - `day >= 3` の霊能報告：`actor in M_CO ∩ alive_morning`、同日重複禁止、`target == executed_by_day[day - 1]`。
   - `bodyguard_cos`：`alive_morning` に属し、`S_CO ∪ M_CO` および累積狩人COと非重複（スライド禁止）。
   - `executed_player in alive_morning`、`attacked_player in A_d^{exec}`。
3. **視点情報検証（`_validate_perspective`）**:
   - `GOD` は `self_player=None`, `partner_wolf=None`, 非公開辞書すべて空。
   - 非 `GOD` は `self_player` 必須かつ他視点専用フィールドの混入禁止。
   - `WEREWOLF`：`partner_wolf != self_player`、GJ夜は `attack_targets[d]` 必須、襲撃死夜は指定時に `attacked_player` と一致、仲間噛み禁止。
   - `BODYGUARD`：生存夜（襲撃死当夜含む）は `guard_targets[d]` 必須かつ自己護衛禁止、死亡後の夜は指定禁止。
   - `TRUE_SEER`：キーは `1` または `self_player in A_d^{exec}` の完了夜 `d >= 2`。公開報告との重複指定は一致時のみ許容（不一致は拒否）。公開・非公開を統合して同一対象への再占いを禁止。
   - `TRUE_MEDIUM`：キーは `self_player in A_d^{exec}` の日 `d >= 2`、`target == executed_by_day[d]`、公開報告との不一致は拒否。

---

## 6. 決定論的論理制約（`rules.py`）

全関数が shape `(30240,)`, `dtype=bool` の NumPy 配列を返す。

- `perspective_hand_mask(space, perspective)`: `w_view` 専用の手札フィルタ（`w_pub` には適用しない）。
- `formation_mask(space, initial_co, formation)`: Week1対象4陣形の役職内訳固定マスク。
- `day_constraints_mask(space, formation, seer_cos, medium_cos, alive_start, cum_bg_cos, executed_player, check_continue_after_execution)`:
  1. 重複CO禁止
  2. 狩人CO役職整合（`1-1` は最大3名かつ `{BODYGUARD, WEREWOLF, MADMAN}`、他3陣形は `{BODYGUARD, WEREWOLF}`）
  3. 狩人対抗義務（`len(cum_bg_cos) > 0` 時、`bg_alive => bg_coed`）
  4. 無CO処刑者の非狩人制約
  5. 処刑直後の継続条件（フラグON時）
- `game_continue_mask(space, alive_players)`: 整数演算 `(W >= 1) & (2 * W < N)`。

---

## 7. 行動尤度モデルと Week3 拡張インターフェース（`likelihood.py`）

### `LikelihoodModel` Protocol
Week3 でパラメータ化モデル（例: `ParameterizedLikelihoodModel(theta)`）を注入できるよう、`InferenceEngine` は以下の Protocol のみに依存する。

```python
class LikelihoodModel(Protocol):
    def initial_white_likelihood(
        self, space: StateSpace, seer_claims: tuple[InitialSeerClaim, ...]
    ) -> np.ndarray: ...

    def night_transition_likelihood(
        self,
        space: StateSpace,
        alive_exec: frozenset[int],
        night_outcome: NightOutcome,
        perspective: PerspectiveType,
        guard_target: int | None = None,
        attack_target: int | None = None,
    ) -> np.ndarray: ...

    def morning_reports_likelihood(
        self,
        space: StateSpace,
        pub_valid_mask: np.ndarray,
        seer_reports: tuple[SeerReport, ...],
        medium_reports: tuple[MediumReport, ...],
    ) -> np.ndarray: ...
```

### Week1 実装（`UniformLikelihoodModel`）
- `initial_white_likelihood`: 真占い非狼 `1/6`・真占い狼 `0.0`・偽占い `1/8` の要素積。
- `night_transition_likelihood`: 一般視点・狩人視点・人狼視点の3専用式（ゼロ除算防止済み。狩人視点で `guard_target=None` 時は `bg_alive` 行を `0.0`、`~bg_alive` 行を `1 / non_wolf` として安全計算）。
- `compute_valid_colors_pub(space, pub_valid_mask, actor, target, is_seer)`: 固定された `pub_valid_mask`（`w_pub > 0`）から `actor` 真配役における `target` の出現色集合 `R_valid` を算出。
- `morning_reports_likelihood`: 渡された `pub_valid_mask` を変更せず全報告の `R_valid` を事前計算してから一括乗算（順序非依存・手札非依存）。

---

## 8. 2系統ベイズ更新エンジンと集計（`engine.py`, `aggregator.py`）

### `InferenceEngine.evaluate(game)` の実行手順
1. `validate_game_state(game)` で入力検証・陣形取得。
2. `w_pub`, `w_view` を長さ `30,240` の `1.0` 配列で初期化。
3. `w_view` のみに `perspective_hand_mask` を適用し、双方をステップ正規化。
4. 2日目280秒：`formation_mask * initial_white_likelihood` を双方へ乗算・正規化。
5. `game.days` を日次ループ：
   - **(a) 朝報告（`day >= 3`）**：固定した `pub_valid_mask = (w_pub > 0.0)` で `morning_reports_likelihood` を算出し双方へ乗算・正規化。
   - **(b) 昼制約**：累積 `cum_bg_cos` を更新し `day_constraints_mask` を双方へ乗算・正規化。`executed_player is None` なら終了。
   - **(c) 夜遷移**：`night_outcome is None` なら `alive_start = alive_exec` として終了。`w_pub` には `GOD` 視点、`w_view` には `game.perspective` 視点の夜遷移尤度と `check_continue_after_night` による継続マスクを乗算・正規化し、`alive_start = alive_next` へ遷移。
6. `aggregate_result(...)` で `InferenceResult` を生成して返却。

### `aggregate_result` の2層判定条件
- 未確定判定定数：`_UNDETERMINED_EPS = 1e-15`
- `prob_2lw > 1e-15 and prob_1lw > 1e-15` のときのみ `conditional_alive_2w_pair_probabilities`（2LW前提再正規化）と `conditional_1lw_probabilities`（全生存者キー・1LW前提再正規化）を算出し、それ以外は `None` とする。

---

## 9. テストスイート構成

実行コマンド：`uv run pytest -v`（全 **79件** パス / 約 1.3s）

| テストファイル | 件数 | 検証内容 |
| --- | ---: | --- |
| `tests/test_state_space.py` | 27 | 30,240件一意性・役職人数・補助配列一致・キャッシュ・ラベル変換 |
| `tests/test_rules_and_validators.py` | 27 | 4陣形・重複CO・占い適格性・全視点入力制約・論理マスク・尤度単体 |
| `tests/test_engine_smoke.py` | 5 | エンジン結合・途中フェーズ停止・2層出力・破綻/不正入力例外 |
| `tests/test_invariants.py` | 2 | 7種の数学的保存則ヘルパー（4陣形・全7視点網羅） |
| `tests/test_benchmarks.py` | 7 | 検算ベンチマーク全5ケース（許容誤差 `1e-9`、BM5はv1.2厳密解） |
| `tests/test_edge_cases.py` | 11 | 6大バグ回帰・順序非依存性・継続フラグON/OFF・事後破綻・既破綻係数1・非公開分離 |

---

## 10. 最小利用例

```python
from werewolf_9sta import (
    Color,
    DayEvent,
    GameStateInput,
    InitialCO,
    InitialSeerClaim,
    NightOutcome,
    PerspectiveContext,
    PerspectiveType,
    Role,
    SeerReport,
    run_inference,
)

game = GameStateInput(
    initial_co=InitialCO(
        seer_claims=(InitialSeerClaim(0, 2), InitialSeerClaim(1, 3)),
        medium_cos=(2,),
    ),
    days=(
        DayEvent(day=2, executed_player=4, night_outcome=NightOutcome(attacked_player=2)),
        DayEvent(
            day=3,
            morning_seer_reports=(
                SeerReport(0, 5, Color.BLACK),
                SeerReport(1, 5, Color.WHITE),
            ),
        ),
    ),
    perspective=PerspectiveContext(perspective=PerspectiveType.GOD),
)

res = run_inference(game)
print(res.role_probabilities[0][Role.SEER])   # 4/9
print(res.prob_2lw, res.prob_1lw)             # 49/81, 32/81
print(res.conditional_alive_2w_pair_probabilities)
```
