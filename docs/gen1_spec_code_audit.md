# ルール定義 × 実装コード突合・差分監査レポート（第一世代総括）

本レポートは、第一世代アプリ（Week1 コアエンジン `src/werewolf_9sta/` + Week2 Streamlit UI `src/werewolf_9sta_ui/` / `app.py`、全134自動テスト通過済み）の **実コード一次情報** に基づき、実装済みのゲーム定義・意図的に割り切った前提・既存リポジトリ内ドキュメントとの突合結果を記録したものである。Gemini Notebook で手元の基礎仕様書・確率仕様書 PDF 群と突き合わせ、改訂版仕様書を作成する際の基準資料として使用することを想定している。

---

## 1. 第一世代アプリが厳密に実装している「9スタのゲーム定義」一覧

### 1.1 村構成・プレイヤーID・配役状態空間（`models.py`, `state_space.py`）
- **総人数・プレイヤー表記**：`PLAYER_COUNT = 9`。内部IDは整数 `0..8`（`bool` 拒否）、外部・UI・JSON表記は `"P1"`〜`"P9"`（`0 <-> "P1"`, ..., `8 <-> "P9"`、完全一致のみ許可）。
- **役職構成（`ROLE_COUNTS`）**：市民（`VILLAGER=0`）3名、占い師（`SEER=1`）1名、霊能者（`MEDIUM=2`）1名、狩人（`BODYGUARD=3`）1名、人狼（`WEREWOLF=4`）2名、狂人（`MADMAN=5`）1名。
- **全配役状態空間（`TOTAL_STATES = 30,240`）**：近似・サンプリングなし。組み合わせ直接列挙 $\binom{9}{2} \times P(7, 4) = 36 \times 840 = 30{,}240$ 通りを `dtype=np.int8`・読み取り専用（`write=False`）で生成し、`@functools.lru_cache(maxsize=1)` でキャッシュする。人狼ペアは常に昇順 `wolf_pairs[:, 0] < wolf_pairs[:, 1]` に正規化される。

### 1.2 対象4陣形と役職内訳固定ルール（`validators.py`, `rules.py`）
2日目280秒の一斉COにおける占いCO集合 $S_{\text{CO}}$・霊能CO集合 $M_{\text{CO}}$（重複禁止：$S_{\text{CO}} \cap M_{\text{CO}} = \emptyset$）の人数により以下の4陣形のみを許可する。

| 陣形 | $|S_{\text{CO}}|$ | $|M_{\text{CO}}|$ | $S_{\text{CO}}$ 内訳固定 | $M_{\text{CO}}$ 内訳固定 | 陣形のみの整合配役数 | 狩人CO許容役職 |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `1-1` | 1 | 1 | 真占い1 | 真霊能1 | 420 | `{狩, 狼, 狂}`（**4狩CO除外**） |
| `2-1` | 2 | 1 | 真占い1・狂人1 | 真霊能1 | 120 | `{狩, 狼}`（狂人不可） |
| `3-1` | 3 | 1 | 真占い1・狂人1・人狼1 | 真霊能1 | 120 | `{狩, 狼}`（狂人不可） |
| `2-2` | 2 | 2 | 真占い1・狂人1 | 真霊能1・人狼1 | 80 | `{狩, 狼}`（狂人不可） |

- **複数役職の重複CO（スライド）禁止**：全陣形で $S_{\text{CO}} \cap M_{\text{CO}} = \emptyset$ かつ $B_d^{\text{cum}} \cap (S_{\text{CO}} \cup M_{\text{CO}}) = \emptyset$。
- **狩人対抗義務（生存条件付き統一制約）**：$|B_d^{\text{cum}}| > 0$ のとき、朝開始時生存者 $A_d^{\text{start}}$ に真狩人が含まれる配役では真狩人が必ず $B_d^{\text{cum}}$ に含まれる。真狩人がすでに死亡（襲撃死またはCO後処刑死）している配役では、生存中の狩人CO者が全員偽物となる盤面を許容する。

### 1.3 時系列フェーズ定義と継続条件（`validators.py`, `rules.py`, `engine.py`）
1. **初期手札フィルタ（`perspective_hand`）**：`w_view` のみに `perspective_hand_mask` を適用（`w_pub` には一切適用しない）。
2. **2日目280秒（`day2_initial_co`）**：陣形マスク $\times$ 初日白尤度。初日占い主張は全CO者について `Color.WHITE` かつ `target != actor` のみ許可。`days = ()` の場合はこの時点で評価終了。
3. **日次ループ（`day = 2, 3, ..., 1 + len(days)` の連番）**：
   - **(a) `day >= 3` 朝報告（`day{d}_morning_reports`）**：`w_pub > 0.0` を固定した公開盤面集合 $\Omega_{d,\text{pre}}^{\text{pub}}$ から全占い・全霊能報告の $R_{\text{valid}}$ を事前算出し、一括乗算（順序非依存・手札非依存）。
   - **(b) 昼フェーズ（`day{d}_daytime`）**：累積狩人CO更新＋昼5制約（重複CO禁止・狩人CO役職整合・狩人対抗義務・無CO処刑者の非狩人制約・処刑直後継続条件）。最終日で `executed_player is None` なら処刑前時点で評価終了。
   - **(c) 夜フェーズ（`day{d}_night`）**：最終日で `night_outcome is None` なら処刑直後時点で評価終了。`w_pub` には `GOD` 視点、`w_view` には `game.perspective` 視点の夜遷移尤度を適用し、翌朝生存者 $A_{d+1}^{\text{start}}$ へ夜後継続条件を適用。
4. **ゲーム継続条件（`game_continue_mask`）**：残存総人数 $N$・残存人狼数 $W$ に対し、整数演算 `(W >= 1) & (2 * W < N)` で $1 \le W < N / 2$ を厳密判定する。処刑直後（`check_continue_after_execution`）と夜終了後（`check_continue_after_night`）を独立フラグで ON/OFF 可能。
5. **ステップ正規化**：全フェーズごとに `w_pub`, `w_view` を個別に総和 $Z$ で除算正規化し、$Z \le 0$ または非有限なら系統（`pub`/`view`）とフェーズ名付きで `BoardContradictionError` を送出する。

### 1.4 役職別の行動ルールと厳密尤度式（`validators.py`, `rules.py`, `likelihood.py`）
- **占い師**：
  - 初日白尤度：真占いの非狼白 `1/6`、真占いの狼白 `0`、偽占い（狂人・人狼）の任意白 `1/8`。
  - 3日目朝以降の公開占い適格条件：報告者は $S_{\text{CO}} \cap A_d^{\text{start}}$（生存者のみ）、対象は前夜開始時生存者 $A_{d-1}^{\text{exec}}$（**前夜襲撃死への占いは同時処理により有効**、前日以前処刑者・前々夜以前襲撃死者は不可）、自分以外、かつ当該占いCO者の既占い先以外。他占いCO者の既占い先への重ね占いは有効。
  - 真占い師視点の非公開占い結果（`private_seer_results`）：キーは `1` または完了夜 `d >= 2`（`self_player in A_d^{exec}`、襲撃死当夜含む）。公開報告と同一夜の重複指定は一致時のみ許容（不一致はエラー）。公開・非公開統合で再占い禁止。
- **霊能者**：
  - 3日目朝以降の公開霊能適格条件：報告者は $M_{\text{CO}} \cap A_d^{\text{start}}$、対象は前日処刑者 `executed_by_day[d - 1]` と一致。
  - 真霊能者視点の非公開霊能結果（`private_medium_results`）：キーは処刑が行われた日 `d >= 2` かつ `self_player in A_d^{exec}`（襲撃死当日含む、処刑直後・夜未進行時点も許可）。
- **狩人**：
  - 無CO処刑者の非狩人制約：`executed_player not in cum_bg_cos` なら `role(executed_player) != BODYGUARD`。
  - 自己護衛不可：生存時の護衛先は自身以外の $N - 1$ 名から一様選択。
  - 真狩人襲撃死当夜は `bg_alive = True` として護衛有効、処刑死後および襲撃死翌夜以降は `bg_alive = False` として護衛なし遷移へ切替。
- **人狼**：
  - 仲間噛み不可：襲撃対象は非狼生存者 $M = N - W$ 名から一様選択。
  - 3視点別夜遷移専用式：
    - 一般視点（`GOD`/`VILLAGER`/`TRUE_SEER`/`TRUE_MEDIUM`/`MADMAN`）：GJ は $\frac{M-1}{M(N-1)}$（`bg_alive & M >= 2`）、$k$ 襲撃死は狩人死亡または $k=\text{狩}$ なら $\frac{1}{M}$、狩人生存かつ $k \neq \text{狩}$ なら $\frac{N-2}{M(N-1)}$。
    - 狩人視点（`BODYGUARD`）：`bg_alive` 時は GJ で護衛先非狼なら $\frac{1}{M}$・$k$ 襲撃死で $k$ 非狼かつ $k \neq g_d$ なら $\frac{1}{M}$、`~bg_alive` 時は GJ `0`・$k$ 非狼襲撃死 $\frac{1}{M}$。
    - 人狼視点（`WEREWOLF`、襲撃先 $a_d$）：GJ は `bg_alive & role(a_d) != 狩` なら $\frac{1}{N-1}$・それ以外は `0`（**自己護衛不可により $a_d$ 非狩人確定**）、$k=a_d$ 襲撃死は `~bg_alive | role(a_d) == 狩` なら `1.0`・`bg_alive & role(a_d) != 狩` なら $\frac{N-2}{N-1}$。
- **偽占い・偽霊能の自爆回避（`compute_valid_colors_pub`, `morning_reports_likelihood`）**：
  - 固定された `w_pub > 0` 上で報告者が真役職である配役群における対象の出現色集合 $R_{\text{valid}}$ を算出し、偽役職の尤度を $|R_{\text{valid}}|=2 \Rightarrow 0.5$、$|R_{\text{valid}}|=1 \Rightarrow (1.0 \text{ if } c \in R_{\text{valid}} \text{ else } 0.0)$、$|R_{\text{valid}}|=0$（既破綻済み）$\Rightarrow 1.0$ とする。事後破綻（朝報告後に昼の狩人CO等で真の目が消滅）は許容される。

---

## 2. 第一世代で「意図的に割り切った前提・対象外にしたルール」チェックリスト

手元の自己認識PDFと第一世代アプリの実装との間でズレが生じやすい項目を網羅した。改訂PDFを作成する際は、各項目について「第一世代（Week1/2）のスコープ」と「第二世代（Week3以降）の拡張予定」を明示的に書き分けることを推奨する。

| # | 項目 | 第一世代の実装挙動 | 改訂PDFで明記すべき表現 | 第二世代（Week3以降）での拡張予定 |
| ---: | --- | --- | --- | --- |
| 1 | **レア陣形（CO数）** | `1-1`, `2-1`, `3-1`, `2-2` 以外（`1-2`, `2-3`, `3-2`, `0-1`, `4-1` 等）は `InvalidInputError` で拒否 | 「第一世代（標準4陣形モード）の対応対象は 1-1 / 2-1 / 3-1 / 2-2 のみ」 | Week3 でレア陣形・CO数開放（`validators.py` / `rules.py` / `board_input.py` 拡張） |
| 2 | **標準4陣形内のレア内訳** | `2-1` は真狂固定（真狼・狼狂は除外）、`3-1` は真狂狼固定（真狼狼は除外）、`2-2` は占(真狂)-霊(真狼)固定（占真狼-霊真狂は除外） | 「第一世代では各陣形の役職内訳を定石パターンに固定している（2-1真狼・3-1真狼狼・2-2占狼霊狂は対象外）」 | Week3 でレア内訳の事前確率重み付き解禁を検討 |
| 3 | **偽占いの初日白先行動モデル** | 偽占い（狂人・人狼）は自分以外の8名から完全一様（`1/8`）。人狼による相方囲い率や対抗・霊能への白出し偏りなし | 「Week1 一様行動モデル（基準モデル）：偽占いの初日白先は自身以外の8名から一様確率 1/8」 | Week3 の `LikelihoodModel` 差し替えで囲い率・CO位置バイアス $\theta$ を導入 |
| 4 | **3日目以降の偽白黒確率** | 公開盤面上で白黒両方が有効（$|R_{\text{valid}}|=2$）なら一様 `1/2`（狂人/人狼による黒出し率差・誤爆回避バイアスなし） | 「$|R_{\text{valid}}|=2$ における偽役職の白/黒選択確率は一様 1/2」 | Week3 で黒出し率・破綻回避強度のパラメータ化 |
| 5 | **夜の襲撃・護衛対象選択** | 襲撃は非狼生存者から一様 $1/(N-W)$、護衛は自身以外の生存者から一様 $1/(N-1)$（役職位置による噛み筋・護衛筋バイアスなし） | 「夜遷移は非狼一様襲撃・自己護衛不可一様護衛を仮定（CO役職への優先襲撃/優先護衛バイアスなし）」 | Week3 で役職別襲撃重み・護衛重みパラメータを導入 |
| 6 | **初日黒出し・初日占いなし（0日目仕様）** | `InitialSeerClaim.color` は `Color.WHITE` 必須（初日黒出しは `InvalidInputError`）。初日ランダム白ありの9スタ前提 | 「9スタ標準設定（初日ランダム白・初日黒なし）を前提とする」 | 別レギュレーション対応時に設定フラグ化 |
| 7 | **スライド（重複CO）・潜伏（0CO）** | 全陣形でスライド禁止（占/霊/狩の重複COはエラー）。真占い・真霊能の2日目280秒潜伏（`0-1`, `1-0`）は対象外 | 「2日目280秒に真占い・真霊能は必ずCOし、役職スライドは禁止」 | Week3 以降で潜伏・スライド拡張を検討 |
| 8 | **無CO処刑者の非狩人制約** | `executed_player not in cum_bg_cos` なら真狩人確率を厳密 `0.0` とする（狩人無CO吊り＝潜伏死は不可） | 「真狩人は処刑対象になった場合必ずCOする（無CO処刑者は非狩人確定）」 | 必要なら制約のソフト化（潜伏吊り確率 $\epsilon$） |
| 9 | **1-1陣形の4狩CO** | `len(cum_bg_cos) > 3` は `rules.py` で全 `False`（`BoardContradictionError`）。市民騙り狩人COは全陣形禁止 | 「市民による偽CO（占い・霊能・狩人）は一切許容せず、1-1の4狩CO（市民混入または全員非村の異常盤面）は除外」 | 原則維持（市民騙りなし） |
| 10 | **投票・発言・突然死・引き分け** | 投票履歴・ライン・発言要素は非入力。突然死（雷死）イベントは未モデル化 | 「本エンジンは公開役職情報（CO・結果・処刑・襲撃/GJ）のみを入力とする純粋論理・確率モデルであり、発言・投票・突然死は対象外」 | Week4 以降で補助特徴量や戦績分析との連携を検討 |
| 11 | **人狼視点GJ時の襲撃先必須** | 人狼視点では GJ 夜の `attack_targets[d]` 指定が必須（未指定は `InvalidInputError`） | 「人狼視点ではGJ発生夜の襲撃先指定を必須とし、自己護衛不可による襲撃先の非狩人確定を厳密適用する」 | 維持（厳密推論の要件） |
| 12 | **未確定盤面の数値閾値** | `prob_2lw > 1e-15 and prob_1lw > 1e-15` のときのみ条件付き2層出力を生成 | 「浮動小数点誤差を除外するため、$P_{\text{2LW}} > 10^{-15} \land P_{\text{1LW}} > 10^{-15}$ を未確定盤面判定閾値とする」 | 維持 |

---

## 3. リポジトリ内ドキュメントと実コードの突合結果

`docs/week1_implementation_spec.md`、`docs/week1_probability_spec_v1.2.md`、`docs/week2_ui_guide.md`、`.agent/rules/spec_guardrails.md` と、実コード（`src/werewolf_9sta/`, `src/werewolf_9sta_ui/`, `app.py`, `tests/`）を全ファイル直接突き合わせた結果を以下に示す。

### 3.1 完全一致を確認した主要項目
- **7つの開発不変ルール**（`.agent/rules/spec_guardrails.md`）：全30,240通り厳密列挙、`w_pub`/`w_view` 2系統分離、朝報告の公開盤面固定同時評価、対象4陣形＆1-1特例、3視点別夜遷移＆自己護衛不可、論理制約＆継続中フラグ、2wペア2層出力のすべてが実コードと 100% 一致。
- **ベンチマーク1〜5（特に v1.2 訂正版 BM5）**：
  - `docs/week1_probability_spec_v1.2.md` 第6章の厳密解（BM5：`P1真=133/416`, `P2真=283/416`, `prob_2lw=133/208`, `prob_1lw=75/208`, 全3組 `{P3,P6}=75/208`, `{P4,P8}=133/416`, `{P4,P9}=133/416`, 2LW前提 `{P4,P8}=1/2, {P4,P9}=1/2`, 1LW前提 `P3=1.0`）は、コア実装・`tests/test_benchmarks.py`・`src/werewolf_9sta_ui/presets.py`・`tests/test_ui_serialization_presets.py`・`tests/test_ui_formatting.py`・`tests/test_ui_step3_dashboard_smoke.py` のすべてで完全一致している。
- **7つの数学的保存則**：`tests/test_invariants.py` で許容誤差 `1e-9` で定義され、BM1〜5・全4陣形・全7視点・実戦ログ15戦すべてで通過している。

### 3.2 軽微な差分・表記揺れ・実装上の補足（改訂時の要反映リスト）

| # | 対象ドキュメント / 箇所 | 実コードとの差分・補足内容 | 重要度 |
| ---: | --- | --- | :---: |
| 1 | `docs/week1_implementation_spec.md` §1, §9 | Week1 完了時点のスナップショットのため、依存関係が `numpy` のみ（現行 `pyproject.toml` は `numpy`, `streamlit`, `pandas` および `packages = ["src/werewolf_9sta", "src/werewolf_9sta_ui"]`）、テスト件数が `79件`（現行は `134件`）のままになっている。 | 低（世代差分） |
| 2 | `docs/week2_ui_guide.md` §2.3 (L53) | 未確定盤面の条件を `prob_2lw > 0 かつ prob_1lw > 0` と簡略表記しているが、実コード `aggregator.py` (L13, L88) および `docs/week1_probability_spec_v1.2.md` §2・§5 は厳密には `prob_2lw > 1e-15 and prob_1lw > 1e-15`（`_UNDETERMINED_EPS = 1e-15`）である。 | 低（表記精度） |
| 3 | `docs/week1_probability_spec_v1.2.md` §3.1・§3.4 vs `validators.py` (L403, L453) | **真占いと真霊能の非公開結果の入力可能タイミングの非対称性**：実コードでは `TRUE_SEER` の `d >= 2` は「夜が完了済み（`day in night_outcome_by_day`）」を要求するのに対し、`TRUE_MEDIUM` の `d >= 2` は「処刑済み（`day in alive_exec_by_day`）」であれば夜未進行（`night_outcome is None`）でも許可している（`candidates.py` も同一実装）。改訂PDFに明記すると仕様の一貫性が高まる。 | 中（仕様補足） |
| 4 | `validators.py` vs `rules.py` (1-1の4狩COの例外種別) | `1-1` の4狩COは `validators.py`（`InvalidInputError`）ではなく `rules.py` の `day_constraints_mask` で全 `False` となり、`engine.py` から `BoardContradictionError`（`pub`・`day{d}_daytime`）として送出される。同様に `3-1` / `2-2` の3狩COも `BoardContradictionError` となる。 | 低（例外分類） |
| 5 | `board_input.py` (L290) vs `formatting.py` (L73-75) | Day 2 が最終日で `executed_player=None` のとき、右ペインの評価フェーズ表示は正確に `2日目 昼（処刑前）` となる一方、左ペインの処刑先セレクトボックスの `None` ラベルは `未処刑（朝報告直後で評価）` と共通表記になっている（Day 2 には朝報告がないため軽微な表記揺れ）。 | 低（UI文言） |
| 6 | `sidebar.py` (L167, 195, 260, 336) vs `adapter.py` | `docs/week2_ui_guide.md` には「別視点へ切り替えても `UIDraftState` 内の入力値は保持」とあるが、より厳密には「非アクティブ視点の辞書は一切消さず保持し、**現在アクティブな視点の辞書についてのみ** 日の削除や自プレイヤー変更で無効になった夜キーを自動クリーンアップする」挙動になっている。 | 低（仕様補足） |
| 7 | `sidebar.py` (L111, L128) vs `dashboard.py` (L28-31) | 推論時の `InvalidInputError` は右ペインで黄色警告バナー（`st.warning`）だが、サイドバーでの JSON ファイル/貼り付け読込エラーは赤エラーバナー（`st.error`）で表示される。 | 低（UI仕様） |

---

## 4. Gemini Notebook での「改訂版PDF」作成に向けた推奨突合プロンプト案

既存の自己認識PDF群と、本リポジトリの `docs/gen1_app_manual.md`・`docs/gen1_spec_code_audit.md`・`docs/week1_probability_spec_v1.2.md` を Gemini Notebook にソース投入したあと、以下の3つのプロンプトを順に投げると効率よく差分抽出と改訂版生成ができる。

### プロンプト案 1：既存PDFと第一世代実コードの矛盾・差分を網羅抽出する
> ソース内の既存PDF群（基礎仕様書・確率計算仕様書・計算ガイド等）と、実コード準拠ドキュメント（`gen1_spec_code_audit.md`・`week1_probability_spec_v1.2.md`）を突き合わせてください。ルール定義・数式・ベンチマーク検算値（特にBM5）・例外条件・UI前提について、食い違いや記述漏れがある箇所をすべて表形式でリストアップしてください。

### プロンプト案 2：「第一世代で確定したルール」と「第二世代（Week3以降）へ先送りした項目」を切り分ける
> 突合結果をもとに、改訂版仕様書の「前提条件・スコープ定義」の章を作成してください。`gen1_spec_code_audit.md` 第2章のチェックリストを反映し、「第一世代（Week1/Week2）で厳密実装・検証済みの仕様」と「第二世代（Week3以降のレア陣形・パラメータ化行動モデル $\theta$）で拡張予定の仕様」が読者に誤解なく伝わるように明確に分離して記述してください。

### プロンプト案 3：改訂版仕様書（v2.0 ドラフト）と運用マニュアルの整合チェックを行う
> 既存PDFを第一世代の実装と完全一致する「改訂版仕様書（9スタ厳密確率計算仕様書 v1.2/v2.0）」として再構成したドラフトを作成してください。その際、ベンチマーク1〜5の厳密分数値、真占い・真霊能の非公開入力タイミング、`1e-15` の未確定判定閾値、および `gen1_app_manual.md` に記載されたエラー分類（`InvalidInputError` と `BoardContradictionError`）が矛盾なく一致していることを確認してください。
