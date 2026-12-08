from __future__ import annotations

import numpy as np

from .aggregator import aggregate_result
from .likelihood import LikelihoodModel, UniformLikelihoodModel
from .models import (
    PLAYER_COUNT,
    BoardContradictionError,
    GameStateInput,
    InferenceResult,
    PerspectiveType,
)
from .rules import (
    day_constraints_mask,
    formation_mask,
    game_continue_mask,
    perspective_hand_mask,
)
from .state_space import StateSpace, get_state_space
from .validators import validate_game_state


def _normalize_weights(weights: np.ndarray, *, stream: str, phase: str) -> np.ndarray:
    """ステップ正規化と盤面破綻（Z <= 0 または非有限）チェックを行う。"""
    z = float(weights.sum())
    if not np.isfinite(z) or z <= 0.0:
        raise BoardContradictionError(
            f"Board contradiction detected in '{stream}' weights at phase '{phase}' (Z={z})."
        )
    return weights / z


class InferenceEngine:
    """全30,240通り厳密列挙・2系統並走（w_pub / w_view）ベイズ推論エンジン。"""

    def __init__(
        self,
        likelihood_model: LikelihoodModel | None = None,
        state_space: StateSpace | None = None,
    ) -> None:
        self._model: LikelihoodModel = (
            likelihood_model if likelihood_model is not None else UniformLikelihoodModel()
        )
        self._space: StateSpace = (
            state_space if state_space is not None else get_state_space()
        )

    def evaluate(self, game: GameStateInput) -> InferenceResult:
        """入力盤面に対して逐次厳密ベイズ推論を実行し、集計結果を返す。"""
        # 1. 入力バリデーション・陣形判定
        formation = validate_game_state(game)

        space = self._space
        model = self._model
        n_states = len(space.assignments)

        # 2. 2系統重み配列の初期化
        w_pub = np.ones(n_states, dtype=np.float64)
        w_view = np.ones(n_states, dtype=np.float64)

        # 3. 視点手札フィルタ（w_view のみに適用し、w_pub には絶対に混ぜない）
        hand_mask = perspective_hand_mask(space, game.perspective)
        w_view = w_view * hand_mask
        w_pub = _normalize_weights(w_pub, stream="pub", phase="perspective_hand")
        w_view = _normalize_weights(w_view, stream="view", phase="perspective_hand")

        # 4. 2日目280秒（一斉CO・初日白）の更新
        f_mask = formation_mask(space, game.initial_co, formation)
        init_like = model.initial_white_likelihood(space, game.initial_co.seer_claims)
        factor_d2_co = f_mask * init_like
        w_pub = _normalize_weights(
            w_pub * factor_d2_co, stream="pub", phase="day2_initial_co"
        )
        w_view = _normalize_weights(
            w_view * factor_d2_co, stream="view", phase="day2_initial_co"
        )

        # 5. 日次ループ
        alive_start: frozenset[int] = frozenset(range(PLAYER_COUNT))
        cum_bg_cos: frozenset[int] = frozenset()
        executed_players: list[int] = []
        seer_cos = frozenset(claim.actor for claim in game.initial_co.seer_claims)
        medium_cos = frozenset(game.initial_co.medium_cos)
        p_type = game.perspective.perspective

        for day_event in game.days:
            # (a) d >= 3 朝報告の同時評価（固定された w_pub > 0 から R_valid を事前計算）
            if day_event.morning_seer_reports or day_event.morning_medium_reports:
                pub_valid_mask = w_pub > 0.0
                rep_like = model.morning_reports_likelihood(
                    space=space,
                    pub_valid_mask=pub_valid_mask,
                    seer_reports=day_event.morning_seer_reports,
                    medium_reports=day_event.morning_medium_reports,
                )
                phase = f"day{day_event.day}_morning_reports"
                w_pub = _normalize_weights(w_pub * rep_like, stream="pub", phase=phase)
                w_view = _normalize_weights(w_view * rep_like, stream="view", phase=phase)

            # (b) 昼の進行更新（論理制約フィルタ）
            cum_bg_cos = cum_bg_cos | frozenset(day_event.bodyguard_cos)
            day_mask = day_constraints_mask(
                space=space,
                formation=formation,
                seer_cos=seer_cos,
                medium_cos=medium_cos,
                alive_start=alive_start,
                cum_bg_cos=cum_bg_cos,
                executed_player=day_event.executed_player,
                check_continue_after_execution=day_event.check_continue_after_execution,
            )
            phase = f"day{day_event.day}_daytime"
            w_pub = _normalize_weights(w_pub * day_mask, stream="pub", phase=phase)
            w_view = _normalize_weights(w_view * day_mask, stream="view", phase=phase)

            if day_event.executed_player is None:
                break

            executed_players.append(day_event.executed_player)
            alive_exec = alive_start - {day_event.executed_player}

            # (c) 夜の進行更新（視点別遷移確率 + 翌朝継続条件）
            if day_event.night_outcome is None:
                alive_start = alive_exec
                break

            pub_night_like = model.night_transition_likelihood(
                space=space,
                alive_exec=alive_exec,
                night_outcome=day_event.night_outcome,
                perspective=PerspectiveType.GOD,
            )
            guard_target = (
                game.perspective.guard_targets.get(day_event.day)
                if p_type is PerspectiveType.BODYGUARD
                else None
            )
            attack_target = (
                game.perspective.attack_targets.get(
                    day_event.day, day_event.night_outcome.attacked_player
                )
                if p_type is PerspectiveType.WEREWOLF
                else None
            )
            view_night_like = model.night_transition_likelihood(
                space=space,
                alive_exec=alive_exec,
                night_outcome=day_event.night_outcome,
                perspective=p_type,
                guard_target=guard_target,
                attack_target=attack_target,
            )

            attacked = day_event.night_outcome.attacked_player
            alive_next = alive_exec if attacked is None else alive_exec - {attacked}

            if day_event.check_continue_after_night:
                cont_mask: np.ndarray | float = game_continue_mask(space, alive_next)
            else:
                cont_mask = 1.0

            phase = f"day{day_event.day}_night"
            w_pub = _normalize_weights(
                w_pub * pub_night_like * cont_mask, stream="pub", phase=phase
            )
            w_view = _normalize_weights(
                w_view * view_night_like * cont_mask, stream="view", phase=phase
            )

            alive_start = alive_next

        # 6. 出力集計
        return aggregate_result(
            space=space,
            formation=formation,
            belief_pub=w_pub,
            belief_view=w_view,
            alive_players=alive_start,
            executed_players=tuple(executed_players),
            seer_cos=seer_cos,
            medium_cos=medium_cos,
        )


def run_inference(
    game: GameStateInput,
    model: LikelihoodModel | None = None,
) -> InferenceResult:
    """簡易呼び出しインターフェース。"""
    engine = InferenceEngine(likelihood_model=model)
    return engine.evaluate(game)
