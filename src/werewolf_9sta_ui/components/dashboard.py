from __future__ import annotations

import streamlit as st

from werewolf_9sta import (
    BoardContradictionError,
    InferenceResult,
    InvalidInputError,
    run_inference,
)
from werewolf_9sta_ui import (
    UIDraftState,
    draft_to_game_state,
    format_engine_error,
)
from werewolf_9sta_ui.formatting import (
    build_co_assignment_df,
    build_role_probability_df,
    build_two_wolf_tables,
    format_perspective_summary,
    format_phase_summary,
    format_wolf_status_label,
)


def _render_error_banner(exc: Exception) -> None:
    fmt = format_engine_error(exc)
    if fmt.category == "invalid_input":
        st.warning(f"**{fmt.title}**\n\n{fmt.message}")
    else:
        st.error(f"**{fmt.title}**\n\n{fmt.message}")

    if fmt.hints:
        st.markdown("**確認・修正ヒント**")
        for hint in fmt.hints:
            st.markdown(f"- {hint}")


def _render_remaining_wolf_bar(result: InferenceResult) -> None:
    st.markdown("#### 残存人狼数確率（2LW vs 1LW）")
    status_label = format_wolf_status_label(result)
    st.caption(f"ステータス：{status_label}")

    pct_2lw = max(0.0, min(100.0, result.prob_2lw * 100.0))
    pct_1lw = max(0.0, min(100.0, result.prob_1lw * 100.0))
    pct_0lw = max(0.0, 100.0 - pct_2lw - pct_1lw)

    c1, c2 = st.columns(2)
    c1.metric("2LW 確率", f"{pct_2lw:.2f}%")
    c2.metric("1LW 確率", f"{pct_1lw:.2f}%")

    segments: list[str] = []
    if pct_2lw > 0.0:
        segments.append(
            f"<div style='width:{pct_2lw:.4f}%;background:#d9534f;height:14px;' "
            f"title='2LW: {pct_2lw:.2f}%'></div>"
        )
    if pct_1lw > 0.0:
        segments.append(
            f"<div style='width:{pct_1lw:.4f}%;background:#f0ad4e;height:14px;' "
            f"title='1LW: {pct_1lw:.2f}%'></div>"
        )
    if pct_0lw > 0.01:
        segments.append(
            f"<div style='width:{pct_0lw:.4f}%;background:#6c757d;height:14px;' "
            f"title='0LW: {pct_0lw:.2f}%'></div>"
        )

    bar_html = (
        "<div style='display:flex;width:100%;border-radius:6px;overflow:hidden;"
        "background:#e9ecef;margin-bottom:0.5rem;'>"
        + "".join(segments)
        + "</div>"
        "<div style='display:flex;gap:1rem;font-size:0.82rem;color:#555;'>"
        "<span><span style='color:#d9534f;'>■</span> 2LW</span>"
        "<span><span style='color:#f0ad4e;'>■</span> 1LW</span>"
        + (
            "<span><span style='color:#6c757d;'>■</span> 0LW（決着）</span>"
            if pct_0lw > 0.01
            else ""
        )
        + "</div>"
    )
    st.markdown(bar_html, unsafe_allow_html=True)


def render_dashboard(draft: UIDraftState) -> None:
    """メイン右ペインの本番推論ダッシュボードを描画する。"""
    st.subheader("推論ダッシュボード")

    try:
        game_input = draft_to_game_state(draft)
        result = run_inference(game_input)
    except (InvalidInputError, BoardContradictionError, Exception) as exc:
        _render_error_banner(exc)
        return

    # 1. サマリーメトリクスバー
    m1, m2, m3, m4 = st.columns([0.16, 0.28, 0.30, 0.26])
    m1.metric("判定陣形", result.formation.value)
    m2.metric(
        "有効配役数 (pub / view)",
        f"{result.valid_state_count_pub} / {result.valid_state_count_view}",
    )
    m3.metric("評価フェーズ", format_phase_summary(draft))
    m4.metric("観測視点", format_perspective_summary(draft))

    st.divider()

    # 2. 残存狼数確率バー（2LW vs 1LW）
    _render_remaining_wolf_bar(result)

    st.divider()

    # 3. 全9名 × 6役職 確率テーブル
    st.markdown("#### 全プレイヤー（P1〜P9）× 6役職 確率")
    role_df = build_role_probability_df(result, draft)
    st.dataframe(
        role_df,
        hide_index=True,
        width="stretch",
        column_config={
            "市民": st.column_config.NumberColumn("市民", format="%.2f%%"),
            "占い": st.column_config.NumberColumn("占い", format="%.2f%%"),
            "霊能": st.column_config.NumberColumn("霊能", format="%.2f%%"),
            "狩人": st.column_config.NumberColumn("狩人", format="%.2f%%"),
            "人狼": st.column_config.ProgressColumn(
                "人狼", format="%.2f%%", min_value=0.0, max_value=100.0
            ),
            "狂人": st.column_config.NumberColumn("狂人", format="%.2f%%"),
        },
    )

    st.divider()

    # 4. 2層2wペア並列比較パネル
    st.markdown("#### 2wペア確率（2層比較ビュー）")
    two_wolf = build_two_wolf_tables(result)

    if two_wolf.is_undetermined:
        assert two_wolf.conditional_alive_pairs_df is not None
        assert two_wolf.conditional_1lw_df is not None

        col_all, col_cond = st.columns(2, gap="medium")
        with col_all:
            st.markdown("**全体2wペア（死者込み・総和100%）**")
            st.dataframe(
                two_wolf.all_pairs_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "確率 (%)": st.column_config.ProgressColumn(
                        "確率 (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                    )
                },
            )
        with col_cond:
            st.markdown(
                f"**条件付き生者のみ2wペア（2LW前提：{result.prob_2lw * 100:.2f}% の世界線）**"
            )
            st.dataframe(
                two_wolf.conditional_alive_pairs_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "条件付き確率 (%)": st.column_config.ProgressColumn(
                        "条件付き確率 (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                    )
                },
            )
            st.markdown(
                f"**条件付き1LW確率（1LW前提：{result.prob_1lw * 100:.2f}% の世界線）**"
            )
            st.dataframe(
                two_wolf.conditional_1lw_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "条件付き1LW確率 (%)": st.column_config.ProgressColumn(
                        "条件付き1LW確率 (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                    )
                },
            )
    else:
        st.markdown("**全体2wペア（死者込み・総和100%）**")
        st.dataframe(
            two_wolf.all_pairs_df,
            hide_index=True,
            width="stretch",
            column_config={
                "確率 (%)": st.column_config.ProgressColumn(
                    "確率 (%)", format="%.2f%%", min_value=0.0, max_value=100.0
                )
            },
        )
        st.caption(
            "残存人狼数が確定しているため、条件付き2層分離（2LW前提／1LW前提）は非表示です。"
        )

    st.divider()

    # 5. CO内訳パターン確率テーブル
    st.markdown("#### CO内訳パターン確率")
    co_df = build_co_assignment_df(result)
    st.dataframe(
        co_df,
        hide_index=True,
        width="stretch",
        column_config={
            "確率 (%)": st.column_config.ProgressColumn(
                "確率 (%)", format="%.2f%%", min_value=0.0, max_value=100.0
            )
        },
    )
