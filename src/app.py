"""Streamlit dashboard and Portuguese sales assistant."""

from __future__ import annotations

import sys
from pathlib import Path
import unicodedata

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm import ask_openrouter
from src.metrics import (
    average_revenue_per_customer,
    average_ticket,
    cancellation_rate,
    completed_orders,
    monthly_revenue,
    total_revenue,
    unique_customers,
)
from src.preprocess import load_processed_sales


def _format_currency(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _normalize_text(value: str) -> str:
    return (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", errors="ignore")
        .decode("ascii")
        .casefold()
    )


@st.cache_data
def load_data(category: str | None = None) -> pd.DataFrame:
    """Load sales, applying the same category selection used by the dashboard."""
    sales = load_processed_sales()
    if category is not None:
        sales = sales.loc[sales["category"] == category]
    return sales


def data_chat(
    category: str | None,
    filtered_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> None:
    st.title(":material/forum: :violet[Converse com os dados]", anchor=False)
    st.caption("Pergunte sobre os indicadores calculados no painel.")

    messages = st.session_state.setdefault("data_chat_messages", [])

    st.button(
        "Limpar conversa",
        icon=":material/delete_sweep:",
        type="tertiary",
        disabled=not messages,
        on_click=lambda: st.session_state.update(data_chat_messages=[]),
        width="content",
    )

    for message in messages:
        with st.chat_message(message["role"], avatar=message.get("avatar")):
            st.write(message["content"])

    question = st.chat_input("Faça uma pergunta sobre os dados", submit_mode="disable")
    if question:
        messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant", avatar=":material/robot_2:"):
            with st.spinner("Consultando os dados..."):
                question_category = next(
                    (
                        name
                        for name in sorted(full_df["category"].dropna().astype(str).unique())
                        if _normalize_text(str(name)) in _normalize_text(question)
                    ),
                    None,
                )
                question_df = (
                    full_df.loc[full_df["category"] == question_category]
                    if question_category is not None
                    else filtered_df
                )
                answer = ask_openrouter(question, question_df)
            st.write(answer)
        messages.append(
            {
                "role": "assistant",
                "content": answer,
                "avatar": ":material/robot_2:",
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="Data Pilot - Painel de vendas",
        page_icon=":material/analytics:",
        layout="wide",
    )

    st.session_state.setdefault("month_filter", None)
    st.session_state.setdefault("status_filter", None)
    st.session_state.setdefault("chart_category", None)

    def reset_filters() -> None:
        st.session_state["month_filter"] = None
        st.session_state["status_filter"] = None
        st.session_state["chart_category"] = None
        st.session_state["categoria"] = "Todas"

    def category_changed() -> None:
        st.session_state["chart_category"] = None
        st.session_state["month_filter"] = None
        st.session_state["status_filter"] = None

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.title("Visão geral de vendas", icon=":material/analytics:", anchor=False)
        st.badge("Dados locais", icon=":material/database:", color="green")
        st.button(
            "Limpar filtros",
            icon=":material/filter_alt_off:",
            type="tertiary",
            on_click=reset_filters,
            width="content",
        )

    try:
        sales = load_data()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Não foi possível carregar os dados de vendas: {error}")
        st.stop()

    categories = sorted(sales["category"].dropna().astype(str).unique())
    selected_category = st.sidebar.selectbox(
        "Categoria",
        ["Todas"] + categories,
        bind="query-params",
        key="categoria",
        on_change=category_changed,
    )
    if st.session_state.get("chart_category"):
        selected_category = st.session_state["chart_category"]
    st.sidebar.caption("Os indicadores e o assistente usam o mesmo filtro.")

    category_sales = (
        sales if selected_category == "Todas" else sales.loc[sales["category"] == selected_category]
    )
    filtered_sales = category_sales
    if st.session_state["month_filter"] is not None:
        filtered_sales = filtered_sales.loc[
            filtered_sales["mes"].astype("string") == st.session_state["month_filter"]
        ]
    if st.session_state["status_filter"] is not None:
        filtered_sales = filtered_sales.loc[
            filtered_sales["status"] == st.session_state["status_filter"]
        ]
    panel, conversation = st.tabs(["Painel", "Conversa"])

    with panel:
        with st.grid(3, row_height=150, min_column_width=240, gap="medium"):
            st.metric(
                "Receita total",
                _format_currency(total_revenue(filtered_sales)),
                border=True,
                height="stretch",
            )
            st.metric(
                "Pedidos concluídos",
                f"{len(completed_orders(filtered_sales)):,}".replace(",", "."),
                border=True,
                height="stretch",
            )
            st.metric(
                "Ticket médio",
                _format_currency(average_ticket(filtered_sales)),
                border=True,
                height="stretch",
            )
            st.metric(
                "Clientes únicos",
                f"{unique_customers(filtered_sales):,}".replace(",", "."),
                border=True,
                height="stretch",
            )
            st.metric(
                "Receita média por cliente",
                _format_currency(average_revenue_per_customer(filtered_sales)),
                border=True,
                height="stretch",
            )
            st.metric(
                "Cancelamentos",
                f"{cancellation_rate(filtered_sales):.1f}%".replace(".", ","),
                border=True,
                height="stretch",
            )

        monthly_source = category_sales
        if st.session_state["status_filter"] is not None:
            monthly_source = monthly_source.loc[
                monthly_source["status"] == st.session_state["status_filter"]
            ]
        monthly = monthly_revenue(monthly_source)
        if monthly.empty:
            with st.card("Receita por mês", icon=":material/show_chart:", caption="Pedidos concluídos"):
                st.info("Não há pedidos concluídos para o filtro selecionado.")
        else:
            chart_data = monthly.copy()
            chart_data["receita"] = chart_data["receita"].map(float)
            with st.card("Receita por mês", icon=":material/show_chart:", caption="Pedidos concluídos"):
                month_event = st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                        "dataset": {"source": chart_data},
                        "grid": {"left": 12, "right": 20, "top": 30, "bottom": 20, "containLabel": True},
                        "xAxis": {"type": "category", "boundaryGap": True},
                        "yAxis": {"type": "value"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Receita",
                                "selectedMode": "multiple",
                                "encode": {"x": "mes", "y": "receita"},
                                "itemStyle": {"borderRadius": [6, 6, 0, 0]},
                            }
                        ],
                    },
                    on_select="rerun",
                    key="monthly_revenue_chart",
                    height=360,
                    alt="Receita mensal dos pedidos concluídos para o filtro selecionado",
                )
                selected_groups = month_event.selection.selected
                if selected_groups:
                    selected_indices = selected_groups[0].get("data_indices", [])
                    if selected_indices:
                        month = str(chart_data.iloc[selected_indices[0]]["mes"])
                        if st.session_state["month_filter"] != month:
                            st.session_state["month_filter"] = month
                            st.rerun()

        category_source = sales
        if st.session_state["month_filter"] is not None:
            category_source = category_source.loc[
                category_source["mes"].astype("string") == st.session_state["month_filter"]
            ]
        if st.session_state["status_filter"] is not None:
            category_source = category_source.loc[
                category_source["status"] == st.session_state["status_filter"]
            ]
        completed_category_source = completed_orders(category_source)
        category_revenue = (
            completed_category_source.assign(receita=completed_category_source["receita"].map(float))
            .groupby("category", as_index=False)
            .agg(receita=("receita", "sum"))
            .sort_values("receita", ascending=True)
        )

        status_source = category_sales
        if st.session_state["month_filter"] is not None:
            status_source = status_source.loc[
                status_source["mes"].astype("string") == st.session_state["month_filter"]
            ]
        status_counts = (
            status_source["status"]
            .fillna("Não informado")
            .value_counts()
            .rename_axis("status")
            .reset_index(name="pedidos")
        )

        chart_column, status_column = st.columns(2, gap="medium")
        with chart_column:
            with st.card(
                "Receita por categoria",
                icon=":material/category:",
                caption="Clique em uma barra para filtrar",
            ):
                if category_revenue.empty:
                    st.info("Não há receita por categoria para os filtros atuais.")
                else:
                    category_event = st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                            "dataset": {"source": category_revenue},
                            "grid": {"left": 12, "right": 20, "top": 20, "bottom": 20, "containLabel": True},
                            "xAxis": {"type": "value"},
                            "yAxis": {"type": "category"},
                            "series": [
                                {
                                    "type": "bar",
                                    "name": "Receita",
                                    "selectedMode": "multiple",
                                    "encode": {"x": "receita", "y": "category"},
                                }
                            ],
                        },
                        on_select="rerun",
                        key="category_revenue_chart",
                        height=max(280, 48 * len(category_revenue)),
                        alt="Receita dos pedidos concluídos por categoria",
                    )
                    selected_groups = category_event.selection.selected
                    if selected_groups:
                        selected_indices = selected_groups[0].get("data_indices", [])
                        if selected_indices:
                            category = str(category_revenue.iloc[selected_indices[0]]["category"])
                            if st.session_state["chart_category"] != category:
                                st.session_state["chart_category"] = category
                                st.session_state["month_filter"] = None
                                st.session_state["status_filter"] = None
                                st.rerun()

        with status_column:
            with st.card(
                "Distribuição dos pedidos",
                icon=":material/donut_large:",
                caption="Clique em uma fatia para filtrar",
            ):
                if status_counts.empty:
                    st.info("Não há pedidos para os filtros atuais.")
                else:
                    status_labels = {
                        "concluido": "Concluído",
                        "cancelado": "Cancelado",
                        "pendente": "Pendente",
                    }
                    pie_data = [
                        {
                            "name": status_labels.get(str(row.status), str(row.status)),
                            "value": int(row.pedidos),
                            "_status": str(row.status),
                        }
                        for row in status_counts.itertuples()
                    ]
                    status_event = st.echarts_chart(
                        {
                            "tooltip": {"trigger": "item", "valueFormatter": "compact"},
                            "legend": {"orient": "horizontal", "bottom": 0},
                            "series": [
                                {
                                    "type": "pie",
                                    "radius": ["42%", "68%"],
                                    "selectedMode": "multiple",
                                    "avoidLabelOverlap": True,
                                    "itemStyle": {"borderRadius": 6, "borderWidth": 2},
                                    "label": {"formatter": "{b}: {d}%"},
                                    "data": pie_data,
                                }
                            ],
                        },
                        on_select="rerun",
                        key="status_distribution_chart",
                        height=max(280, 48 * len(status_counts)),
                        alt="Distribuição dos pedidos por status",
                    )
                    selected_groups = status_event.selection.selected
                    if selected_groups:
                        selected_indices = selected_groups[0].get("data_indices", [])
                        if selected_indices:
                            row = status_counts.iloc[selected_indices[0]]
                            status = str(row["status"])
                            if st.session_state["status_filter"] != status:
                                st.session_state["status_filter"] = status
                                st.rerun()

    with conversation:
        data_chat(
            None if selected_category == "Todas" else selected_category,
            filtered_sales,
            sales,
        )


if __name__ == "__main__":
    main()
