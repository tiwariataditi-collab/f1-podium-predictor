from __future__ import annotations

import streamlit as st


def kpi_card(label: str, value: str) -> None:
    st.metric(label, value)


def page_header() -> None:
    from app.loaders import load_meta
    meta = load_meta()
    st.caption(
        f"Data through: {meta.get('data_through', 'unknown')} · "
        f"Model: {meta.get('best_model_name', 'unknown')} "
        f"(trained through {meta.get('trained_through_year', 'unknown')})"
    )


def footer() -> None:
    st.divider()
    st.caption("Educational project — not betting or financial advice.")
