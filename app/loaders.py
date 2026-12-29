from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.f1_podium_prediction.predictor import PodiumPredictor
from src.f1_podium_prediction.components.inference_features import HistoryStore


@st.cache_resource
def load_predictor() -> PodiumPredictor:
    try:
        return PodiumPredictor()
    except Exception:
        st.warning("The saved model is missing or incompatible. Retraining from committed CSV data.")
        with st.spinner("Retraining the model..."):
            from src.f1_podium_prediction.pipelines.train import run_training
            run_training()
        return PodiumPredictor()


@st.cache_resource
def load_history() -> HistoryStore:
    return HistoryStore()


@st.cache_data
def load_meta() -> dict:
    path = Path("data/app/meta.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def load_metrics() -> dict:
    path = Path("reports/metrics.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
