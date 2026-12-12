import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st
import pandas as pd

from src.config import ART
from src.load import load_raw
from src.validate import check_referential_integrity
from src.clean_all import clean_all
from src.features_fast import build_maze_index

from src.app_components import (
    data_view, eda_view, train_view, eval_view, predict_view,
)

st.set_page_config(page_title="GhostPredict", layout="wide",
                   page_icon="")
st.title(" GhostPredict — Predicción de riesgo")

@st.cache_resource(show_spinner="Cargando datos...")
def load_pipeline():
    raw = load_raw()
    checks = check_referential_integrity(raw)
    limpios = clean_all(raw)
    integrated = pd.read_parquet(ART / "integrated_states.parquet")
    feat = pd.read_parquet(ART / "features.parquet")
    maze_index = build_maze_index(raw["maze_layouts"])
    return raw, checks, limpios, integrated, feat, maze_index


raw, checks, limpios, integrated, feat, maze_index = load_pipeline()

tabs = st.tabs([" Datos", " Exploración", " Entrenamiento",
                " Evaluación", " Predicción"])

with tabs[0]:
    data_view.render(raw, limpios, checks)

with tabs[1]:
    eda_view.render(feat)

with tabs[2]:
    train_view.render(feat)

with tabs[3]:
    eval_view.render()

with tabs[4]:
    predict_view.render(raw, limpios, integrated, maze_index)