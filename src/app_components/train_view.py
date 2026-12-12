import joblib
import pandas as pd
import streamlit as st 
from ..config import ART
from ..train import train_all

def render(feat: pd.DataFrame):
    st.header("Entrenamiento")
    
    st.write(f"Dataset: {len(feat):,} filas, {feat['partida_id'].nunique()} partidas ")
    
    if st.button(" En trenar los 3 modelos + baseline",type="primary"):
        with st.spinner("Entrenando (Esta accion puede tardar varios minutos)"):
            try:
                results=train_all(feat)
                st.session_state["results"]=results
                st.success("Modelos Entrenados y guardados en artifacts/")
            except Exception as e:
                st.error(f"Error: {e}")
                st.exception(e)
    
    try:
        log=pd.read_csv(ART / "experiment_log.csv")
        st.subheader("log de experimentos")
        st.dataframe(log.round(3),use_container_width=True)
    except FileNotFoundError:
        st.info("Aun no hay entrenamiento previo")