import pandas as pd
import streamlit as st 
from ..config import ART

def render(raw, limpios, checks):
    st.header(" Datos : auditoria y limpeza")
    st.subheader("Fuentes Originales")
    rows=[]
    for name,df in raw.items():
        if isinstance(df,dict):
            continue
        rows.append({
        "fuentes":name,
        "filas":len(df),
        "columnas":len(df.columns),
        "nulos":int(df.isna().sum().sum()),
        "duplicados":int(df.duplicated().sum())
        })
    st.dataframe(pd.DataFrame(rows),use_container_width=True)
    
    st.subheader("Integridad referencial")
    st.dataframe(pd.DataFrame([checks]).T.rename(columns={0:"valor"}),
                 use_container_width=True)
    
    st.subheader("Reporte de limpieza por fuente")
    try:
        rep=pd.read_csv(ART / "integration_report.csv")
        st.dataframe(rep,use_container_width=True)
    except FileExistsError:
        st.warning("Ejecutra `python -m srt.clean_all` primero.")
    
    st.subheader("REporte por variable (antes/despues)")
    
    try:
        var_rep=pd.read_csv(ART/"cleaning_report_variables.csv")
        fuente = st.selectbox("Filtrar por fuente",
                              ["(todas)"]+var_rep["fuente"].unique().tolist()
                              )
        if fuente!="(todas)":
            var_rep=var_rep[var_rep["fuente"]==fuente]
        st.dataframe(var_rep,use_container_width=True)
    except FileNotFoundError:
        st.warning("Ejecuta `python -m src.clean_all` primero")
    
    st.subheader("Dataset Integrado")
    st.write(f"Shape: {limpios['pacman_states'].shape}")
    st.dataframe(limpios["pacman_states"].head(20),use_container_width=True)
    
        