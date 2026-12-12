import io
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st 
from ..config import ART,LABEL
from ..pdf_export import export_results_pdf

def render():
    st.header("Evaluacion")
    
    try:
        data = joblib.load(ART / "ghostpredict_models.joblib")
    except FileNotFoundError:
        st.warning("Ejecuta primero `python -m src.train`")
        return
    
    models=data["models"]
    names=list(models.keys())
    
    st.subheader("Comparativa de modelos")
    rows=[]
    for name in names:
        m=models[name]["metrics"]
        rows.append({
            "modelo":name,
            "accuracy":m.get("accuracy"),
            "precision":m.get("precision"),
            "recall":m.get("recall"),
            "f1":m.get("f1"),
            "roc_auc":m.get("roc_auc"),
            "threshold":m.get("threshold"),
        })
    
    df=pd.DataFrame(rows)
    st.dataframe(df.round(3),use_container_width=True)
    
    names=st.selectbox("Ver detalle", names)
    m=models[names]["metrics"]
    
    st.subheader(f"Modelo: {name}")
    st.write(f"Threshold : {m.get('threshold','N/A')}")
    st.write(f"Confusion : {m.get('confusion','N/A')}")
    
    if "pr_curve" in models[name]:
        pr=models[name]["pr_curve"]
        fig,ax =plt.subplots(figsize=(6,4))
        ax.plot(pr["recall"],pr["precision"])
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Curva PR en validacion - {name}")
        st.pyplot(fig)
        
    try:
        err_map=pd.read_csv(ART/"error_by_map.csv")
        st.subheader("Error por mapa")
        st.dataframe(err_map.round(3),use_container_width=True)
    except FileNotFoundError:
        pass
    
    csv=df.to_csv(index=False).encode("utf-8")
    st.download_button("Exportar CSV",csv,"resultados_evaluacion.csv","text/csv")
    
    if st.button("Generar PDF"):
        try:
            pdf_bytes=export_results_pdf(models)
            st.download_button("Descargar PDF",pdf_bytes,"resultados_ghostpredict.pdf","application/pdf")
        except Exception as e:
            st.error(f"Error generado PDF:{e}")
    
    try:
        exp=pd.read_csv(ART/"experimentos.csv")
        st.subheader("4. experimentos 'etapa x modelo' ")
        pivot=exp.pivot_table(index="modelo",columns="etapa",values="f1").round(3)
        st.dataframe(pivot,use_container_width=True)
    except FileNotFoundError:
        pass
        
    