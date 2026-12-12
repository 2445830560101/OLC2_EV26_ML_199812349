import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st 
from ..config import LABEL

def render(feat:pd.DataFrame):
    st.header("Exploracion de datos")
    
    st.subheader("Distribucion de la etiqueta")
    c1,c2,c3 = st.columns(3)
    c1.metric("Clase 0", int((feat[LABEL]==0).sum()))
    c2.metric("Clase 1", int((feat[LABEL]==1).sum()))
    c3.metric("% positivos", f"{feat[LABEL].mean()*100:.1f}%")
    
    st.subheader("Distriucion por mapa")
    by_map = feat.groupby(["mapa_id",LABEL]).size().unstack(fill_value=0)
    st.bar_chart(by_map)
    
    st.subheader("Distribucion por direccion")
    by_dir=feat.groupby(["direccion",LABEL]).size().unstack(fill_value=0)
    st.bar_chart(by_dir)
    
    st.subheader("Matriz de correcion ")
    num_cols=feat.select_dtypes("number").columns.tolist()
    corr=feat[num_cols].corr()
    fig,ax = plt.subplots(figsize=(10,8))
    im=ax.imshow(corr,cmap="coolwarm",vmin=1,vmax=1)
    ax.set_xticks(range(len(num_cols)))
    ax.set_xticklabels(num_cols,rotation=90,fontsize=6)
    ax.set_yticks(range(len(num_cols)))
    ax.set_yticklabels(num_cols,fontsize=6)
    plt.colorbar(im,ax=ax)
    st.pyplot(fig)
    
    st.subheader("Comparacion de variables por clase")
    var=st.selectbox("variable numerica",num_cols)
    fig2,ax2=plt.subplots(figsize=(8,4))
    data=[
        feat.loc[feat[LABEL]==0,var].dropna(),
        feat.loc[feat[LABEL]==1,var].dropna()
    ]
    ax2.boxplot(data,label=["Clase 0","Clase 1"])
    ax2.set_title(var)
    st.pyplot(fig2)
    
    st.subheader("interpretacion automatica")
    corr_label=feat[num_cols].corrwith(feat[LABEL]).abs().sort_values(ascending=False)
    st.write("Variables con mayor correlacion absoluta con la etiqueta")
    st.dataframe(corr_label.head(10).round(3).to_frame("correlacion"),use_container_width=True)
    
                  
    
    
    