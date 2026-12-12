import joblib
import numpy as np
import pandas as pd
import streamlit as st 
from ..config import ART
from ..features_fast import build_maze_index, compute_features
from .maze_widget import render_maze,validate_positions

def render(raw,limpios,integrated,maze_index):
    st.header("Prediccion")
    try:
        data=joblib.load(ART/"ghostpredict_models.joblib")
    except FileNotFoundError:
        st.warning("Entrena primero: ``python -m src.train ")
        return
    
    mapa_id=st.selectbox("Mapa",list(maze_index.keys()))
    transitable=maze_index[mapa_id]
    H,W=transitable.shape
    
    st.subheader("Configurar estado")
    c1,c2=st.columns(2)
    px=c1.number_input("Pac-Man x",0,W-1,1)
    py=c2.number_input("Pac-Man y",0,H-1,1)
    
    ghosts=[]
    for i in range(4):
        cc1,cc2,cc3=st.columns(3)
        gx=cc1.number_input(f"F{i+1} x",0,W-1,1,key=f"gx{i}")
        gy=cc2.number_input(f"F{i+1} y",0,H-1,1,key=f"gy{i}")
        gv=cc1.number_input(f"F{i+1} vulnerable ",value=False,key=f"gv{i}")
        ghosts.append((gx,gy,gv))
    
    st.subheader("Variables observables")
    c1,c2,c3 = st.columns(3)
    vidas = c1.number_input("Vidas",1,5,3)
    tiempo_poder= c2.number_input("Tiempo de poder",0,20,0)
    direccion=c3.selectbox("Direccion",["N","S","E","O"])
    
    c1,c2=st.columns(2)
    estrategia=c1.selectbox("Estrategia",limpios["games"]["estrategia"].dropna().unique().tolist())
    agresividad=c2.slider("Agresividad",0.0,1.0,0.5)
    
    st.subheader("Mapa")
    fig,_=render_maze(transitable,(px,py),ghosts)
    st.pyplot(fig)
    
    ok,errs=validate_positions(transitable,(px,py),ghosts)
    if not ok:
        for e in errs:
            st.error(e)
        return
    
    if st.button("Estimar riesgo",type="primary"):
        pac_row={
            "partida_id": -1, "turno": 0, "mapa_id": mapa_id,
            "pacman_x": px, "pacman_y": py, "direccion": direccion,
            "vidas": vidas, "puntuacion": 0,
            "comida_restante": 80, "pildoras_restantes": 4,
            "tiempo_poder": tiempo_poder,
            "dist_comida": -1, "dist_pildora": -1,
            "movimientos_validos": 3, "dist_min_registrada": 10,
            "fantasmas_cercanos": sum(1 for _, _, v in ghosts if not v),
            "poder_activo": int(tiempo_poder > 0),
            "pierde_vida": 0,
            "n_eventos_t": 0,
            "estrategia": estrategia,
            "prob_mov_fantasma": 0.5,
            "agresividad": agresividad,
            "vidas_iniciales": 3,
            "n_fantasmas": 4,
            "tema_visual": "", "volumen": 80, "resolucion": "1080p",
            "control": "mando", "idioma": "es",
        }
        gho_row=[
            {
            "partida_id": -1, "turno": 0, "fantasma": f"f{i+1}",
            "x": gx, "y": gy, "vulnerable": int(gv),  
            }for i, (gx, gy, gv) in enumerate(ghosts)]
        
        pac_df=pd.DataFrame([pac_row])
        gho_df=pd.DataFrame([gho_row])
        
        feat_row=compute_features(pac_df,gho_df,maze_index)
        
        model_name=st.selectbox("Modelo activo",list(data["models"].keys()))
        pipe=data["models"][model_name]["pipeline"]
        thr=data["models"][model_name]["metrics"]["threshold"]
        
        X=feat_row[data["features_num"]+data["features_cat"]]
        prob=float(pipe.predict_proba(X)[0,1])
        cls=int(prob>thr)
        
        st.metric("Probabilidad de perder vida",f"{prob:.2%}")
        st.write(f"Umbral: {thr:.2f} Clase predicha: {cls}")
        
        if cls ==1:
            st.error("Riesgo alto: se espera al menos una muerte en 10 turnos")
        else:
            st.success("Riesgo bajo: no se espera muerte en 10 turnos")
        st.caption("La probabilidad no garantiza el resultado futuro")
        
        
        
        
    