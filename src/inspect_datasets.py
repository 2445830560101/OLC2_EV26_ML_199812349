import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import DATA, ART

FUENTE = [
    "games.csv",
    "pacman_states.csv",
    "ghost_states.csv",
    "game_events.csv",
    "game_metadata.csv",
]


def _profile(df: pd.DataFrame, nombre:str) ->pd.DataFrame:
    rows=[]
    for c in df.columns:
        s=df[c]
        row={
            "fuente": nombre,
            "columna": c,
            "dtype": str(s.dtype),
            "nulos": int(s.isna().sum()),
            "pct_nulos": round(float(s.isna().mean()*100),2),
            "unicos": int(s.nunique(dropna=True)),
            "ejemplo": s.dropna().iloc[0] if s.notna().any() else None
        }
        if pd.api.types.is_numeric_dtype(s):
            row.update(
                {
                    "min":float(s.min()),
                    "max":float(s.max()),
                    "media":float(s.mean()),
                    "std":float(s.std()),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def inspect_all():
    resumen={}
    for f in FUENTE:
        path = DATA / f
        if not path.exists():
            print(f" No existe {path}, se omite ")
            continue
        df= pd.read_csv(path, encoding="utf-8")
        prof=_profile(df,f)
        prof.to_csv(ART / f"inspection_{f.replace('.csv','')}.csv",index=False)
        resumen[f]={
            "filas":len(df),
            "columnas": list(df.columns),
            "nulos_totales":int(df.isna().sum().sum()),
            "duplicados_exactos":int(df.duplicated().sum()),
        }
        print(f"\n=={f}==")
        print(f" filas: {len(df):,} columnas {len(df.columns)}")
        print(f" nulos: {resumen[f]['nulos_totales']:,} "
              f" duplicados exactos: {resumen[f]['duplicados_exactos']:,}")
        print(prof.to_string(index=False))
        
    maze_path = DATA / "maze_layouts.json"
    if not maze_path.exists():
        print(f"[AVISO] No existe {maze_path}")
        return resumen

    with open(maze_path, encoding="utf-8") as fh:
        mazes = json.load(fh)

    print(f"\n=== maze_layouts.json ===")
    print(f"  version: {mazes.get('version')}")
    print(f"  coordenadas: {mazes.get('coordenadas')}")

    mapas = mazes.get("mapas", [])
    print(f"  n_mapas: {len(mapas)}")

    for m in mapas:
        mid = m.get("mapa_id")
        ancho = m.get("ancho")
        alto = m.get("alto")
        filas = m.get("filas", [])
        h, w = len(filas), len(filas[0]) if filas else 0
        transitable = sum(1 for fila in filas for c in fila if c != "#")
        pildoras = m.get("pildoras", [])
        pacman_ini = m.get("inicio_pacman")
        fantasmas_ini = m.get("inicio_fantasmas", {})

        print(f"  {mid}: declarado {ancho}x{alto}  real {w}x{h}  "
              f"transitables={transitable}  paredes={w*h - transitable}")
        print(f"      inicio_pacman={pacman_ini}  "
              f"fantasmas={list(fantasmas_ini.keys())}  "
              f"pildoras={len(pildoras)}")

        if (ancho, alto) != (w, h):
            print(f"      [ALERTA] ancho/alto declarado no coincide con filas")

    resumen["maze_layouts.json"] = {"n_mapas": len(mapas)}
    pd.DataFrame(resumen).T.to_csv(ART / "inspection_resumen.csv")
    return resumen
        
if __name__ == "__main__":
    inspect_all()   
    
        
    
    