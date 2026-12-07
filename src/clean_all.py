import pandas as pd
import numpy as np

from .config import DATA, ART, GROUP
from .validate import load_all, maze_sizes, normalize_fantasma, normalize_estado
from .clean import (
    clean_pacman_states, clean_ghost_states, clean_games,
    clean_events, clean_metadata,
)


def _var_report(fuente: str, df_before: pd.DataFrame,
                df_after: pd.DataFrame) -> list[dict]:
    rows = []
    for c in df_before.columns:
        if c not in df_after.columns:
            rows.append({
                "fuente": fuente, "variable": c,
                "nulos_antes": int(df_before[c].isna().sum()),
                "nulos_despues": int(df_before[c].isna().sum()),
                "corregidos_o_descartados": 0,
                "motivo": "columna excluida (fuga/identificador)",
            })
            continue
        n_antes = int(df_before[c].isna().sum())
        n_desp = int(df_after[c].isna().sum())
        corregidos = int(df_before[c].notna().sum() - df_after[c].notna().sum())
        # motivo heurístico
        if corregidos > 0 and n_desp == 0:
            motivo = "corrección de dominio"
        elif corregidos > 0:
            motivo = "corrección parcial"
        elif n_desp > n_antes:
            motivo = "invalidación de valores fuera de rango"
        else:
            motivo = "sin cambios"
        rows.append({
            "fuente": fuente, "variable": c,
            "nulos_antes": n_antes,
            "nulos_despues": n_desp,
            "corregidos_o_descartados": corregidos,
            "motivo": motivo,
        })
    return rows

def _source_report(name: str, df_before: pd.DataFrame,
                   df_after: pd.DataFrame) -> dict:
    return {
        "fuente": name,
        "filas_antes": len(df_before),
        "filas_despues": len(df_after),
        "descartadas": len(df_before) - len(df_after),
        "nulos_antes": int(df_before.isna().sum().sum()),
        "nulos_despues": int(df_after.isna().sum().sum()),
        "duplicados_antes": int(df_before.duplicated().sum()),
        "duplicados_despues": int(df_after.duplicated().sum()),
    }

def clean_all(raw: dict = None):
    if raw is None:
        raw = load_all()

    sizes = maze_sizes(raw["maze_layouts"])

    # Ejecutar limpieza
    pac = clean_pacman_states(raw["pacman_states"], sizes)
    gho = clean_ghost_states(raw["ghost_states"], sizes)
    games = clean_games(raw["games"])
    events = clean_events(raw["game_events"])
    meta = clean_metadata(raw["game_metadata"])

    # Reportes
    source_rows = [
        _source_report("pacman_states", raw["pacman_states"], pac),
        _source_report("ghost_states",  raw["ghost_states"],  gho),
        _source_report("games",         raw["games"],         games),
        _source_report("game_events",   raw["game_events"],   events),
        _source_report("game_metadata", raw["game_metadata"], meta),
    ]
    source_rep = pd.DataFrame(source_rows)
    source_rep.to_csv(ART / "integration_report.csv", index=False)

    var_rows = []
    var_rows += _var_report("pacman_states", raw["pacman_states"], pac)
    var_rows += _var_report("ghost_states",  raw["ghost_states"],  gho)
    var_rows += _var_report("games",         raw["games"],         games)
    var_rows += _var_report("game_events",   raw["game_events"],   events)
    var_rows += _var_report("game_metadata", raw["game_metadata"], meta)
    var_rep = pd.DataFrame(var_rows)
    var_rep.to_csv(ART / "cleaning_report_variables.csv", index=False)

    print("=== Reporte por fuente ===")
    print(source_rep.to_string(index=False))
    print(f"\nReporte por variable: {len(var_rep)} filas")

    return {
        "pacman_states": pac,
        "ghost_states": gho,
        "games": games,
        "game_events": events,
        "game_metadata": meta,
        "maze_layouts": raw["maze_layouts"],
    }


if __name__ == "__main__":
    limpios = clean_all()
    print("\n=== Resumen de tablas limpias ===")
    for k, v in limpios.items():
        if isinstance(v, pd.DataFrame):
            print(f"  {k}: {v.shape}")