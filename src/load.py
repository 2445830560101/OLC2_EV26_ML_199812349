import json
from pathlib import Path
import pandas as pd

from .config import DATA

def load_raw() -> dict:
    raw = {}
    for f in ["games", "pacman_states", "ghost_states",
              "game_events", "game_metadata"]:
        path = DATA / f"{f}.csv"
        if not path.exists():
            raise FileNotFoundError(f"No existe {path}")
        raw[f] = pd.read_csv(path, encoding="utf-8")

    maze_path = DATA / "maze_layouts.json"
    if not maze_path.exists():
        raise FileNotFoundError(f"No existe {maze_path}")
    with open(maze_path, encoding="utf-8") as fh:
        raw["maze_layouts"] = json.load(fh)

    return raw


def audit_sources(raw: dict) -> dict:
    report = {}
    for name, df in raw.items():
        if isinstance(df, dict):
            report[name] = {"n_mapas": len(df.get("mapas", []))}
            continue
        report[name] = {
            "filas": len(df),
            "columnas": list(df.columns),
            "nulos_totales": int(df.isna().sum().sum()),
            "duplicados_exactos": int(df.duplicated().sum()),
        }
    return report