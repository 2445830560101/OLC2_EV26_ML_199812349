import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import DATA, ART

def load_all():
    """Carga las 5 tablas y JSON de mapas sin limpiar."""
    raw={}
    for f in ["games","pacman_states","ghost_states","game_events","game_metadata"]:
        raw[f] = pd.read_csv(DATA / f"{f}.csv", encoding="utf-8")
    with open(DATA / "maze_layouts.json",encoding="utf-8") as fh:
        raw["maze_layouts"] = json.load(fh)
    return raw

def maze_ids(maze_layouts):
    """Devuelve el set de mapa_id declarados en el JSON."""
    return {m["mapa_id"] for m in maze_layouts.get("mapas", [])}

def maze_sizes(maze_layouts):
    """Devuelve un diccionario con las dimensiones de cada mapa."""
    return {m["mapa_id"]: (m["ancho"], m["alto"]) for m in maze_layouts.get("mapas", [])}

def normalize_fantasma(s: pd.Series) -> pd.Series:   
    """Blinky / blinky / ' BLINKY ' -> 'blinky'."""
    return s.astype(str).str.strip().str.lower()

def normalize_estado(s: pd.Series) -> pd.Series:
    """
    Mapea el estado del fantasma:
      'vulnerable' -> 1
      'normal'     -> 0
      otro         -> NaN
    """
    def conv(v):
        if pd.isna(v):
            return np.nan
        t = str(v).strip().lower()
        if t in {"vulnerable", "vuln", "si", "sí", "1", "true"}:
            return 1
        if t in {"normal", "no", "0", "false"}:
            return 0
        return np.nan
    return s.map(conv).astype("Float64")


def check_referential_integrity(raw: dict) -> dict:
    games = raw["games"]
    pac   = raw["pacman_states"]
    gho   = raw["ghost_states"]
    ev    = raw["game_events"]
    meta  = raw["game_metadata"]
    maze  = raw["maze_layouts"]

    # IDs por fuente
    games_ids = set(games["partida_id"].dropna().unique())
    pac_ids   = set(pac["partida_id"].dropna().unique())
    gho_ids   = set(gho["partida_id"].dropna().unique())
    ev_ids    = set(ev["partida_id"].dropna().unique())
    meta_ids  = set(meta["partida_id"].dropna().unique())

    # Cardinalidad de fantasmas por estado
    gho_norm = gho.copy()
    gho_norm["fantasma_norm"] = normalize_fantasma(gho_norm["fantasma"])
    ghosts_per_state = (
        gho_norm.groupby(["partida_id", "turno"])["fantasma_norm"]
        .nunique()
    )
    estados_sin_4 = int((ghosts_per_state != 4).sum())
    estados_totales = int(ghosts_per_state.shape[0])

    # mapa_id válido
    valid_mazes = maze_ids(maze)
    pac_mapas = set(pac["mapa_id"].dropna().unique())
    invalid_mapas = sorted(pac_mapas - valid_mazes)

    # Coordenadas fuera del mapa declarado
    sizes = maze_sizes(maze)
    coord_invalidas = 0
    if "pacman_x" in pac.columns and "pacman_y" in pac.columns:
        px = pd.to_numeric(pac["pacman_x"], errors="coerce")
        py = pd.to_numeric(pac["pacman_y"], errors="coerce")
        for mid, (w, h) in sizes.items():
            mask = pac["mapa_id"] == mid
            coord_invalidas += int(
                ((px[mask] < 0) | (px[mask] >= w) |
                 (py[mask] < 0) | (py[mask] >= h)).sum()
            )

    dups_pac = int(pac.duplicated(subset=["partida_id", "turno"]).sum())
    dups_gho = int(gho.duplicated(subset=["partida_id", "turno", "fantasma"]).sum())
    dups_meta = int(meta.duplicated(subset=["partida_id"]).sum())
    dups_games = int(games.duplicated(subset=["partida_id"]).sum())

    return {
        "partidas_en_games": len(games_ids),
        "partidas_en_pacman_states": len(pac_ids),
        "partidas_en_ghost_states": len(gho_ids),
        "partidas_en_events": len(ev_ids),
        "partidas_en_metadata": len(meta_ids),
        "pacman_sin_game": len(pac_ids - games_ids),
        "ghost_sin_game": len(gho_ids - games_ids),
        "events_sin_game": len(ev_ids - games_ids),
        "metadata_sin_game": len(meta_ids - games_ids),
        "games_sin_pacman": len(games_ids - pac_ids),
        "games_sin_metadata": len(games_ids - meta_ids),
        "mapa_ids_invalidos": invalid_mapas,
        "estados_totales_en_ghost": estados_totales,
        "estados_con_menos_de_4_fantasmas": estados_sin_4,
        "coordenadas_pacman_invalidas": coord_invalidas,
        "duplicados_pacman_por_clave": dups_pac,
        "duplicados_ghost_por_clave": dups_gho,
        "duplicados_metadata_por_partida": dups_meta,
        "duplicados_games_por_partida": dups_games,
    }

def run_validation(raw: dict = None) -> dict:
    if raw is None:
        raw = load_all()

    checks = check_referential_integrity(raw)

    print("=== Integridad referencial ===")
    for k, v in checks.items():
        print(f"  {k}: {v}")

    out = ART / "integration_checks.csv"
    pd.DataFrame([checks]).to_csv(out, index=False)
    print(f"\nReporte escrito en {out}")
    return checks


if __name__ == "__main__":
    run_validation()