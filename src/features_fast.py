from collections import deque
from functools import lru_cache
import hashlib
import numpy as np
import pandas as pd

from .config import ART, KEY
from .integrate import integrate
from .clean_all import clean_all
from .validate import load_all


# ----------------------------------------------------------------------
# Parseo de mapas
# ----------------------------------------------------------------------

def parse_maze(filas):
    """
    filas: lista de strings (formato del JSON real).
    Devuelve matriz bool (True = transitable).
    """
    H = len(filas)
    W = len(filas[0])
    t = np.zeros((H, W), dtype=bool)
    for y, fila in enumerate(filas):
        for x, c in enumerate(fila):
            t[y, x] = (c != "#")
    return t


def build_maze_index(maze_layouts):
    """{mapa_id: np.ndarray bool}."""
    return {m["mapa_id"]: parse_maze(m["filas"])
            for m in maze_layouts["mapas"]}

_MAT_BYTES_CACHE = {}


def _maze_bytes(mat: np.ndarray) -> bytes:
    key = id(mat)
    if key not in _MAT_BYTES_CACHE:
        _MAT_BYTES_CACHE[key] = mat.tobytes()
    return _MAT_BYTES_CACHE[key]


@lru_cache(maxsize=None)
def _bfs_cached(maze_hash: str, sx: int, sy: int, gx: int, gy: int,
                maze_shape: tuple, maze_bytes: bytes) -> int:
    """
    BFS real, memoizado por (hash, start, goal, shape, bytes).
    Devuelve -1 si inalcanzable.
    """
    H, W = maze_shape
    transitable = np.frombuffer(maze_bytes, dtype=bool).reshape(H, W)
    if not (0 <= sx < W and 0 <= sy < H and 0 <= gx < W and 0 <= gy < H):
        return -1
    if not transitable[sy, sx] or not transitable[gy, gx]:
        return -1
    if (sx, sy) == (gx, gy):
        return 0
    q = deque([(sx, sy, 0)])
    seen = {(sx, sy)}
    while q:
        cx, cy, d = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < W and 0 <= ny < H and transitable[ny, nx] and (nx, ny) not in seen:
                if (nx, ny) == (gx, gy):
                    return d + 1
                seen.add((nx, ny))
                q.append((nx, ny, d + 1))
    return -1


def bfs_distance(maze_index, mapa_id, start, goal):
    """Wrapper público. Devuelve np.inf si inalcanzable."""
    mat = maze_index.get(mapa_id)
    if mat is None or start is None or goal is None:
        return np.inf
    sx, sy = int(start[0]), int(start[1])
    gx, gy = int(goal[0]), int(goal[1])
    d = _bfs_cached(hashlib.md5(mat.tobytes()).hexdigest(),
                    sx, sy, gx, gy, mat.shape, _maze_bytes(mat))
    return np.inf if d < 0 else d


def compute_features(pacman_df: pd.DataFrame,
                     ghosts_df: pd.DataFrame,
                     maze_index: dict) -> pd.DataFrame:
    """
    pacman_df: integrado, 1 fila por (partida_id, turno).
    ghosts_df: limpio, N filas por estado (con x, y, vulnerable).
    """
    df = pacman_df.copy()
    df["turno"] = df["turno"].astype(int)

    ghosts = ghosts_df[["partida_id", "turno", "fantasma",
                        "x", "y", "vulnerable"]].dropna(subset=["x", "y"]).copy()
    merged = ghosts.merge(
        df[["partida_id", "turno", "mapa_id", "pacman_x", "pacman_y"]],
        on=["partida_id", "turno"], how="inner",
    )

    # Manhattan
    merged["manhattan"] = (
        (merged["pacman_x"] - merged["x"]).abs()
        + (merged["pacman_y"] - merged["y"]).abs()
    )

    # BFS memoizado
    merged["bfs"] = [
        bfs_distance(maze_index, m, (px, py), (gx, gy))
        if not (pd.isna(px) or pd.isna(py) or pd.isna(gx) or pd.isna(gy))
        else np.inf
        for m, px, py, gx, gy in zip(
            merged["mapa_id"], merged["pacman_x"], merged["pacman_y"],
            merged["x"], merged["y"],
        )
    ]

    # Agregados por estado
    agg = merged.groupby(KEY).agg(
        g_manhattan_min=("manhattan", "min"),
        g_manhattan_mean=("manhattan", "mean"),
        g_bfs_min=("bfs", "min"),
        g_bfs_mean=("bfs", "mean"),
        g_n_vuln=("vulnerable", "sum"),
        g_n=("fantasma", "count"),
    ).reset_index()
    agg["g_n_no_vuln"] = agg["g_n"] - agg["g_n_vuln"]
    for c in ("g_bfs_min", "g_bfs_mean"):
        agg[c] = agg[c].replace([np.inf], np.nan)

    df = df.merge(agg, on=KEY, how="left")

    # Amenazas cercanas (no vulnerables a <=3 BFS)
    near = (
        merged.assign(near=lambda d: (d["bfs"] <= 3) & (d["vulnerable"] == 0))
        .groupby(KEY)["near"].sum()
    )
    df["n_amenazas_3"] = (
        near.reindex(df.set_index(KEY).index, fill_value=0).values
    )

    # BFS mínimo a fantasma no vulnerable
    no_vuln = merged[merged["vulnerable"] == 0]
    df["bfs_min_no_vuln"] = (
        no_vuln.groupby(KEY)["bfs"].min()
        .reindex(df.set_index(KEY).index, fill_value=np.nan).values
    )
    df["bfs_min_no_vuln"] = df["bfs_min_no_vuln"].replace([np.inf], np.nan)

    # Vecinos transitables
    def count_free(row):
        t = maze_index.get(row["mapa_id"])
        if t is None or pd.isna(row["pacman_x"]) or pd.isna(row["pacman_y"]):
            return np.nan
        x, y = int(row["pacman_x"]), int(row["pacman_y"])
        H, W = t.shape
        return int(sum(
            0 <= x + dx < W and 0 <= y + dy < H and t[y + dy, x + dx]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ))
    df["vecinos_transitables"] = df.apply(count_free, axis=1)

    # Proporción de comida
    df["prop_comida"] = df["comida_restante"] / 200.0

    # dist_*_safe: -1 -> NaN
    df["dist_comida_safe"] = df["dist_comida"].where(df["dist_comida"] >= 0, np.nan)
    df["dist_pildora_safe"] = df["dist_pildora"].where(df["dist_pildora"] >= 0, np.nan)

    return df

if __name__ == "__main__":
    raw = load_all()
    limpios = clean_all(raw)
    integrated = pd.read_parquet(ART / "integrated_states.parquet")
    maze_index = build_maze_index(raw["maze_layouts"])

    print("\n=== Ingeniería de características ===")
    feat = compute_features(integrated, limpios["ghost_states"], maze_index)

    out = ART / "features.parquet"
    feat.to_parquet(out, index=False)

    print(f"Dataset con features: {feat.shape} -> {out}")
    print("\nNuevas columnas:")
    for c in ["g_manhattan_min", "g_manhattan_mean", "g_bfs_min", "g_bfs_mean",
              "g_n_vuln", "g_n_no_vuln", "n_amenazas_3", "bfs_min_no_vuln",
              "vecinos_transitables", "prop_comida",
              "dist_comida_safe", "dist_pildora_safe"]:
        if c in feat.columns:
            nn = feat[c].notna().sum()
            print(f"  {c}: {nn}/{len(feat)} no nulos, "
                  f"media={feat[c].mean():.3f}")