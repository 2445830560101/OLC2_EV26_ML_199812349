import numpy as np
import pandas as pd

from .config import LABEL, KEY, GROUP, DIRS_VALID

_NUM_RE = r"[-+]?\d*\.?\d+"


def to_number(series: pd.Series) -> pd.Series:
    """Extrae el primer número de cada celda. '6 bloques' -> 6.0, '' -> NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    extracted = series.astype(str).str.extract(rf"({_NUM_RE})", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def to_bool01(series: pd.Series) -> pd.Series:
    """Mapea 'Sí'/'No'/'1'/'0'/True/False -> 1/0/NaN."""
    def conv(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip().lower()
        if s in {"1", "si", "sí", "true", "yes", "s"}:
            return 1
        if s in {"0", "no", "false", "n"}:
            return 0
        return np.nan
    return series.map(conv).astype("Float64")


def normalize_direction(series: pd.Series) -> pd.Series:
    """' o ', 'E', 'norte' -> 'O', 'E', 'N' o NaN."""
    s = series.astype(str).str.strip().str.upper()
    s = s.replace({"NORTE": "N", "SUR": "S", "ESTE": "E", "OESTE": "O"})
    return s.where(s.isin(DIRS_VALID), np.nan)


def normalize_fantasma(series: pd.Series) -> pd.Series:
    """' Blinky ' / 'BLINKY' -> 'blinky'."""
    return series.astype(str).str.strip().str.lower()


def normalize_estado_fantasma(series: pd.Series) -> pd.Series:
    """
    'vulnerable' -> 1, 'normal' -> 0, otro -> NaN.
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
    return series.map(conv).astype("Float64")


def clean_pacman_states(df: pd.DataFrame, maze_sizes: dict) -> pd.DataFrame:
    """
    Reglas:
      - deduplicar por (partida_id, turno)
      - direccion normalizada
      - columnas numéricas con texto -> número
      - booleanos mixtos -> 0/1
      - dominio: vidas, puntuacion, comida, pildoras, tiempo_poder
      - coordenadas contra el mapa real (maze_sizes)
      - dist_comida / dist_pildora: -1 es válido, < -1 es error
    """
    df = df.copy()

    # 1. Dirección
    df["direccion"] = normalize_direction(df["direccion"])

    # 2. Numéricas con texto mezclado
    for col in ["pacman_x", "pacman_y", "vidas", "puntuacion",
                "comida_restante", "pildoras_restantes", "tiempo_poder",
                "dist_comida", "dist_pildora", "movimientos_validos",
                "dist_min_registrada", "fantasmas_cercanos"]:
        if col in df.columns:
            df[col] = to_number(df[col])

    # 3. Booleanos
    for col in ["poder_activo", LABEL]:
        if col in df.columns:
            df[col] = to_bool01(df[col])

    # 4. Reglas de dominio (centinelas inválidos)
    df.loc[(df["vidas"] < 0) | (df["vidas"] > 5), "vidas"] = np.nan
    df.loc[(df["puntuacion"] < 0) | (df["puntuacion"] > 1e6), "puntuacion"] = np.nan
    df.loc[(df["comida_restante"] < 0) | (df["comida_restante"] > 200),
           "comida_restante"] = np.nan
    df.loc[(df["pildoras_restantes"] < 0) | (df["pildoras_restantes"] > 4),
           "pildoras_restantes"] = np.nan
    df.loc[(df["tiempo_poder"] < 0) | (df["tiempo_poder"] > 50),
           "tiempo_poder"] = np.nan

    # 5. Coordenadas contra el mapa real
    for mid, (w, h) in (maze_sizes or {}).items():
        mask = df["mapa_id"] == mid
        df.loc[mask & ((df["pacman_x"] < 0) | (df["pacman_x"] >= w)),
               "pacman_x"] = np.nan
        df.loc[mask & ((df["pacman_y"] < 0) | (df["pacman_y"] >= h)),
               "pacman_y"] = np.nan

    # 6. dist_*: -1 es válido; < -1 es error
    for col in ["dist_comida", "dist_pildora"]:
        df.loc[df[col] < -1, col] = np.nan

    # 7. Deduplicar por clave
    df = df.drop_duplicates(subset=KEY, keep="first")

    # 8. Descartar filas sin etiqueta o sin clave
    df = df.dropna(subset=KEY + [LABEL])
    df[LABEL] = df[LABEL].astype(int)

    # 9. Imputación básica (será reemplazada por SimpleImputer en el Pipeline,
    #    pero aquí dejamos imputación por mediana para auditoría del CSV)
    num_cols = ["pacman_x", "pacman_y", "vidas", "puntuacion",
                "comida_restante", "pildoras_restantes", "tiempo_poder"]
    for c in num_cols:
        if c in df.columns and df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    return df.reset_index(drop=True)


def clean_ghost_states(df: pd.DataFrame, maze_sizes: dict) -> pd.DataFrame:
    """
    Reglas:
      - normalizar 'fantasma' -> 'blinky'
      - mapear 'estado_fantasma' -> 'vulnerable' (0/1)
      - renombrar ghost_x/ghost_y -> x/y (compatibilidad con features)
      - coordenadas contra el mapa
      - deduplicar por (partida_id, turno, fantasma)
    """
    df = df.copy()

    df["fantasma"] = normalize_fantasma(df["fantasma"])
    df["vulnerable"] = normalize_estado_fantasma(df["estado_fantasma"])

    # Renombrar para compatibilidad con features.py
    if "ghost_x" in df.columns:
        df = df.rename(columns={"ghost_x": "x", "ghost_y": "y"})

    for col in ["x", "y"]:
        if col in df.columns:
            df[col] = to_number(df[col])

    # Validar coordenadas contra el mapa
    if "mapa_id" not in df.columns:
        # ghost_states no trae mapa_id; hay que unirlo desde pacman_states
        pass
    else:
        for mid, (w, h) in (maze_sizes or {}).items():
            mask = df["mapa_id"] == mid
            df.loc[mask & ((df["x"] < 0) | (df["x"] >= w)), "x"] = np.nan
            df.loc[mask & ((df["y"] < 0) | (df["y"] >= h)), "y"] = np.nan

    # Deduplicar por clave
    df = df.drop_duplicates(subset=KEY + ["fantasma"], keep="first")
    return df.reset_index(drop=True)


def clean_games(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reglas:
      - deduplicar por partida_id
      - agresividad: nulos -> NaN (imputar después, solo en train)
      - EXCLUIR columnas con fuga o identificadores:
          turnos_finales, puntuacion_final, vidas_finales,
          resultado_final, semilla_simulacion
      - mantener observables: estrategia, prob_mov_fantasma, agresividad,
                               vidas_iniciales, mapa_id
    """
    df = df.copy()
    df = df.drop_duplicates(subset=[GROUP], keep="first")

    if "agresividad" in df.columns:
        df["agresividad"] = to_number(df["agresividad"])
        df.loc[(df["agresividad"] < 0) | (df["agresividad"] > 1),
               "agresividad"] = np.nan

    if "prob_mov_fantasma" in df.columns:
        df["prob_mov_fantasma"] = to_number(df["prob_mov_fantasma"])
        df.loc[(df["prob_mov_fantasma"] < 0) | (df["prob_mov_fantasma"] > 1),
               "prob_mov_fantasma"] = np.nan

    if "vidas_iniciales" in df.columns:
        df["vidas_iniciales"] = to_number(df["vidas_iniciales"])
        df.loc[(df["vidas_iniciales"] < 1) | (df["vidas_iniciales"] > 5),
               "vidas_iniciales"] = np.nan

    # Excluir columnas con fuga o identificadores
    drop = ["turnos_finales", "puntuacion_final", "vidas_finales",
            "resultado_final", "semilla_simulacion"]
    df = df.drop(columns=[c for c in drop if c in df.columns])

    return df.reset_index(drop=True)


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reglas:
      - deduplicar por (partida_id, evento_id)
      - turno_evento: rango
      - actor: strip + lower
    """
    df = df.copy()
    df = df.drop_duplicates(subset=[GROUP, "evento_id"], keep="first")

    if "turno_evento" in df.columns:
        df["turno_evento"] = to_number(df["turno_evento"])
        df.loc[(df["turno_evento"] < 0) | (df["turno_evento"] > 500),
               "turno_evento"] = np.nan

    if "actor" in df.columns:
        df["actor"] = df["actor"].astype(str).str.strip().str.lower()

    if "evento" in df.columns:
        df["evento"] = df["evento"].astype(str).str.strip().str.lower()

    return df.reset_index(drop=True)


def clean_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reglas:
      - deduplicar por partida_id
      - strip en columnas de texto
      - codigo_sesion y ruido_aleatorio son metadatos, NO predictores
    """
    df = df.copy()
    df = df.drop_duplicates(subset=[GROUP], keep="first")

    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()

    if "volumen" in df.columns:
        df["volumen"] = to_number(df["volumen"])
        df.loc[(df["volumen"] < 0) | (df["volumen"] > 100), "volumen"] = np.nan

    return df.reset_index(drop=True)