import pandas as pd
import numpy as np

from .config import ART, KEY, GROUP
from .clean_all import clean_all


def integrate(limpios: dict) -> pd.DataFrame:
    """
    limpios: salida de clean_all().
    """
    pac = limpios["pacman_states"].copy()
    gho = limpios["ghost_states"].copy()
    ev  = limpios["game_events"].copy()
    games = limpios["games"].copy()
    meta = limpios["game_metadata"].copy()

    # 1. Ancla: pacman_states
    df = pac.copy()
    print(f"  ancla: {df.shape}")

    # 2. Eventos: conteo por (partida_id, turno_evento) -> n_eventos_t
    if "turno_evento" in ev.columns:
        ev_agg = (
            ev.dropna(subset=["turno_evento"])
              .rename(columns={"turno_evento": "turno"})
              .groupby(KEY)
              .agg(n_eventos_t=("evento_id", "count"))
              .reset_index()
        )
        df = df.merge(ev_agg, on=KEY, how="left")
        df["n_eventos_t"] = df["n_eventos_t"].fillna(0).astype(int)
        print(f"  tras eventos: {df.shape}  (sin producto cartesiano)")

    # 3. Games: solo columnas observables (ya sin fuga)
    games_cols = [GROUP]
    for c in ["estrategia", "prob_mov_fantasma", "agresividad", "vidas_iniciales"]:
        if c in games.columns:
            games_cols.append(c)
    df = df.merge(games[games_cols], on=GROUP, how="left")
    print(f"  tras games: {df.shape}")

    # 4. Metadata: solo como metadatos (no predictores)
    meta_cols = [GROUP] + [c for c in meta.columns
                           if c != GROUP and c not in df.columns]
    # Excluir ruido_aleatorio, codigo_sesion (identificadores)
    meta_cols = [c for c in meta_cols
                 if c not in {"ruido_aleatorio", "codigo_sesion"}]
    df = df.merge(meta[meta_cols], on=GROUP, how="left")
    print(f"  tras metadata: {df.shape}")

    # 5. Fantasmas: conteo por estado (auditoría)
    gho_count = (
        gho.groupby(KEY)["fantasma"]
           .nunique()
           .reset_index(name="n_fantasmas")
    )
    df = df.merge(gho_count, on=KEY, how="left")
    print(f"  tras n_fantasmas: {df.shape}")

    # 6. Validación
    assert len(df) == len(pac), "La integración multiplicó filas"
    assert df[KEY].duplicated().sum() == 0, "Hay duplicados tras integración"

    # 7. Persistir
    out = ART / "integrated_states.parquet"
    df.to_parquet(out, index=False)
    print(f"\nDataset integrado: {df.shape} -> {out}")
    return df


if __name__ == "__main__":
    limpios = clean_all()
    print("\n=== Integración ===")
    integrated = integrate(limpios)
    print("\nColumnas resultantes:")
    for c in integrated.columns:
        print(f"  - {c}")