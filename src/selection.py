import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit

from .config import ART, RANDOM_STATE, LABEL, GROUP


# Features candidatas (numéricas y categóricas)
NUM_COLS = [
    "pacman_x", "pacman_y", "vidas", "puntuacion",
    "comida_restante", "pildoras_restantes", "tiempo_poder",
    "poder_activo", "dist_comida_safe", "dist_pildora_safe",
    "movimientos_validos", "dist_min_registrada", "fantasmas_cercanos",
    "g_manhattan_min", "g_manhattan_mean", "g_bfs_min", "g_bfs_mean",
    "g_n_no_vuln", "g_n_vuln", "n_amenazas_3", "bfs_min_no_vuln",
    "vecinos_transitables", "prop_comida", "n_eventos_t",
    "prob_mov_fantasma", "agresividad", "vidas_iniciales",
]
CAT_COLS = ["mapa_id", "direccion", "estrategia"]


def build_selection_report(df_train: pd.DataFrame, top_k: int = 15) -> pd.DataFrame:
    """Construye un reporte de selección de features basado en correlación,
    información mutua y importancia de RF."""
    y = df_train[LABEL].astype(int)

    num_cols = [c for c in NUM_COLS if c in df_train.columns]
    cat_cols = [c for c in CAT_COLS if c in df_train.columns]

    num_df = df_train[num_cols].copy()
    num_df = num_df.fillna(num_df.median(numeric_only=True))

    # Correlación con la etiqueta
    corr = num_df.corrwith(y).abs()

    # Mutual information
    mi = pd.Series(
        mutual_info_classif(num_df, y, random_state=RANDOM_STATE),
        index=num_cols,
    )

    # RF importance sobre numéricas + categóricas OHE
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    X = pre.fit_transform(df_train[num_cols + cat_cols])
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X, y)

    feat_names = list(num_cols) + list(
        pre.named_transformers_["cat"].named_steps["ohe"]
        .get_feature_names_out(cat_cols)
    )
    rf_imp = pd.Series(rf.feature_importances_, index=feat_names)

    rep = pd.DataFrame({
        "variable": num_cols,
        "correlacion_etiqueta": corr.reindex(num_cols).values,
        "mutual_info": mi.reindex(num_cols).values,
        "rf_importance": [rf_imp.get(c, 0.0) for c in num_cols],
    }).sort_values("mutual_info", ascending=False)

    # Decisión: top_k por mutual_info
    rep["decision"] = "descartar"
    rep.loc[rep.index[:top_k], "decision"] = "conservar"

    return rep


def split_train_only(df: pd.DataFrame) -> pd.DataFrame:
    """Replica el split de train para no usar val/test en selección."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_STATE)
    tr_idx, _ = next(gss.split(df, groups=df[GROUP]))
    return df.iloc[tr_idx].reset_index(drop=True)


if __name__ == "__main__":
    feat = pd.read_parquet(ART / "features.parquet")
    train_df = split_train_only(feat)

    print(f"Train para selección: {len(train_df)} filas")
    rep = build_selection_report(train_df, top_k=15)
    rep.to_csv(ART / "feature_selection_report.csv", index=False)

    print("\n=== Reporte de selección ===")
    print(rep.to_string(index=False))
    print(f"\nConservadas: {(rep['decision'] == 'conservar').sum()}")
    print(f"Descartadas: {(rep['decision'] == 'descartar').sum()}")
