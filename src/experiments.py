import time
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score

from .config import ART, RANDOM_STATE, LABEL, GROUP
from .train import (
    split_by_group, make_models, evaluate,
    NUM_COLS as NUM_COLS_E4, CAT_COLS,
)
from .selection import build_selection_report, split_train_only



# Definición de etapas


# Etapa 1: features crudas (sin ingeniería)
NUM_COLS_E1 = [
    "pacman_x", "pacman_y", "vidas", "puntuacion",
    "comida_restante", "pildoras_restantes", "tiempo_poder",
    "poder_activo", "movimientos_validos",
    "fantasmas_cercanos", "dist_comida_safe", "dist_pildora_safe",
]
CAT_COLS_E1 = ["mapa_id"]

# Etapa 2: + limpieza ampliada
NUM_COLS_E2 = NUM_COLS_E1
CAT_COLS_E2 = ["mapa_id", "direccion", "estrategia"]

# Etapa 3: + selección top-15
# (se calcula dinámicamente)

# Etapa 4: + ingeniería completa
NUM_COLS_E4_FINAL = NUM_COLS_E4  # ya definido en train.py
CAT_COLS_E4_FINAL = CAT_COLS


def build_pre(num_cols, cat_cols, scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])


def run_stage(df, num_cols, cat_cols, etapa_name, split):
    """Entrena los 3 modelos en una etapa y devuelve filas de resultados."""
    train, val, test = split
    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]

    X_tr = train[num_cols + cat_cols]
    y_tr = train[LABEL].astype(int)
    X_val = val[num_cols + cat_cols]
    y_val = val[LABEL].astype(int)
    X_te = test[num_cols + cat_cols]
    y_te = test[LABEL].astype(int)

    rows = []
    for name, cfg in make_models().items():
        pipe = Pipeline([
            ("pre", build_pre(num_cols, cat_cols, cfg["scale"])),
            ("clf", cfg["est"]),
        ])
        # Para simplificar, entrenamos con los mejores params por defecto
        # (en producción usarías GridSearchCV; aquí es para comparar etapas)
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        fit_time = time.time() - t0

        prob_val = pipe.predict_proba(X_val)[:, 1]
        best_thr, best_f1 = 0.5, -1.0
        for thr in np.arange(0.10, 0.90, 0.05):
            f1v = f1_score(y_val, (prob_val >= thr).astype(int), zero_division=0)
            if f1v > best_f1:
                best_f1, best_thr = f1v, thr

        prob_te = pipe.predict_proba(X_te)[:, 1]
        pred_te = (prob_te >= best_thr).astype(int)
        m = evaluate(y_te, pred_te, prob_te)

        rows.append({
            "etapa": etapa_name,
            "modelo": name,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "roc_auc": m["roc_auc"],
            "threshold": best_thr,
            "fit_time_s": fit_time,
            "n_features": len(num_cols) + len(cat_cols),
        })

    return rows, (pipe, test, y_te, prob_te, best_thr)  # último modelo para errores


def errors_by_group(df_test, y_pred, group_col, y_true_col=LABEL):
    rows = []
    for g, sub in df_test.assign(_pred=y_pred).groupby(group_col):
        if len(sub) == 0:
            continue
        tn, fp, fn, tp = confusion_matrix(
            sub[y_true_col].astype(int), sub["_pred"].astype(int), labels=[0, 1]
        ).ravel()
        rows.append({
            group_col: g, "n": len(sub),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "FP_rate": fp / max(tn + fp, 1),
            "FN_rate": fn / max(fn + tp, 1),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
        })
    return pd.DataFrame(rows)


def main():
    feat = pd.read_parquet(ART / "features.parquet")
    split = split_by_group(feat)

    # Selección top-15 (sobre train)
    train_only = split[0]
    sel_rep = build_selection_report(train_only, top_k=15)
    sel_top = sel_rep.loc[sel_rep["decision"] == "conservar", "variable"].tolist()

    print("=== 4 experimentos con particiones constantes ===")
    all_rows = []

    # Etapa 1
    rows, _ = run_stage(feat, NUM_COLS_E1, CAT_COLS_E1, "1_crudo", split)
    all_rows += rows
    print(f"  Etapa 1 completada: {len(rows)} modelos")

    # Etapa 2
    rows, _ = run_stage(feat, NUM_COLS_E2, CAT_COLS_E2, "2_limpieza", split)
    all_rows += rows
    print(f"  Etapa 2 completada: {len(rows)} modelos")

    # Etapa 3: selección top-15
    rows, _ = run_stage(feat, sel_top, CAT_COLS_E2, "3_seleccion", split)
    all_rows += rows
    print(f"  Etapa 3 completada: {len(rows)} modelos")

    # Etapa 4: ingeniería completa
    rows, last = run_stage(feat, NUM_COLS_E4_FINAL, CAT_COLS_E4_FINAL,
                           "4_ingenieria", split)
    all_rows += rows
    print(f"  Etapa 4 completada: {len(rows)} modelos")

    exp_df = pd.DataFrame(all_rows)
    exp_df.to_csv(ART / "experimentos.csv", index=False)

    print("\n=== Tabla comparativa (F1 por etapa/modelo) ===")
    pivot = exp_df.pivot_table(
        index=["etapa", "modelo"], values=["f1", "roc_auc"]
    ).round(3)
    print(pivot)

    # ---- Análisis de errores sobre el mejor modelo de la Etapa 4 ----
    pipe, test, y_te, prob_te, thr = last
    pred_te = (prob_te >= thr).astype(int)

    err_map = errors_by_group(test, pred_te, "mapa_id")
    err_map.to_csv(ART / "errors_by_map.csv", index=False)
    print("\n=== Errores por mapa ===")
    print(err_map.round(3).to_string(index=False))

    err_dir = errors_by_group(test.dropna(subset=["direccion"]),
                              pred_te[test["direccion"].notna().values],
                              "direccion")
    err_dir.to_csv(ART / "errors_by_direction.csv", index=False)
    print("\n=== Errores por dirección ===")
    print(err_dir.round(3).to_string(index=False))

    # ---- Evaluación "privada" (sin reajuste, sobre test) ----
    private_metrics = evaluate(y_te, pred_te, prob_te)
    private_metrics["threshold"] = thr
    private_metrics["modelo"] = "rf_etapa4"
    pd.DataFrame([private_metrics]).to_csv(ART / "private_metrics.csv", index=False)
    print("\n=== Métricas finales (sin reajuste) ===")
    print({k: v for k, v in private_metrics.items() if k != "confusion"})


if __name__ == "__main__":
    main()