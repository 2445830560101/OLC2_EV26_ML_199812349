import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve,
)

from .config import ART, RANDOM_STATE, LABEL, GROUP


# Features (a ajustar según auditoría de dist_min_registrada)


NUM_COLS = [
    "pacman_x", "pacman_y", "vidas", "puntuacion",
    "comida_restante", "pildoras_restantes", "tiempo_poder",
    "poder_activo", "dist_comida_safe", "dist_pildora_safe",
    "movimientos_validos",    
    "fantasmas_cercanos",
    "g_manhattan_min", "g_manhattan_mean", "g_bfs_min", "g_bfs_mean",
    "g_n_no_vuln", "g_n_vuln", "n_amenazas_3", "bfs_min_no_vuln",
    "vecinos_transitables", "prop_comida", "n_eventos_t",
    "prob_mov_fantasma", "agresividad", "vidas_iniciales",
]
CAT_COLS = ["mapa_id", "direccion", "estrategia"]



# Preprocesador


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_COLS),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT_COLS),
    ])



# Modelos


def make_models():
    return {
        "logreg": {
            "est": LogisticRegression(max_iter=1000, class_weight="balanced",
                                      random_state=RANDOM_STATE),
            "grid": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
            "scale": True,
        },
        "dtree": {
            "est": DecisionTreeClassifier(class_weight="balanced",
                                          random_state=RANDOM_STATE),
            "grid": {
                "clf__max_depth": [3, 5, 8, 12, None],
                "clf__min_samples_leaf": [5, 20, 50],
                "clf__max_leaf_nodes": [None, 32, 128],
            },
            "scale": False,
        },
        "rf": {
            "est": RandomForestClassifier(class_weight="balanced",
                                          n_jobs=-1, random_state=RANDOM_STATE),
            "grid": {
                "clf__n_estimators": [100, 300],
                "clf__max_depth": [5, 10, None],
                "clf__max_leaf_nodes": [None, 64],
            },
            "scale": False,
        },
    }



# Split agrupado


def split_by_group(df: pd.DataFrame, seed: int = RANDOM_STATE):
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, tmp_idx = next(gss1.split(df, groups=df[GROUP]))
    tmp = df.iloc[tmp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss2.split(tmp, groups=tmp[GROUP]))
    return (
        df.iloc[tr_idx].reset_index(drop=True),
        tmp.iloc[val_idx].reset_index(drop=True),
        tmp.iloc[test_idx].reset_index(drop=True),
    )



# Métricas


def evaluate(y_true, y_pred, y_prob):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else np.nan,
        "confusion": confusion_matrix(y_true, y_pred).tolist(),
    }



# Entrenamiento


def train_all(df: pd.DataFrame):
    train, val, test = split_by_group(df)
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")
    print(f"Partidas: {train[GROUP].nunique()}/{val[GROUP].nunique()}/{test[GROUP].nunique()}")

    X_tr = train[NUM_COLS + CAT_COLS]
    y_tr = train[LABEL].astype(int)
    X_val = val[NUM_COLS + CAT_COLS]
    y_val = val[LABEL].astype(int)
    X_te = test[NUM_COLS + CAT_COLS]
    y_te = test[LABEL].astype(int)

    results = {}
    log = []

    # Baseline
    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    prob_base = baseline.predict_proba(X_te)[:, 1]
    pred_base = baseline.predict(X_te)
    base_m = evaluate(y_te, pred_base, prob_base)
    base_m["threshold"] = 0.5
    base_m["best_params"] = {"strategy": "most_frequent"}
    base_m["fit_time_s"] = 0.0
    results["baseline"] = {"pipeline": baseline, "metrics": base_m,
                           "prob_val": None, "prob_test": prob_base}
    log.append({"model": "baseline", **{k: base_m[k] for k in
               ("accuracy","precision","recall","f1","roc_auc","threshold","fit_time_s")}})
    print(f"\n[baseline] F1={base_m['f1']:.3f}  ROC-AUC={base_m['roc_auc']:.3f}")

    for name, cfg in make_models().items():
        pipe = Pipeline([
            ("pre", build_preprocessor(scale=cfg["scale"])),
            ("clf", cfg["est"]),
        ])
        gkf = GroupKFold(n_splits=3)
        gs = GridSearchCV(
            pipe, cfg["grid"],
            cv=gkf,  
            scoring="f1", n_jobs=-1,
        )
        t0 = time.time()
        gs.fit(X_tr, y_tr, groups=train[GROUP])
        fit_time = time.time() - t0

        prob_val = gs.predict_proba(X_val)[:, 1]
        best_thr, best_f1 = 0.5, -1.0
        for thr in np.arange(0.10, 0.90, 0.05):
            f1v = f1_score(y_val, (prob_val >= thr).astype(int), zero_division=0)
            if f1v > best_f1:
                best_f1, best_thr = f1v, thr

        prec, rec, thr_grid = precision_recall_curve(y_val, prob_val)

        prob_te = gs.predict_proba(X_te)[:, 1]
        pred_te = (prob_te >= best_thr).astype(int)
        metrics = evaluate(y_te, pred_te, prob_te)
        metrics["threshold"] = float(best_thr)
        metrics["best_params"] = gs.best_params_
        metrics["fit_time_s"] = float(fit_time)

        results[name] = {
            "pipeline": gs.best_estimator_,
            "metrics": metrics,
            "prob_val": prob_val,
            "prob_test": prob_te,
            "pr_curve": {"precision": prec, "recall": rec, "thresholds": thr_grid},
        }
        log.append({"model": name, **{k: metrics[k] for k in
                   ("accuracy","precision","recall","f1","roc_auc","threshold","fit_time_s")}})

        print(f"\n[{name}] best={gs.best_params_}")
        print(f"  thr={best_thr:.2f}  F1={metrics['f1']:.3f}  "
              f"ROC-AUC={metrics['roc_auc']:.3f}  fit={fit_time:.1f}s")
        print(classification_report(y_te, pred_te, digits=3))

    # Persistir
    payload = {
        "models": results,
        "features_num": NUM_COLS,
        "features_cat": CAT_COLS,
    }
    joblib.dump(payload, ART / "ghostpredict_models.joblib")
    pd.DataFrame(log).to_csv(ART / "experiments_log.csv", index=False)
    print(f"\nModelos guardados en {ART / 'ghostpredict_models.joblib'}")
    return results


if __name__ == "__main__":
    feat = pd.read_parquet(ART / "features.parquet")
    print("=== Entrenamiento ===")
    train_all(feat)