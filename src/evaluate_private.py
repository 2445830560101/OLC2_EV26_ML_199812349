import argparse
import json
import joblib
import pandas as pd
import numpy as np

from .config import ART, LABEL, GROUP, RANDOM_STATE
from .clean import clean_pacman_states, clean_ghost_states
from .features_fast import build_maze_index, compute_features
from .train import evaluate, split_by_group
from .experiments import errors_by_group


def load_model():
    return joblib.load(ART / "ghostpredict_models.joblib")


def evaluate_on_dataframe(df: pd.DataFrame, data: dict, model_name: str):
    model_info = data["models"][model_name]
    pipe = model_info["pipeline"]
    thr = model_info["metrics"]["threshold"]

    X = df[data["features_num"] + data["features_cat"]]
    y = df[LABEL].astype(int)
    prob = pipe.predict_proba(X)[:, 1]
    pred = (prob >= thr).astype(int)

    metrics = evaluate(y, pred, prob)
    metrics["threshold"] = thr
    metrics["modelo"] = model_name
    metrics["n"] = len(df)
    return metrics, pred, prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ART / "features.parquet"))
    parser.add_argument("--model", default="rf")
    parser.add_argument("--split", default="test",
                        choices=["test", "val", "all"],
                        help="Sobre qué partición evaluar (default: test)")
    args = parser.parse_args()

    data = load_model()
    df = pd.read_parquet(args.data)
    print(f"Filas totales: {len(df)}")

    # --- Aplicar split agrupado (mismo que en entrenamiento) ---
    if args.split != "all":
        train, val, test = split_by_group(df)
        if args.split == "test":
            df_eval = test
        elif args.split == "val":
            df_eval = val
        else:
            df_eval = df
        print(f"Partición: {args.split}  -> {len(df_eval)} filas")
        print(f"Partidas: {df_eval[GROUP].nunique()}")
    else:
        df_eval = df
        print(f"ATENCIÓN: evaluando sobre TODO el dataset "
              f"(incluye train, métricas infladas)")

    print(f"Modelo: {args.model}")
    print(f"Umbral: {data['models'][args.model]['metrics']['threshold']:.3f}")

    metrics, pred, prob = evaluate_on_dataframe(df_eval, data, args.model)

    print("\n=== Métricas (sin reajuste) ===")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"  {k}: {metrics[k]:.4f}")
    print(f"  confusion: {metrics['confusion']}")

    pd.DataFrame([metrics]).to_csv(ART / "private_metrics_formal.csv", index=False)
    print(f"\nMétricas guardadas en {ART / 'private_metrics_formal.csv'}")

    if "mapa_id" in df_eval.columns:
        err_map = errors_by_group(df_eval, pred, "mapa_id")
        err_map.to_csv(ART / "errors_by_map_private.csv", index=False)
        print("\nErrores por mapa:")
        print(err_map.round(3).to_string(index=False))


if __name__ == "__main__":
    main()