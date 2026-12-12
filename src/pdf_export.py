import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


def export_results_pdf(models: dict) -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # Página 1: tabla comparativa
        rows = []
        for name, info in models.items():
            m = info.get("metrics", {})
            rows.append({
                "modelo": name,
                "accuracy": m.get("accuracy"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "roc_auc": m.get("roc_auc"),
                "threshold": m.get("threshold"),
            })
        df = pd.DataFrame(rows).round(3)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.table(cellText=df.values, colLabels=df.columns, loc="center")
        ax.set_title("GhostPredict — Comparativa de modelos")
        pdf.savefig(fig)
        plt.close(fig)

        # Páginas de matriz de confusión
        for name, info in models.items():
            cm = info.get("metrics", {}).get("confusion")
            if cm is None:
                continue
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=14)
            ax.set_xlabel("Predicho")
            ax.set_ylabel("Real")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["0", "1"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"])
            ax.set_title(f"Matriz de confusión — {name}")
            pdf.savefig(fig)
            plt.close(fig)

    buf.seek(0)
    return buf.getvalue()