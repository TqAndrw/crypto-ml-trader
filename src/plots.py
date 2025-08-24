import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_equity(trades_csv: str, out_png: str, title: str):
    df = pd.read_csv(trades_csv, parse_dates=[0], index_col=0)
    fig, ax = plt.subplots(2, 1, figsize=(10,6), sharex=True,
                           gridspec_kw={"height_ratios":[2,1]})

    # equity
    ax[0].plot(df.index, df["equity"], label="Equity", color="blue")
    ax[0].set_ylabel("Equity (normalized)")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    # drawdown
    ax[1].fill_between(df.index, df["drawdown"], 0, color="red", alpha=0.3)
    ax[1].set_ylabel("Drawdown")
    ax[1].grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    Path(out_png).parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")

if __name__ == "__main__":
    plot_equity("reports/trades_1h.csv", "reports/equity_1h.png", "Equity Curve (1h)")
    plot_equity("reports/trades_1d.csv", "reports/equity_1d.png", "Equity Curve (1d)")


def plot_confusion(preds_csv: str, out_png: str, title: str):
    df = pd.read_csv(preds_csv, parse_dates=[0], index_col=0)
    y_true, y_pred = df["y_true"], df["y_pred"]
    labels = [-1, 0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(4,4))
    disp.plot(cmap="Blues", ax=ax, values_format=".2f", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")

if __name__ == "__main__":
    # add after equity plots
    plot_confusion("reports/preds_1h.csv", "reports/confmat_1h.png", "Confusion Matrix (1h)")
    plot_confusion("reports/preds_1d.csv", "reports/confmat_1d.png", "Confusion Matrix (1d)")
