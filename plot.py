import os
import csv
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(__file__)


def load_r2(path):
    portfolios, r2_ff, r2_ppca, delta = [], [], [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            portfolios.append(row["portfolio"])
            r2_ff.append(float(row["r2_ff"]))
            r2_ppca.append(float(row["r2_ppca"]))
            delta.append(float(row["delta"]))
    return (
        np.array(portfolios),
        np.array(r2_ff, float),
        np.array(r2_ppca, float),
        np.array(delta, float),
    )


def load_corr(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append([float(row["Mkt-RF"]), float(row["SMB"]), float(row["HML"])])
    return np.asarray(rows, float)


def load_latent(path):
    dates, zs = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c for c in reader.fieldnames if c != "date"]
        for row in reader:
            dates.append(datetime.strptime(row["date"], "%Y-%m"))
            zs.append([float(row[c]) for c in cols])
    return dates, np.asarray(zs, float)


def plot_corr(corr_mat, out_path):
    k = corr_mat.shape[0]
    fig, ax = plt.subplots()
    im = ax.imshow(corr_mat, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(3))
    ax.set_yticks(np.arange(k))
    ax.set_xticklabels(["Mkt-RF", "SMB", "HML"])
    ax.set_yticklabels([f"z{i+1}" for i in range(k)])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(k):
        for j in range(3):
            ax.text(j, i, f"{corr_mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_r2(portfolios, r2_ff, r2_ppca, delta, out_path):
    order = np.argsort(delta)
    p = portfolios[order]
    ff = r2_ff[order]
    pp = r2_ppca[order]
    d = delta[order]
    x = np.arange(len(p))
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(max(8, len(p) * 0.4), 7), sharex=True
    )
    w = 0.4
    ax1.bar(x - w / 2, ff, width=w, label="FF")
    ax1.bar(x + w / 2, pp, width=w, label="PPCA")
    ax1.legend()
    colors = np.where(d >= 0, "#2ca02c", "#d62728")
    ax2.bar(x, d, color=colors)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(p, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_latent(dates_tr, Z_tr, dates_te, Z_te, out_path):
    k = Z_tr.shape[1]
    fig, axes = plt.subplots(k, 1, figsize=(10, 2.5 * k), sharex=True)
    if k == 1:
        axes = [axes]
    for i in range(k):
        ax = axes[i]
        ax.plot(dates_tr, Z_tr[:, i], label="train")
        ax.plot(dates_te, Z_te[:, i], label="test")
        ax.set_ylabel(f"z{i+1}")
        if i == 0:
            ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    corr_csv = os.path.join(BASE_DIR, "ppca_ff_correlations.csv")
    if os.path.exists(corr_csv):
        corr_mat = load_corr(corr_csv)
        plot_corr(corr_mat, os.path.join(BASE_DIR, "ppca_ff_correlations_heatmap.png"))
    r2_csv = os.path.join(BASE_DIR, "oos_r2_by_portfolio.csv")
    if os.path.exists(r2_csv):
        p, ff, pp, d = load_r2(r2_csv)
        plot_r2(p, ff, pp, d, os.path.join(BASE_DIR, "oos_r2_by_portfolio.png"))
    ztr_csv = os.path.join(BASE_DIR, "latent_ppca_train.csv")
    zte_csv = os.path.join(BASE_DIR, "latent_ppca_test.csv")
    if os.path.exists(ztr_csv) and os.path.exists(zte_csv):
        dates_tr, Z_tr = load_latent(ztr_csv)
        dates_te, Z_te = load_latent(zte_csv)
        plot_latent(
            dates_tr,
            Z_tr,
            dates_te,
            Z_te,
            os.path.join(BASE_DIR, "latent_ppca_factors_time_series.png"),
        )


if __name__ == "__main__":
    main()

