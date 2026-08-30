from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot, t


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "canadian_banks_complete_dataset.csv"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

BANKS = ["BMO", "BNS", "CM", "RY", "TD"]

GARCH_X_PARAMS = {
    "BMO": [0.0652, -0.4353, 2.1794, -8.0000, 0.3357, 0.0083, 0.0766, 0.8362, 5.1084, 6.0203, 4.1491],
    "BNS": [0.0709, -0.3850, 0.9608, -8.0000, -0.5138, 0.0212, 0.0791, 0.8075, 14.5054, 0.3119, 4.3868],
    "CM": [0.0566, -0.2729, 2.5876, -8.0000, 4.6034, 0.0364, 0.1013, 0.7106, 20.0000, 7.5578, 4.2274],
    "RY": [0.0616, -0.9250, 2.8714, -8.0000, 0.0429, 0.0284, 0.0790, 0.8124, 11.0131, -4.3258, 4.9190],
    "TD": [0.0082, -3.2489, 7.0961, -8.0000, 0.9736, 0.0164, 0.0789, 0.7928, 14.7393, 9.7914, 4.3801],
}

MODEL_COMPARISON = pd.DataFrame(
    [
        {"bank": "BMO", "garchx_loglik": -3612.38, "baseline_loglik": -3615.87, "lrt_stat": 6.988, "lrt_pvalue": 0.3220, "garchx_persistence": 0.9128, "baseline_persistence": 0.9240},
        {"bank": "BNS", "garchx_loglik": -3490.59, "baseline_loglik": -3496.82, "lrt_stat": 12.472, "lrt_pvalue": 0.0522, "garchx_persistence": 0.8866, "baseline_persistence": 0.9192},
        {"bank": "CM", "garchx_loglik": -3507.37, "baseline_loglik": -3515.61, "lrt_stat": 16.475, "lrt_pvalue": 0.0114, "garchx_persistence": 0.8119, "baseline_persistence": 0.8824},
        {"bank": "RY", "garchx_loglik": -3317.35, "baseline_loglik": -3322.36, "lrt_stat": 10.031, "lrt_pvalue": 0.1234, "garchx_persistence": 0.8913, "baseline_persistence": 0.9072},
        {"bank": "TD", "garchx_loglik": -3534.36, "baseline_loglik": -3545.25, "lrt_stat": 21.771, "lrt_pvalue": 0.0013, "garchx_persistence": 0.8717, "baseline_persistence": 0.9152},
    ]
)


def prepare_data() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    data = {}
    for bank in BANKS:
        bank_df = df[df["Bank_Name"] == bank].copy().sort_values("Date")
        bank_df["log_return"] = np.log(bank_df["Adj Close"] / bank_df["Adj Close"].shift(1))
        bank_df["tbill"] = bank_df["90-D-Tbill"] / 100
        bank_df["goc10y"] = bank_df["10_yr_GOC"] / 100
        bank_df["sigma_tbill"] = bank_df["tbill"].rolling(60).std()
        bank_df["sigma_goc10y"] = bank_df["goc10y"].rolling(60).std()
        data[bank] = bank_df.dropna(subset=["log_return", "sigma_tbill", "sigma_goc10y"]).reset_index(drop=True)
    return data


def garch_x_filter(resid: np.ndarray, vx: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    h = np.empty(len(resid))
    h[0] = max(np.var(resid), 1e-8)
    for i in range(1, len(resid)):
        value = omega + alpha * resid[i - 1] ** 2 + beta * h[i - 1] + vx[i]
        h[i] = value if value > 1e-12 else 1e-12
    return h


def conditional_volatility(bank_df: pd.DataFrame, params: list[float]) -> tuple[np.ndarray, np.ndarray]:
    mu, b1, b2, b3, b4, omega, alpha, beta, d1, d2, _nu = params
    y = bank_df["log_return"].to_numpy() * 100
    x_mean = bank_df[["tbill", "goc10y", "sigma_tbill", "sigma_goc10y"]].to_numpy()
    x_var = bank_df[["sigma_tbill", "sigma_goc10y"]].to_numpy()
    resid = y - mu - b1 * x_mean[:, 0] - b2 * x_mean[:, 1] - b3 * x_mean[:, 2] - b4 * x_mean[:, 3]
    vx = d1 * x_var[:, 0] + d2 * x_var[:, 1]
    h = garch_x_filter(resid, vx, omega, alpha, beta)
    return np.sqrt(h), resid / np.sqrt(np.maximum(h, 1e-12))


def save_price_plot(raw: pd.DataFrame) -> None:
    pivot = raw.pivot(index="Date", columns="Bank_Name", values="Adj Close")
    ax = pivot.plot(figsize=(11, 6), linewidth=1.4)
    ax.set_title("Adjusted Close Prices for Major Canadian Banks")
    ax.set_ylabel("Adjusted Close Price")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "adjusted_close_prices.png", dpi=180)
    plt.close()


def save_lrt_plot() -> None:
    plot_df = MODEL_COMPARISON.sort_values("lrt_pvalue", ascending=False)
    colors = ["#16a34a" if p < 0.05 else "#64748b" for p in plot_df["lrt_pvalue"]]
    ax = plot_df.plot.barh(x="bank", y="lrt_pvalue", color=colors, legend=False, figsize=(9, 5))
    ax.axvline(0.05, color="#dc2626", linestyle="--", linewidth=1.5, label="5% level")
    ax.set_title("Likelihood Ratio Test: GARCH-X vs Baseline GARCH")
    ax.set_xlabel("p-value (lower means stronger evidence for GARCH-X)")
    ax.set_ylabel("Bank")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "garchx_lrt_pvalues.png", dpi=180)
    plt.close()


def save_persistence_plot() -> None:
    x = np.arange(len(MODEL_COMPARISON))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, MODEL_COMPARISON["baseline_persistence"], width, label="Baseline GARCH", color="#64748b")
    ax.bar(x + width / 2, MODEL_COMPARISON["garchx_persistence"], width, label="GARCH-X", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_COMPARISON["bank"])
    ax.set_ylim(0.75, 0.96)
    ax.set_ylabel("alpha + beta")
    ax.set_title("Volatility Persistence by Model")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "volatility_persistence_comparison.png", dpi=180)
    plt.close()


def save_volatility_grid(data: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(len(BANKS), 1, figsize=(12, 12), sharex=True)
    for ax, bank in zip(axes, BANKS):
        vol, _z = conditional_volatility(data[bank], GARCH_X_PARAMS[bank])
        ax.plot(data[bank]["Date"], vol, linewidth=0.9, color="#2563eb")
        ax.fill_between(data[bank]["Date"], 0, vol, alpha=0.2, color="#2563eb")
        ax.set_ylabel(bank)
        ax.grid(alpha=0.2)
    axes[0].set_title("Estimated Conditional Volatility from GARCH-X")
    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "garchx_conditional_volatility.png", dpi=180)
    plt.close()


def save_qq_grid(data: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()
    for ax, bank in zip(axes, BANKS):
        _vol, z = conditional_volatility(data[bank], GARCH_X_PARAMS[bank])
        nu = GARCH_X_PARAMS[bank][-1]
        osm, osr = probplot(z, dist=t, sparams=(nu,), fit=False)
        ax.scatter(osm, osr, s=8, alpha=0.55, color="#2563eb")
        lo = min(np.min(osm), np.min(osr))
        hi = max(np.max(osm), np.max(osr))
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{bank}: standardized residual QQ")
        ax.grid(alpha=0.2)
    axes[-1].axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "garchx_standardized_residual_qq.png", dpi=180)
    plt.close()


def main() -> None:
    raw = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    data = prepare_data()
    MODEL_COMPARISON.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    save_price_plot(raw)
    save_lrt_plot()
    save_persistence_plot()
    save_volatility_grid(data)
    save_qq_grid(data)
    print("Saved portfolio figures and model comparison table.")


if __name__ == "__main__":
    main()
