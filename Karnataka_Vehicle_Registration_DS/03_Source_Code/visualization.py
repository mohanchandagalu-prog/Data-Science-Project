"""Reusable plotting helpers for Karnataka vehicle registration analysis."""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def configure_style() -> None:
    """Apply consistent visual styling across all project charts."""
    sns.set_theme(style="whitegrid", palette="tab10")
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["axes.titleweight"] = "bold"


def save_figure(fig: plt.Figure, output_path: str | Path, dpi: int = 150) -> None:
    """Save a matplotlib figure cleanly to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")


def plot_monthly_trend(df: pd.DataFrame, save_path: str | Path | None = None) -> plt.Figure:
    """Plot overall monthly registrations with 12-month moving average and COVID-19 highlight."""
    monthly = df.groupby("date")["registrations"].sum()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(monthly.index, monthly.values, color="steelblue", lw=1.5, label="Monthly registrations")
    ax.plot(monthly.index, monthly.rolling(12).mean(), color="red", lw=2.5, label="12-month moving average")
    ax.axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-30"), color="grey", alpha=0.2, label="COVID-19 lockdown")
    ax.set_title("Monthly Vehicle Registrations in Karnataka")
    ax.set_xlabel("Month")
    ax.set_ylabel("Vehicles Registered")
    ax.legend()
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str | Path | None = None) -> plt.Figure:
    """Plot Pearson correlation heatmap across monthly registrations by vehicle category."""
    corr = df.pivot_table(index="date", columns="vehicle_category", values="registrations", aggfunc="sum").corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="RdYlGn", fmt=".2f", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of Monthly Registrations between Categories")
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig
