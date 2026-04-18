from __future__ import annotations

import itertools
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 4

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_datasets() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    iris_x, iris_y = load_iris(return_X_y=True)
    wine_x, wine_y = load_wine(return_X_y=True)
    bc_x, bc_y = load_breast_cancer(return_X_y=True)
    digits_x, digits_y = load_digits(return_X_y=True)
    digits_mask = np.isin(digits_y, [3, 8])
    digits38_x = digits_x[digits_mask]
    digits38_y = (digits_y[digits_mask] == 8).astype(int)

    return {
        "Iris": (iris_x, iris_y),
        "Wine": (wine_x, wine_y),
        "Breast Cancer": (bc_x, bc_y),
        "Digits": (digits_x, digits_y),
        "Digits (3 vs 8)": (digits38_x, digits38_y),
    }


def get_model_builders() -> dict[str, callable]:
    return {
        "Decision Tree": lambda: DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
        ),
        "Neural Network": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=1e-4,
                        learning_rate_init=1e-3,
                        max_iter=600,
                        early_stopping=True,
                        n_iter_no_change=20,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "SVM (RBF)": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(C=5.0, kernel="rbf", gamma="scale")),
            ]
        ),
    }


def run_repeated_cv(
    datasets: dict[str, tuple[np.ndarray, np.ndarray]],
    model_builders: dict[str, callable],
) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )

    records: list[dict[str, float | str | int]] = []

    for dataset_name, (x, y) in datasets.items():
        for split_id, (train_idx, test_idx) in enumerate(cv.split(x, y), start=1):
            x_train, x_test = x[train_idx], x[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            for model_name, builder in model_builders.items():
                model = builder()

                fit_start = time.perf_counter()
                model.fit(x_train, y_train)
                fit_time = time.perf_counter() - fit_start

                pred_start = time.perf_counter()
                y_pred = model.predict(x_test)
                pred_time = time.perf_counter() - pred_start

                records.append(
                    {
                        "dataset": dataset_name,
                        "split_id": split_id,
                        "model": model_name,
                        "accuracy": accuracy_score(y_test, y_pred),
                        "macro_f1": f1_score(y_test, y_pred, average="macro"),
                        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                        "fit_time_sec": fit_time,
                        "infer_time_ms_per_sample": (pred_time / len(y_test)) * 1000.0,
                    }
                )

    return pd.DataFrame(records)


def summarize_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = (
        df.groupby(["dataset", "model"])  # type: ignore[arg-type]
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            fit_time_mean=("fit_time_sec", "mean"),
            fit_time_std=("fit_time_sec", "std"),
            infer_time_mean=("infer_time_ms_per_sample", "mean"),
            infer_time_std=("infer_time_ms_per_sample", "std"),
        )
        .reset_index()
    )

    per_dataset_means = (
        df.groupby(["dataset", "model"])[
            [
                "accuracy",
                "macro_f1",
                "balanced_accuracy",
                "fit_time_sec",
                "infer_time_ms_per_sample",
            ]
        ]
        .mean()
        .reset_index()
    )

    global_summary = (
        per_dataset_means.groupby("model")[
            [
                "accuracy",
                "macro_f1",
                "balanced_accuracy",
                "fit_time_sec",
                "infer_time_ms_per_sample",
            ]
        ]
        .mean()
        .sort_values("accuracy", ascending=False)
        .reset_index()
    )

    return summary, per_dataset_means, global_summary


def adjusted_wilcoxon(datasets: list[str], df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    for dataset_name in datasets:
        subset = df[df["dataset"] == dataset_name]
        score_map: dict[str, np.ndarray] = {}

        for model in models:
            series = (
                subset[subset["model"] == model]
                .sort_values("split_id")["accuracy"]
                .to_numpy()
            )
            score_map[model] = series

        friedman_stat, friedman_p = friedmanchisquare(
            *[score_map[m] for m in models]
        )

        raw_pvals: list[float] = []
        pairs: list[tuple[str, str]] = []
        for m1, m2 in itertools.combinations(models, 2):
            _, p_value = wilcoxon(score_map[m1], score_map[m2], zero_method="wilcox")
            raw_pvals.append(float(p_value))
            pairs.append((m1, m2))

        raw_arr = np.array(raw_pvals)
        order = np.argsort(raw_arr)
        holm_adj = np.empty_like(raw_arr)

        for rank, idx in enumerate(order):
            holm_adj[idx] = min((len(raw_arr) - rank) * raw_arr[idx], 1.0)

        for i in range(1, len(order)):
            prev_idx = order[i - 1]
            curr_idx = order[i]
            holm_adj[curr_idx] = max(holm_adj[curr_idx], holm_adj[prev_idx])

        for idx, (m1, m2) in enumerate(pairs):
            rows.append(
                {
                    "dataset": dataset_name,
                    "model_a": m1,
                    "model_b": m2,
                    "friedman_stat": friedman_stat,
                    "friedman_p": friedman_p,
                    "wilcoxon_p": raw_arr[idx],
                    "holm_adjusted_p": holm_adj[idx],
                }
            )

    return pd.DataFrame(rows)


def rank_table(per_dataset_means: pd.DataFrame, models: list[str], datasets: list[str]) -> pd.DataFrame:
    pivot = per_dataset_means.pivot(index="dataset", columns="model", values="accuracy")
    ranks = pivot.rank(axis=1, ascending=False, method="average")
    ranks = ranks.loc[datasets, models]
    ranks.loc["Average Rank"] = ranks.mean(axis=0)
    return ranks


def save_table_tex(summary: pd.DataFrame) -> None:
    small = summary[
        [
            "dataset",
            "model",
            "accuracy_mean",
            "macro_f1_mean",
            "fit_time_mean",
            "infer_time_mean",
        ]
    ].copy()
    small.columns = [
        "Dataset",
        "Model",
        "Accuracy",
        "Macro F1",
        "Train Time (s)",
        "Inference (ms/sample)",
    ]

    for col in ["Accuracy", "Macro F1", "Train Time (s)", "Inference (ms/sample)"]:
        small[col] = small[col].map(lambda x: f"{x:.4f}")

    latex = small.to_latex(index=False, escape=False)
    (OUTPUT_DIR / "summary_table.tex").write_text(latex, encoding="utf-8")


def plot_grouped_metric(
    summary: pd.DataFrame,
    datasets: list[str],
    models: list[str],
    metric_prefix: str,
    ylabel: str,
    filename: str,
) -> None:
    x = np.arange(len(datasets))
    width = 0.24

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, model in enumerate(models):
        row = summary[summary["model"] == model].set_index("dataset").loc[datasets]
        means = row[f"{metric_prefix}_mean"].to_numpy()
        stds = row[f"{metric_prefix}_std"].to_numpy()
        ax.bar(
            x + (i - 1) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=model,
            alpha=0.9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Dataset")
    ax.legend(frameon=True)
    ax.grid(axis="y", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=220)
    plt.close(fig)


def plot_runtime(summary: pd.DataFrame, datasets: list[str], models: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    width = 0.24
    x = np.arange(len(datasets))

    for i, model in enumerate(models):
        row = summary[summary["model"] == model].set_index("dataset").loc[datasets]

        axes[0].bar(
            x + (i - 1) * width,
            row["fit_time_mean"],
            width=width,
            yerr=row["fit_time_std"],
            capsize=3,
            label=model,
            alpha=0.9,
        )
        axes[1].bar(
            x + (i - 1) * width,
            row["infer_time_mean"],
            width=width,
            yerr=row["infer_time_std"],
            capsize=3,
            label=model,
            alpha=0.9,
        )

    axes[0].set_title("Training Time")
    axes[0].set_ylabel("Seconds")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets, rotation=15)
    axes[0].grid(axis="y", linewidth=0.5, alpha=0.5)

    axes[1].set_title("Inference Latency")
    axes[1].set_ylabel("Milliseconds per sample")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets, rotation=15)
    axes[1].grid(axis="y", linewidth=0.5, alpha=0.5)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIGURE_DIR / "runtime_latency.png", dpi=220)
    plt.close(fig)


def plot_accuracy_box(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(
        data=df,
        x="model",
        y="accuracy",
        ax=ax,
        linewidth=1,
    )
    sns.stripplot(
        data=df,
        x="model",
        y="accuracy",
        ax=ax,
        alpha=0.25,
        color="black",
        size=2,
        jitter=0.15,
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy across all folds and datasets")
    ax.grid(axis="y", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "accuracy_boxplot.png", dpi=220)
    plt.close(fig)


def plot_rank_heatmap(rank_df: pd.DataFrame, models: list[str], datasets: list[str]) -> None:
    heat = rank_df.loc[datasets, models]
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(
        heat,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu_r",
        cbar_kws={"label": "Rank (lower is better)"},
        ax=ax,
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Dataset")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rank_heatmap.png", dpi=220)
    plt.close(fig)


def plot_digits38_pca_boundaries(model_builders: dict[str, callable]) -> None:
    x, y = load_digits(return_X_y=True)
    mask = np.isin(y, [3, 8])
    x = x[mask]
    y = (y[mask] == 8).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    x_train_2d = pca.fit_transform(x_train)
    x_test_2d = pca.transform(x_test)
    x_all_2d = np.vstack([x_train_2d, x_test_2d])

    x_min, x_max = x_all_2d[:, 0].min() - 0.6, x_all_2d[:, 0].max() + 0.6
    y_min, y_max = x_all_2d[:, 1].min() - 0.6, x_all_2d[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 350), np.linspace(y_min, y_max, 350))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)

    for ax, (name, builder) in zip(axes, model_builders.items()):
        model = builder()
        model.fit(x_train_2d, y_train)
        z = model.predict(grid).reshape(xx.shape)
        acc = accuracy_score(y_test, model.predict(x_test_2d))

        ax.contourf(xx, yy, z, levels=2, cmap="Pastel1", alpha=0.75)
        ax.scatter(
            x_test_2d[:, 0],
            x_test_2d[:, 1],
            c=y_test,
            cmap="Set1",
            s=14,
            edgecolor="k",
            linewidth=0.2,
        )
        ax.set_title(f"{name}\nTest accuracy = {acc:.3f}")
        ax.set_xlabel("PCA component 1")

    axes[0].set_ylabel("PCA component 2")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "digits38_pca_boundaries.png", dpi=220)
    plt.close(fig)


def plot_confusion_matrices(model_builders: dict[str, callable]) -> None:
    x, y = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, (name, builder) in zip(axes, model_builders.items()):
        model = builder()
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        cm = confusion_matrix(y_test, y_pred, normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_yticks([0, 2, 4, 6, 8])

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Class recall")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "digits_confusion_matrices.png", dpi=220)
    plt.close(fig)


def plot_learning_curves(model_builders: dict[str, callable]) -> None:
    x, y = load_digits(return_X_y=True)
    train_sizes = np.linspace(0.1, 1.0, 8)

    fig, ax = plt.subplots(figsize=(9, 5))

    for name, builder in model_builders.items():
        model = builder()
        sizes, train_scores, test_scores = learning_curve(
            model,
            x,
            y,
            train_sizes=train_sizes,
            cv=5,
            scoring="accuracy",
            n_jobs=-1,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        test_mean = test_scores.mean(axis=1)
        test_std = test_scores.std(axis=1)

        ax.plot(sizes, test_mean, marker="o", linewidth=2, label=name)
        ax.fill_between(sizes, test_mean - test_std, test_mean + test_std, alpha=0.15)

    ax.set_xlabel("Training examples")
    ax.set_ylabel("Cross-validated accuracy")
    ax.set_ylim(0.75, 1.01)
    ax.grid(linewidth=0.5, alpha=0.5)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "digits_learning_curve.png", dpi=220)
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid")

    datasets = load_datasets()
    model_builders = get_model_builders()
    dataset_order = list(datasets.keys())
    model_order = list(model_builders.keys())

    print("Running repeated cross-validation benchmarks...")
    metrics_df = run_repeated_cv(datasets, model_builders)
    summary, per_dataset_means, global_summary = summarize_metrics(metrics_df)
    rank_df = rank_table(per_dataset_means, model_order, dataset_order)
    stat_df = adjusted_wilcoxon(dataset_order, metrics_df, model_order)

    metrics_df.to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)
    per_dataset_means.to_csv(OUTPUT_DIR / "per_dataset_means.csv", index=False)
    global_summary.to_csv(OUTPUT_DIR / "global_summary.csv", index=False)
    rank_df.to_csv(OUTPUT_DIR / "rank_table.csv")
    stat_df.to_csv(OUTPUT_DIR / "stat_tests.csv", index=False)
    save_table_tex(summary)

    print("Generating figures...")
    plot_grouped_metric(
        summary,
        dataset_order,
        model_order,
        metric_prefix="accuracy",
        ylabel="Accuracy",
        filename="accuracy_by_dataset.png",
    )
    plot_grouped_metric(
        summary,
        dataset_order,
        model_order,
        metric_prefix="macro_f1",
        ylabel="Macro F1",
        filename="f1_by_dataset.png",
    )
    plot_runtime(summary, dataset_order, model_order)
    plot_accuracy_box(metrics_df)
    plot_rank_heatmap(rank_df, model_order, dataset_order)
    plot_digits38_pca_boundaries(model_builders)
    plot_confusion_matrices(model_builders)
    plot_learning_curves(model_builders)

    print("Done.")
    print("Global summary:\n", global_summary)


if __name__ == "__main__":
    main()
