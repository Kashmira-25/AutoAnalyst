import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def numerical_plot(df, column):
    """Histogram + KDE-style distribution for a numerical column."""

    fig, ax = plt.subplots(figsize=(7, 4))

    data = df[column].dropna()

    ax.hist(data, bins=30, color="#4C78A8", edgecolor="white")

    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    fig.tight_layout()

    return fig


def categorical_plot(df, column, top_n=15):
    """Bar chart of the most frequent categories in a column."""

    fig, ax = plt.subplots(figsize=(7, 4))

    counts = df[column].value_counts().head(top_n)

    ax.bar(counts.index.astype(str), counts.values, color="#F58518")

    ax.set_title(f"Top categories in {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fig.tight_layout()

    return fig


def correlation_plot(df):
    """Heatmap of correlations between numerical columns."""

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        return None

    corr = numerical_df.corr()

    fig, ax = plt.subplots(
        figsize=(max(6, len(corr.columns) * 0.6),
                  max(5, len(corr.columns) * 0.6))
    )

    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)

    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(
                j, i, f"{corr.values[i, j]:.2f}",
                ha="center", va="center", color="black", fontsize=7
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title("Correlation Heatmap")

    fig.tight_layout()

    return fig


def box_plot(df, column):
    """Box plot for outlier inspection of a numerical column."""

    fig, ax = plt.subplots(figsize=(7, 4))

    data = df[column].dropna()

    ax.boxplot(data, vert=False, patch_artist=True,
               boxprops=dict(facecolor="#72B7B2"))

    ax.set_title(f"Outlier Analysis: {column}")
    ax.set_xlabel(column)

    fig.tight_layout()

    return fig


def scatter_plot(df, x_column, y_column):
    """Scatter plot showing the relationship between two numerical columns."""

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.scatter(
        df[x_column], df[y_column],
        color="#54A24B", alpha=0.6, edgecolor="white"
    )

    ax.set_title(f"{x_column} vs {y_column}")
    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)

    fig.tight_layout()

    return fig


def generate_visualizations(df):
    """
    Generates a dictionary of default visualizations for a dataset,
    keyed by a descriptive name, useful for batch report generation.
    """

    figures = {}

    numerical_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

    if numerical_columns:
        figures[f"distribution_{numerical_columns[0]}"] = numerical_plot(
            df, numerical_columns[0]
        )

    if categorical_columns:
        figures[f"categories_{categorical_columns[0]}"] = categorical_plot(
            df, categorical_columns[0]
        )

    if len(numerical_columns) >= 2:
        corr_fig = correlation_plot(df)

        if corr_fig is not None:
            figures["correlation_heatmap"] = corr_fig

    return figures