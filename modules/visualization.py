import matplotlib.pyplot as plt
import seaborn as sns


def numerical_plot(df, column):

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        df[column],
        kde=True,
        ax=ax
    )

    ax.set_title(f"Distribution of {column}")

    return fig


def categorical_plot(df, column):

    fig, ax = plt.subplots(figsize=(8, 4))

    df[column].value_counts().head(15).plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(f"Distribution of {column}")

    plt.xticks(rotation=45)

    return fig


def correlation_plot(df):

    numerical_df = df.select_dtypes(
        include="number"
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    sns.heatmap(
        numerical_df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    ax.set_title("Correlation Matrix")

    return fig