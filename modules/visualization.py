import plotly.express as px
import plotly.graph_objects as go

PLOTLY_TEMPLATE = "plotly_dark"
ACCENT_COLOR = "#6C5CE7"


def numerical_plot(df, column):
    """Interactive histogram for a numerical column."""

    data = df[[column]].dropna()

    fig = px.histogram(
        data, x=column, nbins=30,
        title=f"Distribution of {column}",
        color_discrete_sequence=[ACCENT_COLOR],
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        margin=dict(l=40, r=20, t=50, b=40),
        yaxis_title="Frequency",
    )

    return fig


def categorical_plot(df, column, top_n=15):
    """Interactive bar chart of the most frequent categories."""

    counts = df[column].value_counts().head(top_n).reset_index()
    counts.columns = [column, "Count"]

    fig = px.bar(
        counts, x=column, y="Count",
        title=f"Top categories in {column}",
        color_discrete_sequence=["#F58518"],
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis_tickangle=-45,
    )

    return fig


def correlation_plot(df):
    """Interactive correlation heatmap between numerical columns."""

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        return None

    corr = numerical_df.corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Correlation Heatmap",
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        margin=dict(l=40, r=20, t=50, b=40),
    )

    return fig


def box_plot(df, column):
    """Interactive box plot for outlier inspection."""

    data = df[[column]].dropna()

    fig = px.box(
        data, x=column,
        title=f"Outlier Analysis: {column}",
        color_discrete_sequence=["#72B7B2"],
        points="outliers",
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        margin=dict(l=40, r=20, t=50, b=40),
    )

    return fig


def scatter_plot(df, x_column, y_column):
    """Interactive scatter plot relating two numerical columns."""

    fig = px.scatter(
        df, x=x_column, y=y_column,
        title=f"{x_column} vs {y_column}",
        color_discrete_sequence=["#54A24B"],
        opacity=0.7,
    )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        margin=dict(l=40, r=20, t=50, b=40),
    )

    return fig


def generate_visualizations(df):
    """
    Generates a dictionary of default Plotly figures for a dataset,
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