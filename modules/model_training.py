import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from modules.preprocessing import build_preprocessor


def train_models(X, y, problem_type, test_size=0.2, random_state=42):
    """
    Trains several candidate models (each wrapped in a full
    preprocessing + model Pipeline), evaluates them, and returns
    the best-performing pipeline along with a comparison table.

    Returns:
        best_model, best_model_name, results_df, X_test, y_test, predictions
    """

    if X is None or X.empty:
        raise ValueError("Feature dataset is empty.")

    if y is None or y.empty:
        raise ValueError("Target dataset is empty.")

    valid_rows = ~y.isna()

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    if y.nunique() < 2:
        raise ValueError("Target must contain at least two unique values.")

    stratify = None

    if problem_type == "Classification" and y.value_counts().min() >= 2:
        stratify = y

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )

    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )

    if problem_type == "Classification":

        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=random_state
            ),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        }

    else:

        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingRegressor(
                random_state=random_state
            ),
            "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=5),
        }

    results = []
    trained_models = {}

    for model_name, model in models.items():

        try:
            # Each candidate gets its OWN preprocessor instance, fit
            # only on that model's pipeline, so preprocessing state
            # is never shared or reused incorrectly across models.
            preprocessor = build_preprocessor(X_train)

            pipeline = Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            if problem_type == "Classification":

                accuracy = accuracy_score(y_test, predictions)
                f1 = f1_score(
                    y_test, predictions, average="weighted", zero_division=0
                )

                results.append({
                    "Model": model_name,
                    "Accuracy": round(accuracy, 4),
                    "F1 Score": round(f1, 4),
                })

            else:

                mae = mean_absolute_error(y_test, predictions)
                rmse = np.sqrt(mean_squared_error(y_test, predictions))
                r2 = r2_score(y_test, predictions)

                results.append({
                    "Model": model_name,
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "R2 Score": round(r2, 4),
                })

            trained_models[model_name] = pipeline

        except Exception as error:

            results.append({
                "Model": model_name,
                "Status": f"Failed: {error}",
            })

    if not trained_models:
        raise ValueError("None of the selected models could be trained.")

    results_df = pd.DataFrame(results)

    successful_results = results_df[
        results_df["Model"].isin(trained_models.keys())
    ].copy()

    if problem_type == "Classification":
        best_row = successful_results.loc[
            successful_results["F1 Score"].idxmax()
        ]

    else:
        best_row = successful_results.loc[
            successful_results["R2 Score"].idxmax()
        ]

    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]

    predictions = best_model.predict(X_test)

    return best_model, best_model_name, results_df, X_test, y_test, predictions