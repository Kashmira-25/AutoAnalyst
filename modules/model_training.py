import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from .preprocessing import create_preprocessor
from .model_selector import get_models


def train_models(X, y, problem_type):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    preprocessor = create_preprocessor(X)

    models = get_models(problem_type)

    results = []
    trained_models = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        try:

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            if problem_type == "Classification":

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                f1 = f1_score(
                    y_test,
                    predictions,
                    average="weighted"
                )

                results.append({
                    "Model": name,
                    "Accuracy": round(accuracy, 4),
                    "F1 Score": round(f1, 4)
                })

            else:

                rmse = mean_squared_error(
                    y_test,
                    predictions
                ) ** 0.5

                mae = mean_absolute_error(
                    y_test,
                    predictions
                )

                r2 = r2_score(
                    y_test,
                    predictions
                )

                results.append({
                    "Model": name,
                    "RMSE": round(rmse, 4),
                    "MAE": round(mae, 4),
                    "R2 Score": round(r2, 4)
                })

            trained_models[name] = pipeline

        except Exception:
            continue

    results_df = pd.DataFrame(results)

    if len(results_df) == 0:
        return None, None, None, None, None

    if problem_type == "Classification":

        best_model_name = results_df.sort_values(
            "Accuracy",
            ascending=False
        ).iloc[0]["Model"]

    else:

        best_model_name = results_df.sort_values(
            "R2 Score",
            ascending=False
        ).iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    return (
        best_model,
        best_model_name,
        results_df,
        X_test,
        y_test
    )