from datetime import datetime


def generate_analysis_report(
    profile,
    cleaning_summary,
    problem_type,
    target_column,
    model_results,
    best_model_name
):
    """
    Builds a human-readable plain-text analysis report summarizing
    the dataset profile, cleaning results, and model comparison.

    Returns a UTF-8 encoded bytes object suitable for
    st.download_button.
    """

    lines = []

    lines.append("=" * 60)
    lines.append("AUTOANALYST - AUTOMATED ANALYSIS REPORT")
    lines.append("=" * 60)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    lines.append("-" * 60)
    lines.append("DATASET OVERVIEW")
    lines.append("-" * 60)
    lines.append(f"Rows: {profile.get('rows', 'N/A')}")
    lines.append(f"Columns: {profile.get('columns', 'N/A')}")
    lines.append(f"Missing Values: {profile.get('missing_values', 'N/A')}")
    lines.append(f"Duplicate Rows: {profile.get('duplicate_rows', 'N/A')}")
    lines.append(
        f"Numerical Columns: "
        f"{', '.join(profile.get('numerical_columns', [])) or 'None'}"
    )
    lines.append(
        f"Categorical Columns: "
        f"{', '.join(profile.get('categorical_columns', [])) or 'None'}"
    )
    lines.append("")

    if cleaning_summary:
        lines.append("-" * 60)
        lines.append("DATA CLEANING SUMMARY")
        lines.append("-" * 60)
        lines.append(
            f"Original Rows: {cleaning_summary.get('original_rows', 'N/A')}"
        )
        lines.append(
            f"Final Rows: {cleaning_summary.get('final_rows', 'N/A')}"
        )
        lines.append(
            f"Duplicates Removed: "
            f"{cleaning_summary.get('duplicates_removed', 'N/A')}"
        )
        lines.append(
            f"Missing Values After Cleaning: "
            f"{cleaning_summary.get('missing_values_after', 'N/A')}"
        )
        lines.append("")

    lines.append("-" * 60)
    lines.append("MACHINE LEARNING SUMMARY")
    lines.append("-" * 60)
    lines.append(f"Target Column: {target_column}")
    lines.append(f"Problem Type: {problem_type}")
    lines.append(f"Best Model: {best_model_name}")
    lines.append("")

    if model_results is not None and not model_results.empty:
        lines.append("Model Comparison:")
        lines.append("")
        lines.append(model_results.to_string(index=False))
        lines.append("")

    lines.append("=" * 60)
    lines.append("END OF REPORT")
    lines.append("=" * 60)

    report_text = "\n".join(lines)

    return report_text.encode("utf-8")