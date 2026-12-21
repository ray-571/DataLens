
import json
import time
from pathlib import Path

from quality_engine import load_dataset, detect_quality_issues


DATASET_PATH = Path("data/dataguard_final_test_dataset.csv")
REPORT_PATH = Path("data/dataguard_evaluation_report.json")


# Ground-truth labels: zero-based DataFrame row positions.
EXPECTED_DEFECTS = {
    "Missing Values": [5, 17, 29, 8, 26, 67],
    "Duplicate Rows": [120, 121, 122],
    "Blank Text Values": [52],
    "Whitespace": [12, 31, 44],
    "Infinite Values": [75],
    "Statistical Outliers": [90, 101]
}

RULE_MAPPING = {
    "DQ002": "Missing Values",
    "DQ003": "Duplicate Rows",
    "DQ006": "Blank Text Values",
    "DQ007": "Whitespace",
    "DQ008": "Infinite Values",
    "DQ009": "Statistical Outliers"
}


def calculate_metrics(expected, detected, total_rows):
    expected = set(expected)
    detected = set(detected)

    tp = len(expected & detected)
    fp = len(detected - expected)
    fn = len(expected - detected)
    tn = total_rows - tp - fp - fn

    accuracy = (tp + tn) / total_rows
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    false_positive_rate = (
        fp / (fp + tn) if fp + tn else 0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "accuracy": round(accuracy * 100, 2),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "specificity": round(specificity * 100, 2),
        "false_positive_rate": round(
            false_positive_rate * 100, 2
        )
    }


def main():

    print("Loading evaluation dataset...")

    df = load_dataset(str(DATASET_PATH))

    print("Dataset shape:", df.shape)

    print("\nRunning DataGuard detection engine...")

    start_time = time.perf_counter()

    findings = detect_quality_issues(df)

    execution_time = time.perf_counter() - start_time

    # Collect detected row positions for each rule category.
    detected_defects = {
        category: set()
        for category in EXPECTED_DEFECTS
    }

    for finding in findings:

        rule_id = finding["rule_id"]

        category = RULE_MAPPING.get(rule_id)

        if category is None:
            continue

        detected_defects[category].update(
            finding.get("example_rows", [])
        )

    # Evaluate each defect category independently.
    results = {}

    for category, expected_rows in EXPECTED_DEFECTS.items():

        detected_rows = detected_defects[category]

        results[category] = calculate_metrics(
            expected_rows,
            detected_rows,
            len(df)
        )

    # Aggregate confusion matrix across all rule-row pairs.
    total_tp = sum(
        result["true_positives"]
        for result in results.values()
    )

    total_fp = sum(
        result["false_positives"]
        for result in results.values()
    )

    total_fn = sum(
        result["false_negatives"]
        for result in results.values()
    )

    total_tn = sum(
        result["true_negatives"]
        for result in results.values()
    )

    overall = calculate_metrics(
        [
            (category, row)
            for category, rows in EXPECTED_DEFECTS.items()
            for row in rows
        ],
        [
            (category, row)
            for category, rows in detected_defects.items()
            for row in rows
        ],
        len(df) * len(EXPECTED_DEFECTS)
    )

    # Macro averages give equal weight to each defect category.
    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "false_positive_rate"
    ]

    macro_average = {
        metric: round(
            sum(
                results[category][metric]
                for category in results
            ) / len(results),
            2
        )
        for metric in metric_names
    }

    dataset_memory_mb = (
        df.memory_usage(deep=True).sum() / (1024 ** 2)
    )

    throughput = (
        len(df) / execution_time
        if execution_time > 0 else 0
    )

    report = {
        "dataset": DATASET_PATH.name,
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "total_findings": len(findings),
        "evaluation_method": (
            "Controlled evaluation using manually verified "
            "ground-truth row labels."
        ),
        "overall_metrics": {
            **overall,
            "macro_average": macro_average
        },
        "confusion_matrix": {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "true_negatives": total_tn
        },
        "per_category_metrics": results,
        "performance": {
            "execution_time_seconds": round(
                execution_time, 4
            ),
            "rows_per_second": round(throughput, 2),
            "dataset_memory_mb": round(
                dataset_memory_mb, 2
            )
        }
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== DATAGUARD EVALUATION ==========")

    print("\nOVERALL METRICS")

    for metric in metric_names:
        print(
            f"{metric.replace('_', ' ').title()}: "
            f"{overall[metric]}%"
        )

    print("\nMACRO AVERAGE")

    for metric, value in macro_average.items():
        print(
            f"{metric.replace('_', ' ').title()}: "
            f"{value}%"
        )

    print("\nCONFUSION MATRIX")

    print("True Positives:", total_tp)
    print("False Positives:", total_fp)
    print("False Negatives:", total_fn)
    print("True Negatives:", total_tn)

    print("\nPER-CATEGORY F1 SCORES")

    for category, result in results.items():
        print(
            f"{category}: {result['f1_score']}%"
        )

    print("\nPERFORMANCE")

    print("Execution time:", execution_time, "seconds")
    print("Rows per second:", round(throughput, 2))
    print("Dataset memory:", round(dataset_memory_mb, 2), "MB")

    print("\nEvaluation report saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
