
import numpy as np
import pandas as pd

from quality_engine import detect_quality_issues


def run_test(name, df, expected):
    print("\n" + "=" * 65)
    print(f"TEST: {name}")
    print("=" * 65)

    try:
        findings = detect_quality_issues(df)

        for finding in findings:
            print(
                f"[{finding['classification'].upper()}] "
                f"{finding['title']} | "
                f"Affected: {finding['affected_count']}"
            )

        result = expected(findings)

        if isinstance(result, tuple):
            passed, message = result
        else:
            passed = result
            message = (
                "Expected behaviour observed."
                if passed else
                "Expected behaviour was not observed."
            )

        print("\nRESULT:", "PASS" if passed else "FAIL")
        print(message)

        return bool(passed)

    except Exception as error:
        print("\nRESULT: FAIL")
        print("Error:", repr(error))
        return False


def has_title(findings, text):
    return any(
        text.lower() in f["title"].lower()
        for f in findings
    )


def has_classification(findings, classification):
    return any(
        f["classification"] == classification
        for f in findings
    )


def no_findings(findings):
    return len(findings) == 0


def contextual_missingness(findings):
    return has_title(
        findings, "Group-specific missingness"
    )


def review_missingness(findings):
    return (
        has_title(findings, "Missing values")
        and has_classification(findings, "review")
    )


def review_outlier(findings):
    return (
        has_title(findings, "Potential outliers")
        and has_classification(findings, "review")
    )


results = []


# TEST 1: Clean dataset

clean_df = pd.DataFrame({
    "record_id": range(1, 101),
    "category": ["A", "B", "C", "D"] * 25,
    "measurement": [10, 11, 12, 13, 14] * 20
})

results.append(run_test(
    "Clean dataset - no false findings",
    clean_df,
    no_findings
))


# TEST 2: Small dataset

small_df = pd.DataFrame({
    "record_id": range(1, 13),
    "category": ["A"] * 6 + ["B"] * 6,
    "value": [
        10, 11, 12, np.nan, 14, 15,
        16, 17, 18, 19, 20, 21
    ]
})

results.append(run_test(
    "Small dataset - fewer than 100 rows",
    small_df,
    review_missingness
))


# TEST 3: Entirely missing column

empty_column_df = pd.DataFrame({
    "record_id": range(1, 41),
    "category": ["A"] * 20 + ["B"] * 20,
    "empty_field": [np.nan] * 40
})

results.append(run_test(
    "Entirely missing column",
    empty_column_df,
    lambda findings: (
        has_title(findings, "Entirely empty column")
        and has_classification(findings, "review"),
        "Entirely empty column detected as review."
    )
))


# TEST 4: Numeric and categorical grouping

mixed_df = pd.DataFrame({
    "record_id": range(1, 41),
    "numeric_group": [100] * 20 + [200] * 20,
    "category": ["A"] * 20 + ["B"] * 20,
    "measurement": [np.nan] * 20 + list(range(20, 40))
})

results.append(run_test(
    "Numeric and categorical grouping",
    mixed_df,
    contextual_missingness
))


# TEST 5: Legitimate unusual values

unusual_values = (
    [10, 11, 12, 13, 14] * 18
    + [10, 11, 12, 13]
    + [1000]
)

unusual_df = pd.DataFrame({
    "record_id": range(1, 96),
    "measurement": unusual_values
})

results.append(run_test(
    "Unusual values must be review, not confirmed errors",
    unusual_df,
    review_outlier
))


# TEST 6: Multiple missingness patterns

multiple_df = pd.DataFrame({
    "record_id": range(1, 41),
    "group": ["A"] * 20 + ["B"] * 20,
    "field_one": [np.nan] * 20 + list(range(20, 40)),
    "field_two": list(range(20)) + [np.nan] * 20
})

results.append(run_test(
    "Multiple independent missingness patterns",
    multiple_df,
    lambda findings: (
        has_title(findings, "Group-specific missingness in field_one")
        and has_title(findings, "Group-specific missingness in field_two"),
        "Both missingness patterns should be identified."
    )
))


# TEST 7: Dataset with no categorical columns

numeric_df = pd.DataFrame({
    "record_id": range(1, 41),
    "measurement": [
        np.nan if i in [3, 8, 15, 22, 30] else i
        for i in range(1, 41)
    ]
})

results.append(run_test(
    "Numeric-only dataset",
    numeric_df,
    review_missingness
))


# FINAL SUMMARY

passed_count = sum(results)
failed_count = len(results) - passed_count

print("\n" + "=" * 65)
print("DATAGUARD VALIDATION SUMMARY")
print("=" * 65)

print("Total tests:", len(results))
print("Passed:", passed_count)
print("Failed:", failed_count)

print(
    "Pass percentage:",
    round(passed_count / len(results) * 100, 2),
    "%"
)

if failed_count == 0:
    print("\nAll validation tests passed.")
else:
    print("\nSome tests failed. Review the findings above.")
