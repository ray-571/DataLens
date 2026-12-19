
import time
import numpy as np
import pandas as pd

from quality_engine import detect_quality_issues


def run_test(name, test_function):
    print("\n" + "=" * 65)
    print(f"TEST: {name}")
    print("=" * 65)

    try:
        passed, message = test_function()
        print("\nRESULT:", "PASS" if passed else "FAIL")
        print(message)
        return bool(passed)

    except Exception as error:
        print("\nRESULT: FAIL")
        print("Error:", repr(error))
        return False


def find_finding(findings, text):
    return [
        finding for finding in findings
        if text.lower() in finding["title"].lower()
    ]


def test_required_column():
    df = pd.DataFrame({
        "group": ["A"] * 30 + ["B"] * 30,
        "customer_id": [np.nan] * 30 + list(range(30))
    })

    rules = [
        {
            "type": "required",
            "column": "customer_id"
        }
    ]

    findings = detect_quality_issues(
        df,
        custom_rules=rules
    )

    missing = find_finding(findings, "Missing values in customer_id")
    contextual = find_finding(
        findings,
        "Group-specific missingness in customer_id"
    )

    required_missing_is_issue = any(
        finding["classification"] == "issue"
        for finding in missing
    )

    contextual_detected = len(contextual) > 0

    print("Required-column findings:", len(missing))
    print("Contextual findings:", len(contextual))

    return (
        required_missing_is_issue,
        "Required-column missing values must be classified as issues."
    ) if not required_missing_is_issue else (
        True,
        "Required-column missing values correctly classified as issues."
    )


def test_missing_group_values():
    df = pd.DataFrame({
        "group": ["A"] * 15 + ["B"] * 15 + [np.nan] * 10,
        "measurement": list(range(40))
    })

    findings = detect_quality_issues(df)

    missing_group = find_finding(findings, "Missing values in group")

    return (
        len(missing_group) > 0,
        "Missing values in grouping column were detected."
    )


def test_constant_columns():
    df = pd.DataFrame({
        "record_id": range(1, 101),
        "constant_value": [50] * 100,
        "category": ["A", "B"] * 50
    })

    findings = detect_quality_issues(df)

    outliers = find_finding(findings, "Potential outliers in constant_value")

    return (
        len(outliers) == 0,
        "Constant numeric column should not produce false outlier findings."
    )


def test_near_constant_column():
    df = pd.DataFrame({
        "record_id": range(1, 101),
        "measurement": [10] * 99 + [11]
    })

    findings = detect_quality_issues(df)

    outliers = find_finding(findings, "Potential outliers in measurement")

    return (
        len(outliers) == 0,
        "A small variation in an otherwise constant column should not "
        "automatically be treated as an outlier."
    )


def test_duplicate_groups():
    df = pd.DataFrame({
        "record_id": list(range(1, 21)) + [5, 5, 10, 10, 10],
        "category": ["A"] * 20 + ["A"] * 5,
        "value": list(range(1, 21)) + [5, 5, 10, 10, 10]
    })

    findings = detect_quality_issues(df)
    duplicates = find_finding(findings, "Duplicate rows")

    if not duplicates:
        return False, "Duplicate rows were not detected."

    affected = sum(
        finding["affected_count"]
        for finding in duplicates
    )

    return (
        affected == 5,
        f"Expected 5 duplicate occurrences; detected {affected}."
    )


def test_large_dataset():
    size = 100_000

    df = pd.DataFrame({
        "record_id": range(size),
        "category": ["A", "B", "C", "D"] * (size // 4),
        "measurement": np.arange(size, dtype=np.int64)
    })

    start = time.perf_counter()
    findings = detect_quality_issues(df)
    elapsed = time.perf_counter() - start

    print(f"Rows processed: {size:,}")
    print(f"Execution time: {elapsed:.2f} seconds")
    print(f"Findings: {len(findings)}")

    return (
        len(findings) == 0 and elapsed < 60,
        "Large clean dataset processed without false findings "
        "within the 60-second test limit."
    )


# --------------------------------------------------
# RUN TESTS
# --------------------------------------------------

tests = [
    ("Required-column rules override contextual missingness",
     test_required_column),

    ("Missing values inside grouping columns",
     test_missing_group_values),

    ("Constant numeric columns",
     test_constant_columns),

    ("Near-constant numeric columns",
     test_near_constant_column),

    ("Duplicate groups with repeated records",
     test_duplicate_groups),

    ("Large dataset - 100,000 rows",
     test_large_dataset)
]

results = []

for name, function in tests:
    results.append(run_test(name, function))


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

passed = sum(results)
failed = len(results) - passed

print("\n" + "=" * 65)
print("DATAGUARD ROBUSTNESS SUMMARY")
print("=" * 65)

print("Total tests:", len(results))
print("Passed:", passed)
print("Failed:", failed)
print("Pass percentage:", round(passed / len(results) * 100, 2), "%")

if failed == 0:
    print("\nAll robustness tests passed.")
else:
    print("\nSome robustness tests failed. Engine review required.")
