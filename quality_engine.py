
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


MAX_EXAMPLES = 10

MISSING_PLACEHOLDERS = {
    "error",
    "unknown",
    "n/a",
    "na",
    "null",
    "none",
    "nan",
    "nat",
}

ANNOTATION_COLUMNS = [
    "DataLens_Flagged",
    "DataLens_Rule_IDs",
    "DataLens_Flagged_Columns",
    "DataLens_Classification",
    "DataLens_Severity",
]


# =========================================================
# 1. SHARED HELPERS
# =========================================================

def _is_text_column(series):
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    )


def _placeholder_mask(series):
    if not _is_text_column(series):
        return pd.Series(False, index=series.index)

    normalized = (
        series.astype("string")
        .str.strip()
        .str.casefold()
    )

    return normalized.isin(MISSING_PLACEHOLDERS).fillna(False)


def _safe_positions(mask):
    return np.flatnonzero(
        mask.fillna(False).to_numpy(dtype=bool)
    ).tolist()


# =========================================================
# 2. FINDING CREATION
# =========================================================

def add_finding(
    findings,
    rule_id,
    category,
    title,
    severity,
    classification,
    description,
    affected_positions,
    affected_columns,
    recommendation,
    suggested_correction=None,
):
    positions = sorted(set(int(p) for p in affected_positions))

    findings.append({
        "rule_id": rule_id,
        "category": category,
        "title": title,
        "severity": severity,
        "classification": classification,
        "description": description,
        "affected_count": len(positions),
        "affected_columns": list(dict.fromkeys(
            str(c) for c in affected_columns
        )),
        "example_rows": [
            p + 1 for p in positions[:MAX_EXAMPLES]
        ],
        "affected_row_positions": positions,
        "recommendation": recommendation,
        "suggested_correction": suggested_correction,
    })


# =========================================================
# 3. QUALITY CHECKS
# =========================================================

def detect_quality_issues(df, custom_rules=None):

    findings = []

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        add_finding(
            findings,
            "DQ001",
            "Completeness",
            "Empty dataset",
            "Critical",
            "issue",
            "The dataset contains no records.",
            [],
            list(df.columns),
            "Upload a dataset containing valid records."
        )
        return findings

    row_count = len(df)
    columns = list(df.columns)

    # -----------------------------------------------------
    # DQ002: Missing values
    # -----------------------------------------------------

    for column in columns:

        missing_mask = df[column].isna()
        count = int(missing_mask.sum())

        if count == 0:
            continue

        add_finding(
            findings,
            "DQ002",
            "Completeness",
            f"Missing values in {column}",
            "High" if count / row_count > 0.2 else "Medium",
            "review",
            (
                f"{count} records contain missing values in this column. "
                "Whether these values are errors depends on the field's meaning."
            ),
            _safe_positions(missing_mask),
            [column],
            (
                "Review missing values and determine whether they should "
                "remain empty, be corrected, or be handled during preprocessing."
            )
        )

    # -----------------------------------------------------
    # DQ003: Exact duplicate rows
    # -----------------------------------------------------

    duplicate_mask = df.duplicated(keep="first")

    if duplicate_mask.any():
        add_finding(
            findings,
            "DQ003",
            "Uniqueness",
            "Duplicate records detected",
            "Medium",
            "review",
            (
                f"{int(duplicate_mask.sum())} rows are exact duplicates "
                "of earlier records."
            ),
            _safe_positions(duplicate_mask),
            columns,
            "Verify whether duplicate records are valid before removing them.",
            "remove_duplicates"
        )

    # -----------------------------------------------------
    # DQ004: Entirely empty columns
    # -----------------------------------------------------

    for column in columns:

        if df[column].isna().all():
            add_finding(
                findings,
                "DQ004",
                "Completeness",
                f"Entirely empty column: {column}",
                "Medium",
                "review",
                "This column contains no non-missing values.",
                range(row_count),
                [column],
                "Check whether the column is required or can be removed."
            )

    # -----------------------------------------------------
    # DQ005: Entirely empty rows
    # -----------------------------------------------------

    empty_row_mask = df.isna().all(axis=1)

    if empty_row_mask.any():
        add_finding(
            findings,
            "DQ005",
            "Completeness",
            "Entirely empty rows",
            "Medium",
            "issue",
            f"{int(empty_row_mask.sum())} rows contain no values.",
            _safe_positions(empty_row_mask),
            columns,
            "Review and remove completely empty rows if they are not required.",
            "remove_rows"
        )

    # -----------------------------------------------------
    # DQ006: Blank text values
    # -----------------------------------------------------

    for column in columns:

        if not _is_text_column(df[column]):
            continue

        blank_mask = (
            df[column].notna()
            & df[column].astype("string").str.strip().eq("").fillna(False)
        )

        if blank_mask.any():
            add_finding(
                findings,
                "DQ006",
                "Completeness",
                f"Blank text values in {column}",
                "Medium",
                "issue",
                (
                    f"{int(blank_mask.sum())} records contain blank strings "
                    "instead of meaningful values."
                ),
                _safe_positions(blank_mask),
                [column],
                (
                    "Replace blank strings with missing values or valid values "
                    "after reviewing the records."
                ),
                "replace_with_missing"
            )

    # -----------------------------------------------------
    # DQ007: Leading or trailing whitespace
    # -----------------------------------------------------

    for column in columns:

        if not _is_text_column(df[column]):
            continue

        string_values = df[column].astype("string")

        whitespace_mask = (
            df[column].notna()
            & string_values.ne(string_values.str.strip()).fillna(False)
        )

        if whitespace_mask.any():
            add_finding(
                findings,
                "DQ007",
                "Consistency",
                f"Unwanted whitespace in {column}",
                "Low",
                "issue",
                (
                    f"{int(whitespace_mask.sum())} records contain "
                    "leading or trailing whitespace."
                ),
                _safe_positions(whitespace_mask),
                [column],
                "Trim unnecessary whitespace from the affected values.",
                "trim_whitespace"
            )

    # -----------------------------------------------------
    # DQ008: Infinite numeric values
    # -----------------------------------------------------

    for column in columns:

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        values = pd.to_numeric(df[column], errors="coerce")

        infinite_mask = pd.Series(
            np.isinf(
                values.to_numpy(dtype=float, na_value=np.nan)
            ),
            index=df.index
        )

        if infinite_mask.any():
            add_finding(
                findings,
                "DQ008",
                "Validity",
                f"Infinite values in {column}",
                "High",
                "issue",
                (
                    f"{int(infinite_mask.sum())} records contain positive "
                    "or negative infinity."
                ),
                _safe_positions(infinite_mask),
                [column],
                (
                    "Investigate the source of infinite values and replace "
                    "them only with valid values."
                ),
                "replace_infinity_with_missing"
            )

    # -----------------------------------------------------
    # DQ009: Statistical outliers using IQR
    # -----------------------------------------------------

    for column in columns:

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        values = pd.to_numeric(
            df[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if len(values) < 5 or values.nunique() < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        numeric_column = pd.to_numeric(
            df[column], errors="coerce"
        )

        outlier_mask = (
            numeric_column.lt(lower_limit)
            | numeric_column.gt(upper_limit)
        )

        if outlier_mask.any():
            add_finding(
                findings,
                "DQ009",
                "Anomaly",
                f"Potential statistical outliers in {column}",
                "Medium",
                "review",
                (
                    f"{int(outlier_mask.sum())} values fall outside the "
                    f"IQR boundaries ({lower_limit:.4f} to "
                    f"{upper_limit:.4f}). Statistical outliers are not "
                    "necessarily incorrect values."
                ),
                _safe_positions(outlier_mask),
                [column],
                (
                    "Investigate unusual values using domain knowledge "
                    "before changing or removing them."
                )
            )

    # -----------------------------------------------------
    # DQ010: Custom numeric range rules
    # -----------------------------------------------------

    findings.extend(
        _evaluate_custom_rules(df, custom_rules or [])
    )

    # -----------------------------------------------------
    # DQ012: Conservative inferred numeric domain checks
    # -----------------------------------------------------

    for column in columns:

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        name = str(column).lower().replace("_", " ").strip()

        values = pd.to_numeric(df[column], errors="coerce")

        lower_limit = None
        upper_limit = None
        constraint = None

        if "latitude" in name or name == "lat":
            lower_limit, upper_limit = -90, 90
            constraint = "latitude must be between -90 and 90"

        elif "longitude" in name or name in {"lon", "lng"}:
            lower_limit, upper_limit = -180, 180
            constraint = "longitude must be between -180 and 180"

        elif any(
            keyword in name
            for keyword in [
                "age",
                "quantity",
                "amount",
                "price",
                "cost",
                "salary",
                "income",
                "count",
                "weight",
                "distance",
            ]
        ):
            lower_limit = 0
            constraint = "value should not be negative"

        if constraint is None:
            continue

        if upper_limit is not None:
            invalid_mask = (
                values.lt(lower_limit)
                | values.gt(upper_limit)
            )
        else:
            invalid_mask = values.lt(lower_limit)

        invalid_mask = invalid_mask.fillna(False)

        if invalid_mask.any():
            add_finding(
                findings,
                "DQ012",
                "Validity",
                f"Possible domain violations in {column}",
                "High",
                "review",
                (
                    f"{int(invalid_mask.sum())} values violate the recognized "
                    f"constraint ({constraint}). Verify the field meaning "
                    "and applicable domain before treating these as errors."
                ),
                _safe_positions(invalid_mask),
                [column],
                (
                    "Verify the values against the actual business rules "
                    "and correct only confirmed violations."
                )
            )

    # -----------------------------------------------------
    # DQ013: Missing-value placeholders
    # -----------------------------------------------------

    for column in columns:

        if not _is_text_column(df[column]):
            continue

        placeholder_mask = _placeholder_mask(df[column])

        if placeholder_mask.any():

            detected_values = sorted(
                df.loc[placeholder_mask, column]
                .astype("string")
                .str.strip()
                .dropna()
                .unique()
                .tolist(),
                key=str.casefold
            )

            add_finding(
                findings,
                "DQ013",
                "Completeness",
                f"Possible missing-value placeholders in {column}",
                "Medium",
                "review",
                (
                    f"{int(placeholder_mask.sum())} records contain "
                    "recognized placeholder values. Detected values: "
                    f"{', '.join(detected_values[:8])}. "
                    "Verify whether these represent missing information."
                ),
                _safe_positions(placeholder_mask),
                [column],
                (
                    "Confirm that these values represent missing information "
                    "before replacing them."
                ),
                "replace_placeholders_with_missing"
            )

    # -----------------------------------------------------
    # DQ014: Invalid numeric values stored as text
    # -----------------------------------------------------

    for column in columns:

        if not _is_text_column(df[column]):
            continue

        text_values = df[column].astype("string").str.strip()

        meaningful_mask = (
            df[column].notna()
            & text_values.ne("").fillna(False)
            & ~_placeholder_mask(df[column])
        )

        meaningful_count = int(meaningful_mask.sum())

        if meaningful_count < 5:
            continue

        numeric_values = pd.to_numeric(
            text_values.where(meaningful_mask),
            errors="coerce"
        )

        valid_numeric_count = int(numeric_values.notna().sum())

        invalid_numeric_mask = (
            meaningful_mask & numeric_values.isna()
        )

        invalid_count = int(invalid_numeric_mask.sum())

        numeric_coverage = valid_numeric_count / meaningful_count

        if numeric_coverage < 0.80 or invalid_count == 0:
            continue

        invalid_examples = (
            df.loc[invalid_numeric_mask, column]
            .astype("string")
            .dropna()
            .unique()
            .tolist()
        )

        add_finding(
            findings,
            "DQ014",
            "Validity",
            f"Possible invalid numeric values in {column}",
            "High",
            "review",
            (
                f"{invalid_count} values in this predominantly numeric "
                f"column cannot be converted to numbers. Numeric coverage "
                f"is {numeric_coverage * 100:.1f}%. "
                f"Examples: {', '.join(invalid_examples[:6])}."
            ),
            _safe_positions(invalid_numeric_mask),
            [column],
            (
                "Verify that this is a numeric field. Correct invalid entries "
                "where possible before converting the column."
            ),
                "coerce_invalid_numeric"
        )

    # -----------------------------------------------------
    # DQ015: Category inconsistencies
    # -----------------------------------------------------

    for column in columns:

        if not _is_text_column(df[column]):
            continue

        original_values = df[column].astype("string")

        valid_mask = (
            df[column].notna()
            & original_values.str.strip().ne("").fillna(False)
            & ~_placeholder_mask(df[column])
        )

        normalized = (
            original_values
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.casefold()
        )

        variants = {}

        for position, normalized_value in enumerate(normalized.tolist()):

            if not valid_mask.iloc[position] or pd.isna(normalized_value):
                continue

            original_value = str(original_values.iloc[position])

            variants.setdefault(normalized_value, set()).add(
                original_value
            )

        inconsistent_groups = {
            key: values
            for key, values in variants.items()
            if len(values) > 1
        }

        if not inconsistent_groups:
            continue

        affected_positions = []

        for position, normalized_value in enumerate(normalized.tolist()):

            if (
                normalized_value in inconsistent_groups
                and valid_mask.iloc[position]
            ):
                affected_positions.append(position)

        examples = [
            " / ".join(sorted(values)[:4])
            for values in list(inconsistent_groups.values())[:5]
        ]

        add_finding(
            findings,
            "DQ015",
            "Consistency",
            f"Inconsistent category formatting in {column}",
            "Low",
            "review",
            (
                f"{len(inconsistent_groups)} category groups contain "
                "different text representations that become identical "
                "after whitespace and case normalization. "
                f"Examples: {'; '.join(examples)}."
            ),
            affected_positions,
            [column],
            (
                "Review the category variants and confirm whether they "
                "represent the same category before standardizing them."
            ),
            "normalize_category_format"
        )

    return findings


# =========================================================
# 4. CUSTOM QUALITY RULES
# =========================================================

def _evaluate_custom_rules(df, custom_rules):

    findings = []

    for index, rule in enumerate(custom_rules, start=1):

        if not isinstance(rule, dict):
            continue

        rule_type = str(rule.get("type", "")).lower()
        column = rule.get("column")

        if column not in df.columns:
            continue

        series = df[column]

        if rule_type == "required":

            invalid_mask = series.isna()

            if _is_text_column(series):
                invalid_mask = invalid_mask | (
                    series.astype("string")
                    .str.strip()
                    .eq("")
                    .fillna(False)
                )

            if invalid_mask.any():

                positions = _safe_positions(invalid_mask)

                findings.append({
                    "rule_id": f"CUSTOM{index:03d}",
                    "category": "Custom Rule",
                    "title": f"Required field violation: {column}",
                    "severity": "High",
                    "classification": "issue",
                    "description": (
                        f"{len(positions)} records have missing or blank "
                        f"values in required field '{column}'."
                    ),
                    "affected_count": len(positions),
                    "affected_columns": [str(column)],
                    "example_rows": [
                        p + 1 for p in positions[:MAX_EXAMPLES]
                    ],
                    "affected_row_positions": positions,
                    "recommendation": (
                        "Provide valid values for this required field "
                        "or investigate why the information is missing."
                    ),
                    "suggested_correction": None,
                })

        elif rule_type == "range":

            if not pd.api.types.is_numeric_dtype(series):
                continue

            minimum = rule.get("min")
            maximum = rule.get("max")

            if minimum is None and maximum is None:
                continue

            values = pd.to_numeric(series, errors="coerce")

            invalid_mask = pd.Series(False, index=df.index)

            if minimum is not None:
                invalid_mask |= values.lt(float(minimum))

            if maximum is not None:
                invalid_mask |= values.gt(float(maximum))

            invalid_mask = invalid_mask.fillna(False)

            if invalid_mask.any():

                positions = _safe_positions(invalid_mask)

                findings.append({
                    "rule_id": f"CUSTOM{index:03d}",
                    "category": "Custom Rule",
                    "title": f"Custom range violation: {column}",
                    "severity": "High",
                    "classification": "issue",
                    "description": (
                        f"{len(positions)} values in '{column}' are outside "
                        f"the configured range "
                        f"({minimum if minimum is not None else '-infinity'} "
                        f"to {maximum if maximum is not None else 'infinity'})."
                    ),
                    "affected_count": len(positions),
                    "affected_columns": [str(column)],
                    "example_rows": [
                        p + 1 for p in positions[:MAX_EXAMPLES]
                    ],
                    "affected_row_positions": positions,
                    "recommendation": (
                        "Verify the configured range and investigate "
                        "the affected values."
                    ),
                    "suggested_correction": None,
                })

    return findings


# =========================================================
# 5. QUALITY SCORE
# =========================================================

def calculate_quality_score(df, findings):
    """
    Original DataLens scoring formula preserved.

    - Actual missing values reduce completeness.
    - Confirmed issues reduce the score through severity-weighted penalty.
    - Review findings and potential outliers do not directly reduce the score.
    - DQ013, DQ014 and DQ015 are review-only and do not change scoring.
    """

    total_records = len(df)
    total_columns = len(df.columns)
    total_cells = total_records * total_columns

    if total_records == 0 or total_cells == 0:
        return {
            "score": 0.0,
            "label": "Insufficient Data",
            "total_records": total_records,
            "flagged_records": 0,
            "issue_records": 0,
            "review_records": 0,
            "potential_outlier_records": 0,
            "completeness_percentage": 0.0,
            "total_findings": len(findings),
            "method": "Completeness and confirmed-issue based indicator",
            "calculation": (
                "Score is based on completeness and confirmed issues. "
                "Review findings and potential outliers are excluded."
            )
        }

    # Original scoring variables.
    missing_cells = set()
    all_flagged_rows = set()
    issue_row_penalties = {}
    review_rows = set()
    outlier_rows = set()

    severity_weights = {
        "Critical": 1.0,
        "High": 0.7,
        "Medium": 0.4,
        "Low": 0.2
    }

    for finding in findings:

        classification = str(
            finding.get("classification", "review")
        ).lower()

        category = str(
            finding.get("category", "")
        ).lower()

        rule_id = str(
            finding.get("rule_id", "")
        ).upper()

        affected_rows = finding.get(
            "affected_row_positions", []
        ) or []

        affected_columns = finding.get(
            "affected_columns", []
        ) or []

        valid_rows = {
            int(row)
            for row in affected_rows
            if isinstance(row, (int, float))
            and 0 <= int(row) < total_records
        }

        all_flagged_rows.update(valid_rows)

        # Original DQ002 completeness calculation.
        if rule_id == "DQ002":

            for row in valid_rows:

                for column in affected_columns:

                    if column in df.columns:
                        missing_cells.add((row, column))

        # Outliers tracked separately.
        if rule_id == "DQ009" or category == "anomaly":
            outlier_rows.update(valid_rows)

        if classification == "review":
            review_rows.update(valid_rows)

        # Original confirmed-issue penalty.
        # DQ013, DQ014 and DQ015 are review findings,
        # so they do not enter this calculation.
        if classification in ("issue", "error", "confirmed"):

            weight = severity_weights.get(
                finding.get("severity", "Medium"),
                0.4
            )

            for row in valid_rows:

                issue_row_penalties[row] = max(
                    issue_row_penalties.get(row, 0),
                    weight
                )

    # Original completeness formula.
    completeness_percentage = (
        100 * (1 - len(missing_cells) / total_cells)
    )

    # Original confirmed issue penalty.
    issue_penalty = (
        sum(issue_row_penalties.values()) / total_records
    ) * 100

    # Original final score formula.
    score = max(
        0.0,
        min(100.0, completeness_percentage - issue_penalty)
    )

    score = round(score, 2)

    completeness_percentage = round(
        completeness_percentage, 2
    )

    if score >= 90:
        label = "Excellent"
    elif score >= 75:
        label = "Good"
    elif score >= 50:
        label = "Needs Attention"
    else:
        label = "Poor"

    return {
        "score": score,
        "label": label,
        "total_records": total_records,
        "flagged_records": len(all_flagged_rows),
        "issue_records": len(issue_row_penalties),
        "review_records": len(review_rows),
        "potential_outlier_records": len(outlier_rows),
        "completeness_percentage": completeness_percentage,
        "total_findings": len(findings),
        "method": "Completeness and confirmed-issue based indicator",
        "calculation": (
            "Completeness percentage minus severity-weighted "
            "confirmed issue penalty. Potential outliers and "
            "uncertain review findings do not directly reduce "
            "the score."
        )
    }


# =========================================================
# 6. MARKED DATASET EXPORT
# =========================================================

def create_marked_dataset(df, findings):

    marked_df = df.copy()

    flagged = [[] for _ in range(len(df))]
    flagged_columns = [[] for _ in range(len(df))]
    classifications = [[] for _ in range(len(df))]
    severities = [[] for _ in range(len(df))]

    for finding in findings:

        rule_id = str(finding.get("rule_id", ""))
        classification = str(
            finding.get("classification", "review")
        )
        severity = str(finding.get("severity", "Medium"))

        positions = finding.get("affected_row_positions", [])
        columns = finding.get("affected_columns", [])

        for position in positions:

            if position < 0 or position >= len(df):
                continue

            flagged[position].append(rule_id)

            flagged_columns[position].extend(
                str(column) for column in columns
            )

            classifications[position].append(classification)
            severities[position].append(severity)

    marked_df["DataLens_Flagged"] = [
        "Yes" if rules else "No"
        for rules in flagged
    ]

    marked_df["DataLens_Rule_IDs"] = [
        ", ".join(dict.fromkeys(rules))
        for rules in flagged
    ]

    marked_df["DataLens_Flagged_Columns"] = [
        ", ".join(dict.fromkeys(columns))
        for columns in flagged_columns
    ]

    marked_df["DataLens_Classification"] = [
        ", ".join(dict.fromkeys(values))
        for values in classifications
    ]

    marked_df["DataLens_Severity"] = [
        ", ".join(dict.fromkeys(values))
        for values in severities
    ]

    return marked_df


# =========================================================
# 7. CORRECTION PREVIEW
# =========================================================

def generate_correction_preview(df, findings):

    previews = []

    supported_corrections = {
        "remove_rows",
        "remove_duplicates",
        "replace_with_missing",
        "trim_whitespace",
        "replace_infinity_with_missing",
        "replace_placeholders_with_missing",
        "coerce_invalid_numeric",
        "normalize_category_format",
    }

    for finding in findings:

        correction = finding.get("suggested_correction")

        if correction not in supported_corrections:
            continue

        positions = [
            int(position)
            for position in finding.get("affected_row_positions", [])
            if isinstance(position, (int, float))
            and 0 <= int(position) < len(df)
        ]

        columns = [
            column
            for column in finding.get("affected_columns", [])
            if column in df.columns
        ]

        previews.append({
            "rule_id": finding["rule_id"],
            "title": finding["title"],
            "correction": correction,
            "affected_count": len(positions),
            "affected_columns": columns,
            "example_rows": finding.get("example_rows", []),
            "affected_row_positions": positions,
            "approved": False,
        })

    return previews


def apply_approved_corrections(df, previews, approvals):

    corrected_df = df.copy()

    approved_ids = {
        rule_id
        for rule_id, approved in approvals.items()
        if approved
    }

    remove_positions = set()
    cell_corrections = {}

    for preview in previews:

        if preview["rule_id"] not in approved_ids:
            continue

        correction = preview["correction"]
        positions = preview.get("affected_row_positions", [])
        columns = preview.get("affected_columns", [])

        if correction in ("remove_rows", "remove_duplicates"):
            remove_positions.update(positions)
            continue

        for position in positions:

            if not (0 <= position < len(df)):
                continue

            for column in columns:

                if column not in df.columns:
                    continue

                cell_corrections.setdefault(
                    (position, column), set()
                ).add(correction)

    for (position, column), corrections in cell_corrections.items():

        column_position = corrected_df.columns.get_loc(column)

        value = corrected_df.iat[
            position, column_position
        ]

        if "trim_whitespace" in corrections and isinstance(value, str):
            value = value.strip()

        if "replace_with_missing" in corrections:
            value = np.nan

        if "replace_infinity_with_missing" in corrections:

            if isinstance(value, (int, float, np.number)) and np.isinf(value):
                value = np.nan

        if "replace_placeholders_with_missing" in corrections:

            if (
                isinstance(value, str)
                and value.strip().casefold() in MISSING_PLACEHOLDERS
            ):
                value = np.nan

        if "coerce_invalid_numeric" in corrections:

            value = pd.to_numeric(
                pd.Series([value]), errors="coerce"
            ).iloc[0]

        if "normalize_category_format" in corrections:

            if isinstance(value, str):
                value = " ".join(value.split()).casefold()

        corrected_df.iat[
            position, column_position
        ] = value

    if remove_positions:

        valid_positions = [
            position
            for position in remove_positions
            if 0 <= position < len(corrected_df)
        ]

        corrected_df = corrected_df.drop(
            corrected_df.index[valid_positions]
        )

    return corrected_df.reset_index(drop=True)


# =========================================================
# 8. DATASET COMPARISON
# =========================================================

def compare_datasets(first_df, second_df):

    first_columns = list(first_df.columns)
    second_columns = list(second_df.columns)

    first_set = set(first_columns)
    second_set = set(second_columns)

    common_columns = [
        column for column in first_columns
        if column in second_set
    ]

    schema_changes = {
        "added_columns": [
            str(c) for c in second_columns if c not in first_set
        ],
        "removed_columns": [
            str(c) for c in first_columns if c not in second_set
        ],
        "common_columns": [
            str(c) for c in common_columns
        ],
    }

    type_changes = []

    for column in common_columns:

        first_type = str(first_df[column].dtype)
        second_type = str(second_df[column].dtype)

        if first_type != second_type:
            type_changes.append({
                "column": str(column),
                "first_dataset_type": first_type,
                "second_dataset_type": second_type,
            })

    distribution_changes = []

    for column in common_columns:

        if (
            not pd.api.types.is_numeric_dtype(first_df[column])
            or not pd.api.types.is_numeric_dtype(second_df[column])
        ):
            continue

        first_values = pd.to_numeric(
            first_df[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        second_values = pd.to_numeric(
            second_df[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if first_values.empty or second_values.empty:
            continue

        first_mean = float(first_values.mean())
        second_mean = float(second_values.mean())

        first_std = float(first_values.std())
        second_std = float(second_values.std())

        mean_change_percent = None

        if first_mean != 0:
            mean_change_percent = round(
                (
                    (second_mean - first_mean) / abs(first_mean)
                ) * 100,
                2
            )

        distribution_changes.append({
            "column": str(column),
            "first_mean": round(first_mean, 4),
            "second_mean": round(second_mean, 4),
            "mean_change_percent": mean_change_percent,
            "first_std": round(first_std, 4),
            "second_std": round(second_std, 4),
        })

    return {
        "first_dataset": {
            "rows": len(first_df),
            "columns": len(first_df.columns),
        },
        "second_dataset": {
            "rows": len(second_df),
            "columns": len(second_df.columns),
        },
        "row_difference": len(second_df) - len(first_df),
        "column_difference": len(second_df.columns) - len(first_df.columns),
        "schema_changes": schema_changes,
        "data_type_changes": type_changes,
        "numeric_distribution_comparison": distribution_changes,
        "note": (
            "This is a descriptive comparison. Numeric mean and standard "
            "deviation changes do not independently establish statistical "
            "data drift."
        )
    }


# =========================================================
# 9. DATASET LOADER
# =========================================================

def load_dataset(file_path):

    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".csv":

        encodings = [
            "utf-8",
            "utf-8-sig",
            "cp1252",
            "latin-1",
        ]

        last_error = None

        for encoding in encodings:

            try:
                return pd.read_csv(
                    file_path,
                    encoding=encoding,
                    low_memory=False
                )

            except UnicodeDecodeError as exc:
                last_error = exc

        raise ValueError(
            f"Unable to decode CSV file: {last_error}"
        )

    elif extension in {".xlsx", ".xlsm"}:

        sheets = pd.read_excel(
            file_path,
            sheet_name=None
        )

        valid_sheets = [
            dataframe
            for dataframe in sheets.values()
            if not dataframe.empty
        ]

        if not valid_sheets:
            return pd.DataFrame()

        first_columns = list(valid_sheets[0].columns)

        if all(
            list(sheet.columns) == first_columns
            for sheet in valid_sheets
        ):
            return pd.concat(
                valid_sheets,
                ignore_index=True
            )

        raise ValueError(
            "Excel sheets have different column structures. "
            "Please upload a workbook with matching sheet columns."
        )

    elif extension == ".xls":
        return pd.read_excel(file_path)

    else:
        raise ValueError(
            "Unsupported file format. Use CSV or Excel."
        )


# =========================================================
# 10. COMMAND LINE INTERFACE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="DataLens Data Quality Analysis"
    )

    parser.add_argument(
        "file",
        help="Path to CSV or Excel dataset"
    )

    parser.add_argument(
        "--rules",
        help="JSON file containing custom quality rules"
    )

    parser.add_argument(
        "--output",
        default=".",
        help="Output directory"
    )

    args = parser.parse_args()

    dataset_path = Path(args.file)
    output_dir = Path(args.output)

    output_dir.mkdir(parents=True, exist_ok=True)

    custom_rules = []

    if args.rules:

        with open(args.rules, "r", encoding="utf-8") as rule_file:
            custom_rules = json.load(rule_file)

    df = load_dataset(dataset_path)

    findings = detect_quality_issues(
        df,
        custom_rules=custom_rules
    )

    score = calculate_quality_score(df, findings)

    marked_df = create_marked_dataset(df, findings)

    marked_path = output_dir / "marked_dataset.csv"
    marked_df.to_csv(marked_path, index=False)

    report = {
        "filename": dataset_path.name,
        "rows": len(df),
        "columns": len(df.columns),
        "quality_score": score,
        "total_findings": len(findings),
        "findings": findings,
    }

    report_path = output_dir / "quality_report.json"

    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(
            report,
            report_file,
            indent=4,
            default=str
        )

    print("\nDataLens Analysis Complete")
    print("--------------------------")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Quality Score: {score['score']}/100")
    print(f"Quality Label: {score['label']}")
    print(f"Total Findings: {len(findings)}")
    print(f"Marked CSV: {marked_path}")
    print(f"Quality Report: {report_path}")


if __name__ == "__main__":
    main()
