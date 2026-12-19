# DataLens – Intelligent Data Quality Analysis Platform

DataLens is a web-based platform that helps users assess dataset quality, identify data inconsistencies, and generate executable Python cleaning scripts based on detected issues.

It simplifies the data quality assessment process by combining automated issue detection, quality scoring, detailed reports, and Python-based cleaning code generation in one platform.

## Features

- **Dataset Upload:** Upload datasets in CSV and Excel formats.
- **Data Quality Assessment:** Detect missing values, duplicate records, blank entries, inconsistent formatting, invalid values, and potential anomalies.
- **Quality Scoring:** Calculate an overall dataset quality score based on detected issues.
- **Detailed Analysis Reports:** View detected findings, severity levels, affected columns, and recommendations.
- **Python Cleaning Code Generation:** Generate executable Pandas scripts tailored to the dataset's detected quality issues.
- **Dataset Export:** Export marked datasets for further inspection.
- **Post-Cleaning Validation:** Upload cleaned datasets again to evaluate improvements in data quality.

## How DataLens Works

1. Upload a dataset.
2. Run automated data quality analysis.
3. Review the quality score and detected issues.
4. Generate a Python cleaning script.
5. Execute the script to clean the dataset.
6. Upload the cleaned dataset to assess its updated quality.

## Technology Stack

- Python
- FastAPI
- Pandas
- NumPy
- Jinja2
- HTML, CSS, JavaScript
- OpenPyXL

## Intended Users

DataLens is designed for:

- Students working with academic datasets.
- Data analysts preparing datasets for analysis.
- Researchers evaluating data quality.
- Professionals working with structured datasets.

## Project Objective

The objective of DataLens is to make dataset quality assessment more accessible and practical by identifying data quality issues and translating analysis findings into executable Python cleaning scripts.

---

**Note:** DataLens identifies data quality issues and generates cleaning scripts. Actual dataset cleaning is performed by executing the generated Python code.
