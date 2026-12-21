
# DataLens – Intelligent Data Quality Analysis Platform

DataLens is a web-based platform that helps users assess dataset quality, identify data inconsistencies, and generate executable Python cleaning scripts based on detected issues.

It combines automated data quality analysis, quality scoring, detailed reports, and Python-based cleaning code generation in one platform.

## Features

- **Dataset Upload:** Supports CSV and Excel files.
- **Automated Data Quality Analysis:** Detects missing values, duplicates, blank values, inconsistencies, invalid entries, and potential anomalies.
- **Quality Scoring:** Generates an overall data quality score based on detected issues.
- **Analysis Reports:** Displays findings, classifications, severity, affected columns, and recommendations.
- **Python Code Generation:** Generates executable Pandas-based cleaning scripts based on detected issues.
- **Excel Export:** Exports marked datasets with highlighted issues and a separate marking legend.
- **Post-Cleaning Validation:** Allows users to re-analyze cleaned datasets and evaluate improvements.

## Tech Stack

- **Language:** Python
- **Backend:** FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Template Engine:** Jinja2
- **Data Processing:** Pandas, NumPy
- **Excel Processing:** OpenPyXL
- **Server:** Uvicorn

## Run Locally

### Prerequisites
- Python 3.10 or later
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/ray-571/DataLens.git
cd DataLens
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the Application

```bash
python -m uvicorn main:app --reload
```

### 4. Open in Browser

Visit:

```text
http://127.0.0.1:8000/
```

API documentation:

```text
http://127.0.0.1:8000/docs
```


