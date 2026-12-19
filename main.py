
from pathlib import Path
from datetime import datetime, timezone
import json
import uuid

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    Body,
    Request,
)
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates

from quality_engine import (
    detect_quality_issues,
    load_dataset,
    calculate_quality_score,
    create_marked_dataset,
    compare_datasets,
)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"
EXPORT_DIR = BASE_DIR / "exports"
METADATA_DIR = BASE_DIR / "metadata"

for directory in [
    UPLOAD_DIR,
    REPORT_DIR,
    EXPORT_DIR,
    METADATA_DIR,
]:
    directory.mkdir(exist_ok=True)

app = FastAPI(
    title="DataLens",
    description="Intelligent Data Quality & Analysis Platform",
    version="1.0.0"
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
templates.env.cache = None

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".xlsm"}
MAX_FILE_SIZE = 50 * 1024 * 1024

ACTIVE_DATASET_ID = None


# =========================================================
# EXCEL STYLING
# =========================================================

def create_styled_excel_export(df, findings, output_path):

    marked_df = create_marked_dataset(df, findings)

    marked_df.to_excel(
        output_path,
        index=False,
        sheet_name="Marked Dataset"
    )

    workbook = load_workbook(output_path)
    worksheet = workbook["Marked Dataset"]

    red_fill = PatternFill(
        fill_type="solid",
        fgColor="FCE4E4"
    )

    orange_fill = PatternFill(
        fill_type="solid",
        fgColor="FCE8CC"
    )

    header_fill = PatternFill(
        fill_type="solid",
        fgColor="173D2C"
    )

    annotation_fill = PatternFill(
        fill_type="solid",
        fgColor="E8F3EC"
    )

    white_font = Font(
        color="FFFFFF",
        bold=True
    )

    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = white_font
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    worksheet.row_dimensions[1].height = 25

    column_positions = {
        str(column): index + 1
        for index, column in enumerate(marked_df.columns)
    }

    max_row = len(marked_df) + 1

    for finding in findings:

        rule_id = finding.get("rule_id", "")
        classification = finding.get("classification", "review")

        fill = (
            red_fill
            if classification == "issue" or rule_id == "DQ002"
            else orange_fill
        )

        affected_columns = finding.get("affected_columns", [])
        affected_rows = finding.get("affected_row_positions", [])

        for column_name in affected_columns:

            column_number = column_positions.get(str(column_name))

            if column_number is None:
                continue

            for row_position in affected_rows:

                try:
                    excel_row = int(row_position) + 2
                except (TypeError, ValueError):
                    continue

                if 2 <= excel_row <= max_row:
                    worksheet.cell(
                        row=excel_row,
                        column=column_number
                    ).fill = fill

    for column_number, column_name in enumerate(
        marked_df.columns,
        start=1
    ):

        if str(column_name).startswith("DataLens_"):

            for row_number in range(2, max_row + 1):
                worksheet.cell(
                    row=row_number,
                    column=column_number
                ).fill = annotation_fill

    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions

    # Optimized column width calculation
    sample_size = min(len(marked_df), 200)

    for column_number, column_name in enumerate(
        marked_df.columns,
        start=1
    ):

        values = marked_df.iloc[:sample_size, column_number - 1]

        max_length = max(
            [len(str(column_name))]
            + [
                len(str(value))
                for value in values
                if value is not None and not pd.isna(value)
            ]
        )

        worksheet.column_dimensions[
            get_column_letter(column_number)
        ].width = min(max(max_length + 3, 12), 35)

    legend = workbook.create_sheet("Legend")

    legend["A1"] = "DataLens - Marking Legend"
    legend["A1"].font = Font(
        bold=True,
        size=15,
        color="FFFFFF"
    )
    legend["A1"].fill = header_fill
    legend.merge_cells("A1:B1")

    legend["A3"] = "Marking"
    legend["B3"] = "Meaning"

    for cell in legend[3]:
        cell.font = Font(bold=True)

    legend["A4"] = "Confirmed issue / missing value"
    legend["A4"].fill = red_fill
    legend["B4"] = "Requires attention or correction"

    legend["A5"] = "Potential issue / review"
    legend["A5"].fill = orange_fill
    legend["B5"] = "Needs further verification"

    legend["A7"] = "DataLens annotation columns"
    legend["A7"].fill = annotation_fill
    legend["B7"] = (
        "Contain detected rule IDs, classifications and severity."
    )

    legend.column_dimensions["A"].width = 38
    legend.column_dimensions["B"].width = 55

    workbook.save(output_path)

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_dataset_path(dataset_id: str):

    try:
        uuid.UUID(dataset_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID."
        )

    matching_files = list(UPLOAD_DIR.glob(f"{dataset_id}.*"))

    if not matching_files:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found."
        )

    return matching_files[0]


def get_original_filename(dataset_id: str):

    metadata_path = METADATA_DIR / f"{dataset_id}.json"

    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        return metadata.get("original_filename", "dataset")

    return "dataset"


def get_dataset_preview(dataset_path):

    df = load_dataset(str(dataset_path))

    preview_df = df.head(10).copy()

    preview_df.columns = [
        str(column) for column in preview_df.columns
    ]

    preview = json.loads(
        preview_df.to_json(
            orient="records",
            date_format="iso"
        )
    )

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": [
            str(column) for column in df.columns
        ],
        "preview": preview
    }


def get_public_report(report):

    public_report = report.copy()
    public_findings = []

    for finding in report.get("findings", []):

        public_finding = finding.copy()
        public_finding.pop("affected_row_positions", None)

        if isinstance(public_finding.get("example_rows"), list):
            public_finding["example_rows"] = (
                public_finding["example_rows"][:5]
            )

        public_findings.append(public_finding)

    public_report["findings"] = public_findings

    return public_report


def get_dataset_history():

    history = []

    for metadata_path in METADATA_DIR.glob("*.json"):

        dataset_id = metadata_path.stem

        try:
            uuid.UUID(dataset_id)
        except ValueError:
            continue

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            dataset_path = get_dataset_path(dataset_id)

            report_path = REPORT_DIR / f"{dataset_id}.json"
            report_exists = report_path.exists()

            report = {}

            if report_exists:
                with report_path.open("r", encoding="utf-8") as file:
                    report = json.load(file)

            uploaded_at = metadata.get("uploaded_at")

            if not uploaded_at:
                uploaded_at = datetime.fromtimestamp(
                    metadata_path.stat().st_mtime,
                    tz=timezone.utc
                ).isoformat()

            quality = report.get("quality_score")

            if isinstance(quality, dict):
                quality = quality.get("score")

            history.append({
                "dataset_id": dataset_id,
                "filename": metadata.get(
                    "original_filename",
                    dataset_path.name
                ),
                "uploaded_at": uploaded_at,
                "file_size": dataset_path.stat().st_size,
                "status": "Analyzed" if report_exists else "Uploaded",
                "rows": report.get("rows"),
                "columns": report.get("columns"),
                "quality_score": quality,
                "total_findings": report.get("total_findings"),
            })

        except (OSError, ValueError, json.JSONDecodeError):
            continue

    history.sort(
        key=lambda item: item["uploaded_at"],
        reverse=True
    )

    return history


# =========================================================
# PAGE ROUTES
# =========================================================

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={}
    )


@app.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="upload.html",
        context={}
    )


@app.get("/analysis", response_class=HTMLResponse)
async def quality_analysis_page(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="analysis.html",
        context={}
    )


@app.get("/history", response_class=HTMLResponse)
async def history_page(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="history.html",
        context={}
    )


@app.get("/reports", response_class=HTMLResponse)
async def reports_page(request: Request):
    reports = []

    if ACTIVE_DATASET_ID:
        reports = [
            dataset
            for dataset in get_dataset_history()
            if dataset["dataset_id"] == ACTIVE_DATASET_ID
            and dataset["status"] == "Analyzed"
        ]

    return templates.TemplateResponse(
        request=request,
        name="reports.html",
        context={"reports": reports}
    )


@app.get("/cleaning-code", response_class=HTMLResponse)
async def cleaning_code_page(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="cleaning_code.html",
        context={}
    )


# =========================================================
# ACTIVE DATASET API
# =========================================================

@app.get("/api/active-dataset")
async def get_active_dataset():

    if not ACTIVE_DATASET_ID:
        return {
            "dataset": None,
            "report": None
        }

    dataset_id = ACTIVE_DATASET_ID

    try:

        dataset_path = get_dataset_path(dataset_id)

        metadata_path = METADATA_DIR / f"{dataset_id}.json"

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        preview_data = get_dataset_preview(dataset_path)

        report_path = REPORT_DIR / f"{dataset_id}.json"

        report = None
        status = "Uploaded"

        if report_path.exists():

            with report_path.open("r", encoding="utf-8") as file:
                report = get_public_report(json.load(file))

            status = "Analyzed"

        dataset = {
            "dataset_id": dataset_id,
            "filename": metadata.get("original_filename", "dataset"),
            "uploaded_at": metadata.get("uploaded_at"),
            "file_size": dataset_path.stat().st_size,
            "size_bytes": dataset_path.stat().st_size,
            "status": status,
            **preview_data
        }

        return {
            "dataset": dataset,
            "report": report
        }

    except HTTPException:
        raise

    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to restore active dataset: {exc}"
        )


# =========================================================
# DATASET HISTORY API
# =========================================================

@app.get("/api/history")
async def dataset_history():

    history = get_dataset_history()

    return {
        "total": len(history),
        "datasets": history
    }


# =========================================================
# UPLOAD DATASET
# =========================================================

@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):

    global ACTIVE_DATASET_ID

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please select a file."
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and Excel files are supported."
        )

    dataset_id = str(uuid.uuid4())
    safe_name = Path(file.filename).name

    stored_path = UPLOAD_DIR / f"{dataset_id}{extension}"
    metadata_path = METADATA_DIR / f"{dataset_id}.json"

    size = 0

    try:

        with stored_path.open("wb") as destination:

            while chunk := await file.read(1024 * 1024):

                size += len(chunk)

                if size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds the 50 MB limit."
                    )

                destination.write(chunk)

    except Exception:

        stored_path.unlink(missing_ok=True)
        raise

    try:

        df = load_dataset(str(stored_path))

        if df.empty:
            raise ValueError(
                "The uploaded dataset contains no records."
            )

        if len(df.columns) == 0:
            raise ValueError(
                "The uploaded dataset has no columns."
            )

        metadata = {
            "dataset_id": dataset_id,
            "original_filename": safe_name,
            "uploaded_at": datetime.now(timezone.utc).isoformat()
        }

        with metadata_path.open(
            "w",
            encoding="utf-8"
        ) as metadata_file:

            json.dump(metadata, metadata_file, indent=4)

    except Exception as exc:

        stored_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail=f"Unable to read dataset: {exc}"
        )

    ACTIVE_DATASET_ID = dataset_id

    preview_data = get_dataset_preview(stored_path)

    return {
        "dataset_id": dataset_id,
        "filename": safe_name,
        "size_bytes": size,
        **preview_data
    }


# =========================================================
# ANALYZE DATASET
# =========================================================

@app.post("/api/analyze/{dataset_id}")
async def analyze_dataset(
    dataset_id: str,
    custom_rules: list[dict] | None = Body(default=None)
):

    dataset_path = get_dataset_path(dataset_id)

    try:

        df = load_dataset(str(dataset_path))

        findings = detect_quality_issues(
            df,
            custom_rules=custom_rules or []
        )

        quality_score = calculate_quality_score(
            df,
            findings
        )

        original_filename = get_original_filename(dataset_id)

        report = {
            "dataset_id": dataset_id,
            "filename": original_filename,
            "rows": len(df),
            "columns": len(df.columns),
            "quality_score": quality_score,
            "total_findings": len(findings),
            "findings": findings
        }

        report_path = REPORT_DIR / f"{dataset_id}.json"

        with report_path.open(
            "w",
            encoding="utf-8"
        ) as output:

            json.dump(
                report,
                output,
                indent=4,
                default=str
            )

        return get_public_report(report)

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {exc}"
        )


# =========================================================
# GET QUALITY REPORT
# =========================================================

@app.get("/api/report/{dataset_id}")
async def get_report(dataset_id: str):

    try:
        uuid.UUID(dataset_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID."
        )

    report_path = REPORT_DIR / f"{dataset_id}.json"

    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Analysis report not found."
        )

    with report_path.open(
        "r",
        encoding="utf-8"
    ) as report_file:

        report = json.load(report_file)

    return get_public_report(report)


# =========================================================
# MARKED EXCEL EXPORT
# =========================================================

@app.get("/api/export/{dataset_id}")
async def export_marked_dataset(dataset_id: str):

    dataset_path = get_dataset_path(dataset_id)

    report_path = REPORT_DIR / f"{dataset_id}.json"

    if not report_path.exists():
        raise HTTPException(
            status_code=400,
            detail="Please analyze the dataset before exporting."
        )

    try:

        df = load_dataset(str(dataset_path))

        with report_path.open(
            "r",
            encoding="utf-8"
        ) as report_file:

            report = json.load(report_file)

        original_filename = get_original_filename(dataset_id)
        original_stem = Path(original_filename).stem

        download_filename = f"{original_stem}_marked.xlsx"
        export_path = EXPORT_DIR / f"{dataset_id}_marked.xlsx"

        create_styled_excel_export(
            df,
            report["findings"],
            export_path
        )

        return FileResponse(
            path=export_path,
            filename=download_filename,
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )
        )

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Export failed: {exc}"
        )


# =========================================================
# DATASET COMPARISON API
# =========================================================

@app.post("/api/compare")
async def compare_uploaded_datasets(
    first_file: UploadFile = File(...),
    second_file: UploadFile = File(...)
):

    first_extension = Path(
        first_file.filename or ""
    ).suffix.lower()

    second_extension = Path(
        second_file.filename or ""
    ).suffix.lower()

    if (
        first_extension not in ALLOWED_EXTENSIONS
        or second_extension not in ALLOWED_EXTENSIONS
    ):
        raise HTTPException(
            status_code=400,
            detail="Only CSV and Excel files are supported."
        )

    first_path = None
    second_path = None

    try:

        first_id = str(uuid.uuid4())
        second_id = str(uuid.uuid4())

        first_path = UPLOAD_DIR / f"{first_id}{first_extension}"
        second_path = UPLOAD_DIR / f"{second_id}{second_extension}"

        total_size = 0

        for upload, destination in [
            (first_file, first_path),
            (second_file, second_path)
        ]:

            file_size = 0

            with destination.open("wb") as output:

                while chunk := await upload.read(1024 * 1024):

                    file_size += len(chunk)
                    total_size += len(chunk)

                    if (
                        file_size > MAX_FILE_SIZE
                        or total_size > 2 * MAX_FILE_SIZE
                    ):
                        raise HTTPException(
                            status_code=413,
                            detail="Comparison upload size limit exceeded."
                        )

                    output.write(chunk)

        first_df = load_dataset(str(first_path))
        second_df = load_dataset(str(second_path))

        if first_df.empty or second_df.empty:
            raise ValueError(
                "Both datasets must contain records."
            )

        comparison = compare_datasets(
            first_df,
            second_df
        )

        return {
            "first_filename": Path(first_file.filename).name,
            "second_filename": Path(second_file.filename).name,
            "comparison": comparison
        }

    except HTTPException:
        raise

    except Exception as exc:

        raise HTTPException(
            status_code=400,
            detail=f"Dataset comparison failed: {exc}"
        )

    finally:

        if first_path:
            first_path.unlink(missing_ok=True)

        if second_path:
            second_path.unlink(missing_ok=True)
@app.get("/about", response_class=HTMLResponse)
async def about_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="about.html",
        context={}
    )

# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "application": "DataLens"
    }
