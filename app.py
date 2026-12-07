import os
import re
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from io import BytesIO

import gspread
import numpy as np
from flask import Flask, render_template, request, jsonify
from google.oauth2.service_account import Credentials
from PIL import Image, UnidentifiedImageError

from model_logic import (
    train_and_predict_next_od,
    estimate_harvest_time,
    recommend_kno3,
    recommend_pineapple,
    recommend_co2,
    classify_culture_health
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

SPREADSHEET_NAME = "Algae_Data_Master"
METADATA_SHEET_NAME = "Container_Metadata"
METADATA_HEADERS = ["Container", "CultureStartDate"]
VALID_CONTAINER_RE = re.compile(r"^[A-Za-z0-9_-]{1,50}$")

STANDARD_HEADERS = [
    "Container",
    "Date",
    "Time",
    "Day",
    "SystemType",
    "ContainerType",
    "CultureCondition",
    "Volume(L)",
    "SamplingVolume(L)",
    "PreviousOD",
    "OD1",
    "OD2",
    "OD3",
    "AvgOD",
    "pH1",
    "pH2",
    "pH3",
    "AvgPH",
    "Nitrate",
    "NitrateStatus",
    "PineappleDose",
    "KNO3Dose",
    "AirFlowRate_L_min",
    "CO2Status",
    "CO2FlowRate_L_min",
    "CO2Duration_min",
    "ImageUploaded",
    "ImageMeanR",
    "ImageMeanG",
    "ImageMeanB",
    "ImageBrightness",
    "ImageGreenIndex",
    "ImageExcessGreen",
    "ImageBrownIndex",
    "NextOD_Predicted",
    "HarvestTargetOD",
    "DaysToHarvest",
    "HarvestStatus",
    "HarvestReadiness(%)",
    "KNO3_Advice",
    "Pineapple_Advice",
    "CO2_Advice",
    "CultureHealth",
    "Biomass_g",
    "Harvested",
    "Notes"
]

_cached_client = None


def get_google_client():
    global _cached_client
    if _cached_client is not None:
        return _cached_client

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive"
    ]

    creds_json = os.environ.get("GOOGLE_CREDENTIALS")
    if not creds_json:
        raise ValueError("GOOGLE_CREDENTIALS not found in Render Environment Variables.")

    try:
        creds_dict = json.loads(creds_json)
    except json.JSONDecodeError:
        raise ValueError("GOOGLE_CREDENTIALS is not valid JSON. Check your Render environment variable.")

    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    _cached_client = gspread.authorize(creds)
    return _cached_client


def get_spreadsheet():
    client = get_google_client()
    return client.open(SPREADSHEET_NAME)


def validate_container_name(container):
    if not container or not VALID_CONTAINER_RE.match(container):
        raise ValueError("Invalid container name. Use letters, numbers, underscores, or hyphens only.")


def ensure_header_from_values(worksheet, values):
    if not values:
        worksheet.append_row(STANDARD_HEADERS)
        return [STANDARD_HEADERS]

    if values[0] != STANDARD_HEADERS:
        worksheet.resize(rows=max(len(values), 1000), cols=len(STANDARD_HEADERS))
        worksheet.update("A1", [STANDARD_HEADERS])
        values[0] = STANDARD_HEADERS

    return values


def optional_float(form_value):
    if form_value is None or str(form_value).strip() == "":
        return ""
    return float(form_value)


def safe_parse_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (ValueError, TypeError):
        return None


def get_previous_od_from_history(historical_data, current_avg_od):
    if not historical_data or len(historical_data) <= 1:
        return current_avg_od

    headers = historical_data[0]
    avg_od_idx = headers.index("AvgOD") if "AvgOD" in headers else 13

    for row in reversed(historical_data[1:]):
        if len(row) > avg_od_idx:
            last_avg_od = safe_parse_float(row[avg_od_idx])
            if last_avg_od is not None:
                return round(last_avg_od, 4)

    return current_avg_od


def extract_image_features(image_file):
    if not image_file or image_file.filename == "":
        return {
            "ImageUploaded": "No",
            "ImageMeanR": "",
            "ImageMeanG": "",
            "ImageMeanB": "",
            "ImageBrightness": "",
            "ImageGreenIndex": "",
            "ImageExcessGreen": "",
            "ImageBrownIndex": ""
        }

    try:
        image_bytes = image_file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise ValueError("Uploaded file is not a valid PNG or JPEG image.")

    image = image.resize((300, 300))
    arr = np.asarray(image, dtype=np.float64)

    mean_r = float(arr[:, :, 0].mean())
    mean_g = float(arr[:, :, 1].mean())
    mean_b = float(arr[:, :, 2].mean())

    brightness = (mean_r + mean_g + mean_b) / 3.0
    rgb_total = mean_r + mean_g + mean_b

    if rgb_total == 0:
        green_index = 0.0
        brown_index = 0.0
    else:
        green_index = mean_g / rgb_total
        brown_index = (mean_r + mean_g) / rgb_total

    excess_green = (2.0 * mean_g) - mean_r - mean_b

    return {
        "ImageUploaded": "Yes",
        "ImageMeanR": round(mean_r, 3),
        "ImageMeanG": round(mean_g, 3),
        "ImageMeanB": round(mean_b, 3),
        "ImageBrightness": round(brightness, 3),
        "ImageGreenIndex": round(green_index, 5),
        "ImageExcessGreen": round(excess_green, 3),
        "ImageBrownIndex": round(brown_index, 5)
    }


def apply_harvest_override(harvest_status, avg_ph, co2_status):
    if harvest_status == "READY TO HARVEST":
        return {
            "kno3_advice": "No KNO3 addition - harvest target reached",
            "pineapple_advice": "No pineapple addition - harvest target reached",
            "co2_advice": recommend_co2(avg_ph, co2_status)
        }
    return None


def get_or_create_metadata_worksheet(spreadsheet):
    try:
        metadata_ws = spreadsheet.worksheet(METADATA_SHEET_NAME)
    except gspread.exceptions.WorksheetNotFound:
        metadata_ws = spreadsheet.add_worksheet(
            title=METADATA_SHEET_NAME,
            rows=1000,
            cols=len(METADATA_HEADERS)
        )
        metadata_ws.append_row(METADATA_HEADERS)
        return metadata_ws, [METADATA_HEADERS]

    values = metadata_ws.get_all_values()
    if not values:
        metadata_ws.append_row(METADATA_HEADERS)
        values = [METADATA_HEADERS]
    elif values[0] != METADATA_HEADERS:
        metadata_ws.resize(rows=max(len(values), 1000), cols=len(METADATA_HEADERS))
        metadata_ws.update("A1", [METADATA_HEADERS])
        values[0] = METADATA_HEADERS

    return metadata_ws, values


def get_container_start_date(spreadsheet, container):
    _, values = get_or_create_metadata_worksheet(spreadsheet)
    for row in values[1:]:
        if len(row) >= 2 and row[0] == container and row[1]:
            return row[1]
    return ""


def save_container_start_date(spreadsheet, container, culture_start_date):
    metadata_ws, values = get_or_create_metadata_worksheet(spreadsheet)
    for idx, row in enumerate(values[1:], start=2):
        if len(row) >= 1 and row[0] == container:
            metadata_ws.update(f"B{idx}", [[culture_start_date]])
            return
    metadata_ws.append_row([container, culture_start_date])


def calculate_culture_day(culture_start_date, data_collection_date):
    start_dt = datetime.strptime(culture_start_date, "%Y-%m-%d").date()
    collection_dt = datetime.strptime(data_collection_date, "%Y-%m-%d").date()

    if collection_dt < start_dt:
        raise ValueError("Data collection date cannot be earlier than the culture start date.")

    return (collection_dt - start_dt).days + 1


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "status": "error",
        "message": "Uploaded image exceeds the 8 MB size limit."
    }), 413


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/containers", methods=["GET"])
def containers():
    try:
        spreadsheet = get_spreadsheet()
        worksheets = spreadsheet.worksheets()

        ai_tabs = [ws.title for ws in worksheets if ws.title.endswith("_AI")]
        names = ai_tabs if ai_tabs else [
            ws.title for ws in worksheets if ws.title != METADATA_SHEET_NAME
        ]

        return jsonify({
            "status": "success",
            "containers": names
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@app.route("/create_container
