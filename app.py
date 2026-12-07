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
    STRAIN_PRESETS,
    get_strain_defaults,
    run_universal_ai_pipeline,
    classify_culture_health
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

SPREADSHEET_NAME = "Algae_Data_Master"
METADATA_SHEET_NAME = "Container_Metadata"
METADATA_HEADERS = [
    "Container",
    "CultureStartDate",
    "Strain",
    "OptimalPH_Min",
    "OptimalPH_Max"
]
VALID_CONTAINER_RE = re.compile(r"^[A-Za-z0-9_-]{1,50}$")

# Backward-compatible 50-column schema:
# Columns 0-45 preserve exact positions of earlier Algae_Data_Master sheets
# (PineappleDose -> SupplementDose, Pineapple_Advice -> Supplement_Advice).
# Columns 46-49 append universal multi-strain & modular supplement metadata.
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
    "SupplementDose",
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
    "Supplement_Advice",
    "CO2_Advice",
    "CultureHealth",
    "Biomass_g",
    "Harvested",
    "Notes",
    "Strain",
    "OptimalPH_Min",
    "OptimalPH_Max",
    "SupplementType"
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
        worksheet.resize(rows=1000, cols=len(STANDARD_HEADERS))
        worksheet.append_row(STANDARD_HEADERS)
        return [STANDARD_HEADERS]

    if values[0] != STANDARD_HEADERS:
        worksheet.resize(rows=max(len(values), 1000), cols=len(STANDARD_HEADERS))
        worksheet.update("A1", [STANDARD_HEADERS])
        values[0] = STANDARD_HEADERS

    normalized = [STANDARD_HEADERS]
    for row in values[1:]:
        padded = list(row) + [""] * max(0, len(STANDARD_HEADERS) - len(row))
        normalized.append(padded[:len(STANDARD_HEADERS)])
    return normalized


def optional_float(form_value):
    if form_value is None or str(form_value).strip() == "":
        return ""
    return float(form_value)


def safe_parse_float(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def resolve_strain_and_ph(strain_raw, custom_strain_raw, ph_min_raw, ph_max_raw):
    strain = (strain_raw or "Desmodesmus maximus").strip()
    if strain == "Custom Strain":
        custom_name = (custom_strain_raw or "").strip()
        strain = custom_name if custom_name else "Custom Strain"

    defaults = get_strain_defaults(strain)
    ph_min = safe_parse_float(ph_min_raw, defaults["ph_min"])
    ph_max = safe_parse_float(ph_max_raw, defaults["ph_max"])

    if ph_min is None:
        ph_min = defaults["ph_min"]
    if ph_max is None:
        ph_max = defaults["ph_max"]
    if ph_max <= ph_min:
        raise ValueError("Optimal pH Max must be greater than Optimal pH Min.")

    return strain, round(ph_min, 2), round(ph_max, 2)


def get_previous_od_and_elapsed_days(historical_data, current_avg_od, current_day):
    if not historical_data or len(historical_data) <= 1:
        return current_avg_od, 1.0

    headers = historical_data[0]
    avg_od_idx = headers.index("AvgOD") if "AvgOD" in headers else 13
    day_idx = headers.index("Day") if "Day" in headers else 3

    for row in reversed(historical_data[1:]):
        if len(row) > avg_od_idx:
            last_avg_od = safe_parse_float(row[avg_od_idx])
            if last_avg_od is not None:
                last_day = safe_parse_float(row[day_idx]) if len(row) > day_idx else None
                elapsed = max(current_day - last_day, 1.0) if last_day is not None else 1.0
                return round(last_avg_od, 4), elapsed

    return current_avg_od, 1.0


def normalize_sheet_row_to_standard(headers, row, fallback_container):
    """
    Map either legacy 46-column rows (PineappleDose/Pineapple_Advice) or new
    50-column rows into STANDARD_HEADERS so cross-container pooling works seamlessly.
    """
    row_map = {}
    for idx, col_name in enumerate(headers):
        val = row[idx] if idx < len(row) else ""
        if col_name == "PineappleDose":
            row_map["SupplementDose"] = val
        elif col_name == "Pineapple_Advice":
            row_map["Supplement_Advice"] = val
        else:
            row_map[col_name] = val

    if not row_map.get("Container"):
        row_map["Container"] = fallback_container

    if not row_map.get("Strain"):
        row_map["Strain"] = "Desmodesmus maximus"

    if not row_map.get("SupplementType"):
        dose_val = safe_parse_float(row_map.get("SupplementDose"), 0.0) or 0.0
        row_map["SupplementType"] = "Pineapple Waste" if dose_val > 0 else "None"

    return [row_map.get(col, "") for col in STANDARD_HEADERS]


def get_pooled_historical_data(spreadsheet, active_container, active_history):
    """
    Pool historical records across all *_AI worksheets so any reactor or strain
    immediately benefits from cross-container ML training.
    """
    pooled = [STANDARD_HEADERS]

    if active_history and len(active_history) > 1:
        active_headers = active_history[0]
        for row in active_history[1:]:
            pooled.append(normalize_sheet_row_to_standard(active_headers, row, active_container))

    try:
        for ws in spreadsheet.worksheets():
            if ws.title == active_container or not ws.title.endswith("_AI"):
                continue
            vals = ws.get_all_values()
            if len(vals) <= 1:
                continue
            ws_headers = vals[0]
            if "AvgOD" not in ws_headers or "Day" not in ws_headers:
                continue
            for row in vals[1:]:
                pooled.append(normalize_sheet_row_to_standard(ws_headers, row, ws.title))
    except Exception:
        pass

    return pooled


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
        metadata_ws.resize(rows=1000, cols=len(METADATA_HEADERS))
        metadata_ws.append_row(METADATA_HEADERS)
        values = [METADATA_HEADERS]
    elif values[0] != METADATA_HEADERS:
        metadata_ws.resize(rows=max(len(values), 1000), cols=len(METADATA_HEADERS))
        metadata_ws.update("A1", [METADATA_HEADERS])
        values[0] = METADATA_HEADERS

    return metadata_ws, values


def get_container_metadata(spreadsheet, container):
    _, values = get_or_create_metadata_worksheet(spreadsheet)
    for row in values[1:]:
        if len(row) >= 1 and row[0] == container:
            start_date = row[1] if len(row) >= 2 else ""
            strain = row[2] if len(row) >= 3 and row[2] else "Desmodesmus maximus"
            defaults = get_strain_defaults(strain)
            ph_min = safe_parse_float(row[3], defaults["ph_min"]) if len(row) >= 4 else defaults["ph_min"]
            ph_max = safe_parse_float(row[4], defaults["ph_max"]) if len(row) >= 5 else defaults["ph_max"]
            return {
                "culture_start_date": start_date,
                "strain": strain,
                "optimal_ph_min": ph_min,
                "optimal_ph_max": ph_max
            }
    return {
        "culture_start_date": "",
        "strain": "Desmodesmus maximus",
        "optimal_ph_min": 8.2,
        "optimal_ph_max": 9.8
    }


def save_container_metadata(spreadsheet, container, culture_start_date, strain, ph_min, ph_max):
    metadata_ws, values = get_or_create_metadata_worksheet(spreadsheet)
    row_payload = [container, culture_start_date, strain, ph_min, ph_max]
    for idx, row in enumerate(values[1:], start=2):
        if len(row) >= 1 and row[0] == container:
            metadata_ws.update(f"A{idx}:E{idx}", [row_payload])
            return
    metadata_ws.append_row(row_payload)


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


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "platform": "Smart Culture AI"})


@app.route("/strains", methods=["GET"])
def strains():
    return jsonify({"status": "success", "presets": STRAIN_PRESETS})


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


@app.route("/create_container", methods=["POST"])
def create_container():
    try:
        container_name = request.form.get("container_name", "").strip()
        culture_start_date = request.form.get("culture_start_date", "").strip()

        validate_container_name(container_name)

        if not culture_start_date:
            raise ValueError("Culture start date / Day 1 date is required when creating a new container.")

        datetime.strptime(culture_start_date, "%Y-%m-%d")

        strain, ph_min, ph_max = resolve_strain_and_ph(
            request.form.get("strain"),
            request.form.get("custom_strain"),
            request.form.get("optimal_ph_min"),
            request.form.get("optimal_ph_max")
        )

        if not container_name.endswith("_AI"):
            container_name = container_name + "_AI"

        spreadsheet = get_spreadsheet()

        try:
            spreadsheet.worksheet(container_name)
        except gspread.exceptions.WorksheetNotFound:
            worksheet = spreadsheet.add_worksheet(
                title=container_name,
                rows=1000,
                cols=len(STANDARD_HEADERS)
            )
            worksheet.append_row(STANDARD_HEADERS)

        save_container_metadata(spreadsheet, container_name, culture_start_date, strain, ph_min, ph_max)

        return jsonify({
            "status": "success",
            "message": f"{container_name} ({strain}, pH {ph_min}-{ph_max}) is ready. Day 1 saved as {culture_start_date}.",
            "container": container_name,
            "culture_start_date": culture_start_date,
            "strain": strain,
            "optimal_ph_min": ph_min,
            "optimal_ph_max": ph_max
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


@app.route("/container_meta/<container>", methods=["GET"])
def container_meta(container):
    try:
        validate_container_name(container)
        spreadsheet = get_spreadsheet()
        meta = get_container_metadata(spreadsheet, container)

        return jsonify({
            "status": "success",
            "container": container,
            "culture_start_date": meta["culture_start_date"],
            "has_culture_start_date": bool(meta["culture_start_date"]),
            "strain": meta["strain"],
            "optimal_ph_min": meta["optimal_ph_min"],
            "optimal_ph_max": meta["optimal_ph_max"]
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


@app.route("/history/<container>", methods=["GET"])
def history(container):
    try:
        validate_container_name(container)
        spreadsheet = get_spreadsheet()
        worksheet = spreadsheet.worksheet(container)

        raw_values = worksheet.get_all_values()
        rows = ensure_header_from_values(worksheet, raw_values)

        return jsonify({
            "status": "success",
            "history": rows
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


@app.route("/process", methods=["POST"])
def process():
    try:
        container = request.form.get("container", "").strip()
        validate_container_name(container)

        data_collection_date = request.form.get("data_collection_date", "").strip()
        culture_start_date_input = request.form.get("culture_start_date_existing", "").strip()

        if not data_collection_date:
            raise ValueError("Please enter the data collection date.")

        datetime.strptime(data_collection_date, "%Y-%m-%d")

        strain, ph_min, ph_max = resolve_strain_and_ph(
            request.form.get("strain"),
            request.form.get("custom_strain"),
            request.form.get("optimal_ph_min"),
            request.form.get("optimal_ph_max")
        )

        system_type = request.form.get("system_type", "").strip()
        container_type = request.form.get("container_type", "").strip()

        if container_type == "Other":
            other_liter = request.form.get("other_container_liter", "").strip()
            other_kind = request.form.get("other_container_kind", "").strip()
            other_kind_text = request.form.get("other_container_kind_text", "").strip()

            if not other_liter:
                raise ValueError("Please enter the custom container liter/capacity.")
            if not other_kind:
                raise ValueError("Please choose the custom container type.")
            if other_kind == "Other":
                if not other_kind_text:
                    raise ValueError("Please enter the custom container type name.")
                other_kind = other_kind_text

            container_type = f"{other_liter}L {other_kind}"

        culture_condition = request.form.get("culture_condition", "Autotrophic Standard").strip()
        volume_l = float(request.form.get("volume_l"))
        sampling_volume_l = float(request.form.get("sampling_volume_l", 0))

        nitrate_raw = request.form.get("nitrate", "").strip()
        if nitrate_raw == "":
            nitrate = ""
            nitrate_status = "Not Measured"
            nitrate_for_ai = 80.0
        else:
            nitrate = float(nitrate_raw)
            nitrate_for_ai = nitrate
            nitrate_status = "Measured"

        # Modular Organic / Fruit Supplement (defaults to Autotrophic "None")
        supplement_type = request.form.get("supplement_type", "None").strip()
        if supplement_type == "Other":
            custom_supp = request.form.get("custom_supplement_type", "").strip()
            supplement_type = custom_supp if custom_supp else "Custom Fruit/Organic"

        if supplement_type.lower() == "none" or supplement_type == "":
            supplement_type = "None"
            supplement_dose = 0.0
        else:
            supplement_dose = safe_parse_float(request.form.get("supplement_dose", 0), 0.0) or 0.0

        kno3_dose = safe_parse_float(request.form.get("kno3_dose", 0), 0.0) or 0.0

        air_flow_rate = optional_float(request.form.get("air_flow_rate"))
        co2_status = request.form.get("co2_status", "Not Recorded")
        co2_flow_rate = optional_float(request.form.get("co2_flow_rate"))
        co2_duration_min = optional_float(request.form.get("co2_duration_min"))

        harvest_target_od = float(request.form.get("harvest_target_od", 1.0))

        biomass_raw = request.form.get("biomass_g", "").strip()
        biomass_g = float(biomass_raw) if biomass_raw else ""

        harvested = request.form.get("harvested", "No")
        notes = request.form.get("notes", "").strip()

        ph_vals = []
        od_vals = []

        for i in range(1, 4):
            ph_value = request.form.get(f"ph{i}")
            od_value = request.form.get(f"od{i}")

            if ph_value is None or ph_value == "":
                raise ValueError(f"pH reading {i} is missing.")
            if od_value is None or od_value == "":
                raise ValueError(f"OD680 reading {i} is missing.")

            ph_vals.append(float(ph_value))
            od_vals.append(float(od_value))

        avg_ph = round(sum(ph_vals) / 3.0, 2)
        avg_od = round(sum(od_vals) / 3.0, 4)

        image_file = request.files.get("culture_image")
        image_features = extract_image_features(image_file)

        spreadsheet = get_spreadsheet()
        worksheet = spreadsheet.worksheet(container)

        meta = get_container_metadata(spreadsheet, container)
        stored_culture_start_date = meta["culture_start_date"]

        if not stored_culture_start_date:
            if not culture_start_date_input:
                raise ValueError(
                    "This container does not have a saved culture start date yet. "
                    "Please enter the Day 1 / culture start date once."
                )
            datetime.strptime(culture_start_date_input, "%Y-%m-%d")
            stored_culture_start_date = culture_start_date_input

        # Keep container metadata synced with active strain & pH window
        save_container_metadata(spreadsheet, container, stored_culture_start_date, strain, ph_min, ph_max)

        day = calculate_culture_day(stored_culture_start_date, data_collection_date)

        raw_values = worksheet.get_all_values()
        historical_data = ensure_header_from_values(worksheet, raw_values)

        previous_od, elapsed_days = get_previous_od_and_elapsed_days(
            historical_data, avg_od, day
        )

        pooled_data = get_pooled_historical_data(spreadsheet, container, historical_data)

        ai_result = run_universal_ai_pipeline(
            pooled_data=pooled_data,
            container=container,
            strain=strain,
            optimal_ph_min=ph_min,
            optimal_ph_max=ph_max,
            day=day,
            system_type=system_type,
            container_type=container_type,
            culture_condition=culture_condition,
            volume_l=volume_l,
            sampling_volume_l=sampling_volume_l,
            previous_od=previous_od,
            avg_od=avg_od,
            avg_ph=avg_ph,
            nitrate=nitrate_for_ai,
            nitrate_status=nitrate_status,
            supplement_type=supplement_type,
            supplement_dose=supplement_dose,
            kno3_dose=kno3_dose,
            harvest_target_od=harvest_target_od,
            days_since_last_sample=elapsed_days,
            air_flow_rate=air_flow_rate,
            co2_status=co2_status,
            co2_flow_rate=co2_flow_rate,
            co2_duration_min=co2_duration_min,
            image_mean_r=image_features["ImageMeanR"],
            image_mean_g=image_features["ImageMeanG"],
            image_mean_b=image_features["ImageMeanB"],
            image_brightness=image_features["ImageBrightness"],
            image_green_index=image_features["ImageGreenIndex"],
            image_excess_green=image_features["ImageExcessGreen"],
            image_brown_index=image_features["ImageBrownIndex"]
        )

        next_od_predicted = ai_result["next_od_predicted"]
        harvest_info = ai_result["harvest_info"]
        kno3_advice = ai_result["kno3_advice"]
        supplement_advice = ai_result["supplement_advice"]
        co2_advice = ai_result["co2_advice"]

        culture_health = classify_culture_health(
            avg_ph=avg_ph,
            ph_min=ph_min,
            ph_max=ph_max,
            nitrate=nitrate_for_ai,
            avg_od=avg_od,
            predicted_next_od=next_od_predicted
        )

        if nitrate_status == "Not Measured":
            culture_health = culture_health + " | Nitrate not measured"

        malaysia_time = datetime.now(ZoneInfo("Asia/Kuala_Lumpur"))
        date_str = data_collection_date
        time_str = malaysia_time.strftime("%H:%M:%S")

        new_row = [
            container,
            date_str,
            time_str,
            day,
            system_type,
            container_type,
            culture_condition,
            volume_l,
            sampling_volume_l,
            previous_od,
            od_vals[0],
            od_vals[1],
            od_vals[2],
            avg_od,
            ph_vals[0],
            ph_vals[1],
            ph_vals[2],
            avg_ph,
            nitrate,
            nitrate_status,
            supplement_dose,
            kno3_dose,
            air_flow_rate,
            co2_status,
            co2_flow_rate,
            co2_duration_min,
            image_features["ImageUploaded"],
            image_features["ImageMeanR"],
            image_features["ImageMeanG"],
            image_features["ImageMeanB"],
            image_features["ImageBrightness"],
            image_features["ImageGreenIndex"],
            image_features["ImageExcessGreen"],
            image_features["ImageBrownIndex"],
            next_od_predicted,
            harvest_target_od,
            harvest_info["days_to_harvest"],
            harvest_info["harvest_status"],
            harvest_info["readiness_percent"],
            kno3_advice,
            supplement_advice,
            co2_advice,
            culture_health,
            biomass_g,
            harvested,
            notes,
            strain,
            ph_min,
            ph_max,
            supplement_type
        ]

        worksheet.append_row(new_row)

        updated_history = historical_data + [[str(v) if v != "" else "" for v in new_row]]

        return jsonify({
            "status": "success",
            "container": container,
            "strain": strain,
            "optimal_ph_min": ph_min,
            "optimal_ph_max": ph_max,
            "supplement_type": supplement_type,
            "culture_start_date": stored_culture_start_date,
            "data_collection_date": data_collection_date,
            "auto_day": day,
            "avg_ph": avg_ph,
            "avg_od": avg_od,
            "previous_od": previous_od,
            "nitrate_status": nitrate_status,
            "next_od_predicted": next_od_predicted,
            "kno3_advice": kno3_advice,
            "supplement_advice": supplement_advice,
            "co2_advice": co2_advice,
            "optimal_summary": ai_result["optimal_summary"],
            "culture_health": culture_health,
            "harvest_status": harvest_info["harvest_status"],
            "days_to_harvest": harvest_info["days_to_harvest"],
            "readiness_percent": harvest_info["readiness_percent"],
            "winning_model": ai_result["winning_model"],
            "model_rmse": ai_result["model_rmse"],
            "model_r2": ai_result["model_r2"],
            "leaderboard": ai_result["leaderboard"],
            "dcw_g_l": ai_result["dcw_g_l"],
            "next_dcw_g_l": ai_result["next_dcw_g_l"],
            "total_biomass_g": ai_result["total_biomass_g"],
            "dcw_source": ai_result["dcw_source"],
            "specific_growth_rate": ai_result["specific_growth_rate"],
            "trajectory": ai_result["trajectory"],
            "drivers": ai_result["drivers"],
            "image_uploaded": image_features["ImageUploaded"],
            "image_green_index": image_features["ImageGreenIndex"],
            "image_brightness": image_features["ImageBrightness"],
            "history": updated_history
        })

    except gspread.exceptions.WorksheetNotFound:
        return jsonify({
            "status": "error",
            "message": "Worksheet not found. Please create the container first."
        }), 404

    except gspread.exceptions.SpreadsheetNotFound:
        return jsonify({
            "status": "error",
            "message": "Google Sheet not found. Make sure the sheet name is Algae_Data_Master and shared with your service account."
        }), 404

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
