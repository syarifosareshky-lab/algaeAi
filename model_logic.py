import math
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

STRAIN_PRESETS = {
    "Desmodesmus maximus": {"ph_min": 8.2, "ph_max": 9.8, "dcw_factor": 0.42},
    "Chlorella vulgaris": {"ph_min": 6.5, "ph_max": 7.8, "dcw_factor": 0.40},
    "Spirulina platensis": {"ph_min": 9.2, "ph_max": 10.8, "dcw_factor": 0.48},
    "Nannochloropsis oculata": {"ph_min": 7.5, "ph_max": 8.5, "dcw_factor": 0.38},
    "Haematococcus pluvialis": {"ph_min": 7.0, "ph_max": 8.0, "dcw_factor": 0.45},
    "Dunaliella salina": {"ph_min": 7.5, "ph_max": 8.8, "dcw_factor": 0.41},
    "Scenedesmus obliquus": {"ph_min": 7.0, "ph_max": 8.5, "dcw_factor": 0.42},
    "Custom Strain": {"ph_min": 7.0, "ph_max": 8.5, "dcw_factor": 0.42}
}


def safe_float(value, default=0.0):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def get_strain_defaults(strain_name):
    return STRAIN_PRESETS.get(
        strain_name,
        {"ph_min": 7.0, "ph_max": 8.5, "dcw_factor": 0.42}
    )


def compute_specific_growth_rate(current_od, previous_od, days_elapsed=1.0):
    """Compute specific growth rate mu = ln(OD2 / OD1) / dt (day^-1)."""
    current_od = safe_float(current_od, 0.0)
    previous_od = safe_float(previous_od, 0.0)
    days_elapsed = safe_float(days_elapsed, 1.0)

    if current_od <= 0 or previous_od <= 0 or days_elapsed <= 0:
        return 0.0

    mu = math.log(current_od / previous_od) / days_elapsed
    return round(mu, 4)


def calibrate_dcw_model(pooled_data, strain_name, od_value, volume_l):
    """
    Convert OD680 to Dry Cell Weight (g/L) and total reactor dry biomass (g).
    Fits a strain-specific linear calibration curve when >=3 harvested rows
    exist for that strain; otherwise uses global harvested rows or the strain preset.
    """
    od_value = max(safe_float(od_value, 0.0), 0.0)
    volume_l = max(safe_float(volume_l, 10.0), 0.0)
    defaults = get_strain_defaults(strain_name)
    default_factor = defaults["dcw_factor"]

    dcw_g_l = od_value * default_factor
    calibration_source = f"{strain_name} preset ({default_factor})"

    try:
        if pooled_data and len(pooled_data) > 3:
            df = pd.DataFrame(pooled_data[1:], columns=pooled_data[0])
            if {"AvgOD", "Biomass_g", "Volume(L)"}.issubset(df.columns):
                if "Strain" not in df.columns:
                    df["Strain"] = "Desmodesmus maximus"
                df["Strain"] = df["Strain"].replace("", "Desmodesmus maximus").fillna("Desmodesmus maximus")

                for col in ["AvgOD", "Biomass_g", "Volume(L)"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

                valid_df = df.dropna(subset=["AvgOD", "Biomass_g", "Volume(L)"])
                valid_df = valid_df[
                    (valid_df["AvgOD"] > 0)
                    & (valid_df["Biomass_g"] > 0)
                    & (valid_df["Volume(L)"] > 0)
                ]

                strain_df = valid_df[valid_df["Strain"] == strain_name]
                use_df = strain_df if len(strain_df) >= 3 else valid_df

                if len(use_df) >= 3:
                    X_cal = use_df[["AvgOD"]].values
                    y_cal = (use_df["Biomass_g"] / use_df["Volume(L)"]).values

                    reg = LinearRegression()
                    reg.fit(X_cal, y_cal)

                    if float(reg.coef_[0]) > 0:
                        pred_dcw = float(reg.predict([[od_value]])[0])
                        dcw_g_l = max(pred_dcw, 0.0)
                        scope = strain_name if len(strain_df) >= 3 else "Multi-strain"
                        calibration_source = f"{scope} calibrated (N={len(use_df)})"
    except Exception:
        pass

    dcw_g_l = round(dcw_g_l, 4)
    total_biomass_g = round(dcw_g_l * volume_l, 2)

    return {
        "dcw_g_l": dcw_g_l,
        "total_biomass_g": total_biomass_g,
        "calibration_source": calibration_source
    }


def run_universal_ai_pipeline(
    pooled_data,
    container,
    strain,
    optimal_ph_min,
    optimal_ph_max,
    day,
    system_type,
    container_type,
    culture_condition,
    volume_l,
    sampling_volume_l,
    previous_od,
    avg_od,
    avg_ph,
    nitrate,
    nitrate_status,
    supplement_type="None",
    supplement_dose=0.0,
    kno3_dose=0.0,
    harvest_target_od=1.0,
    days_since_last_sample=1.0,
    air_flow_rate=None,
    co2_status="Not Recorded",
    co2_flow_rate=None,
    co2_duration_min=None,
    image_mean_r=None,
    image_mean_g=None,
    image_mean_b=None,
    image_brightness=None,
    image_green_index=None,
    image_excess_green=None,
    image_brown_index=None
):
    """
    Universal Smart Culture AI Pipeline:
    1. Multi-strain cross-container pooled training with 4-model K-Fold tournament.
    2. Model-agnostic permutation importance for driver attribution.
    3. Dynamic species-aware pH guardrails (autotrophic or mixotrophic).
    4. 14-day autoregressive growth trajectory rollout.
    5. In-silico prescriptive dose optimization (KNO3 + optional Fruit/Organic Carbon).
    6. Strain-aware OD680 -> DCW (g/L) calibration and specific growth rate (mu).
    """
    defaults = get_strain_defaults(strain)
    ph_min = safe_float(optimal_ph_min, defaults["ph_min"])
    ph_max = safe_float(optimal_ph_max, defaults["ph_max"])
    if ph_max <= ph_min:
        ph_max = ph_min + 1.0

    supplement_type = (supplement_type or "None").strip()
    if supplement_type == "":
        supplement_type = "None"

    trained_pipeline = None
    winning_model = "Biological Guardrail Fallback"
    model_rmse = None
    model_r2 = None
    leaderboard = []
    top_drivers = []

    try:
        if pooled_data and len(pooled_data) >= 12:
            df = pd.DataFrame(pooled_data[1:], columns=pooled_data[0])

            # Backward-compatibility normalization for older sheets
            if "Strain" not in df.columns:
                df["Strain"] = "Desmodesmus maximus"
            df["Strain"] = df["Strain"].replace("", "Desmodesmus maximus").fillna("Desmodesmus maximus")

            if "SupplementDose" not in df.columns and "PineappleDose" in df.columns:
                df["SupplementDose"] = df["PineappleDose"]
            elif "SupplementDose" not in df.columns:
                df["SupplementDose"] = 0.0

            if "SupplementType" not in df.columns:
                df["SupplementType"] = np.where(
                    pd.to_numeric(df["SupplementDose"], errors="coerce").fillna(0.0) > 0,
                    "Pineapple Waste",
                    "None"
                )
            df["SupplementType"] = df["SupplementType"].replace("", "None").fillna("None")

            required_cols = [
                "Container", "Strain", "Day", "SystemType", "ContainerType",
                "CultureCondition", "Volume(L)", "SamplingVolume(L)",
                "PreviousOD", "AvgOD", "AvgPH", "Nitrate",
                "SupplementType", "SupplementDose", "KNO3Dose"
            ]

            if all(col in df.columns for col in required_cols):
                optional_numeric_cols = [
                    "AirFlowRate_L_min", "CO2FlowRate_L_min", "CO2Duration_min",
                    "ImageMeanR", "ImageMeanG", "ImageMeanB", "ImageBrightness",
                    "ImageGreenIndex", "ImageExcessGreen", "ImageBrownIndex"
                ]

                numeric_cols = [
                    "Day", "Volume(L)", "SamplingVolume(L)", "PreviousOD",
                    "AvgOD", "AvgPH", "Nitrate", "SupplementDose", "KNO3Dose"
                ]

                for col in numeric_cols:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

                for col in optional_numeric_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                    else:
                        df[col] = 0.0

                if "CO2Status" not in df.columns:
                    df["CO2Status"] = "Not Recorded"
                df["CO2Status"] = df["CO2Status"].replace("", "Not Recorded").fillna("Not Recorded")

                if "Harvested" not in df.columns:
                    df["Harvested"] = "No"
                df["Harvested"] = df["Harvested"].replace("", "No").fillna("No")

                for col in ["Container", "Strain", "SystemType", "ContainerType", "CultureCondition", "SupplementType"]:
                    df[col] = df[col].replace("", "Unknown").fillna("Unknown")

                df = df.dropna(subset=numeric_cols)

                # Group by Container so Day shifts never cross between separate reactors
                df = df.sort_values(by=["Container", "Day"]).reset_index(drop=True)
                df["DaysElapsed"] = df.groupby("Container")["Day"].shift(-1) - df["Day"]
                df["NextRecordedOD"] = df.groupby("Container")["AvgOD"].shift(-1)

                train_df = df.dropna(subset=["DaysElapsed", "NextRecordedOD"]).copy()
                # Exclude harvest-reset rows so dilution drops do not skew daily growth rate
                train_df = train_df[
                    (train_df["DaysElapsed"] > 0)
                    & (train_df["Harvested"].str.upper() != "YES")
                ]

                if len(train_df) >= 10:
                    training_samples = len(train_df)
                    train_df["DailyODDelta"] = (
                        (train_df["NextRecordedOD"] - train_df["AvgOD"]) / train_df["DaysElapsed"]
                    )

                    categorical_cols = [
                        "Strain", "SystemType", "ContainerType",
                        "CultureCondition", "SupplementType", "CO2Status"
                    ]

                    feature_cols = [
                        "Day", "Strain", "SystemType", "ContainerType",
                        "CultureCondition", "Volume(L)", "SamplingVolume(L)",
                        "PreviousOD", "AvgOD", "AvgPH", "Nitrate",
                        "SupplementType", "SupplementDose", "KNO3Dose",
                        "AirFlowRate_L_min", "CO2Status", "CO2FlowRate_L_min",
                        "CO2Duration_min", "ImageMeanR", "ImageMeanG", "ImageMeanB",
                        "ImageBrightness", "ImageGreenIndex", "ImageExcessGreen",
                        "ImageBrownIndex"
                    ]

                    X = train_df[feature_cols]
                    y = train_df["DailyODDelta"].values

                    def make_preprocessor():
                        return ColumnTransformer(
                            transformers=[
                                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
                                ("num", StandardScaler(), [c for c in feature_cols if c not in categorical_cols])
                            ]
                        )

                    candidates = {
                        "Random Forest": RandomForestRegressor(
                            n_estimators=200, max_depth=7, min_samples_leaf=2, random_state=42
                        ),
                        "Gradient Boosting": GradientBoostingRegressor(
                            n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42
                        ),
                        "SVR (RBF)": SVR(kernel="rbf", C=1.0, epsilon=0.01),
                        "ANN (MLP)": MLPRegressor(
                            hidden_layer_sizes=(32, 16), max_iter=600, random_state=42
                        )
                    }

                    n_splits = min(5, len(train_df))
                    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

                    best_rmse = float("inf")
                    best_name = None
                    best_estimator = None

                    for name, reg in candidates.items():
                        oof_preds = np.zeros(len(train_df))
                        for train_idx, val_idx in kf.split(X):
                            pipe = Pipeline([
                                ("prep", make_preprocessor()),
                                ("model", clone(reg))
                            ])
                            pipe.fit(X.iloc[train_idx], y[train_idx])
                            oof_preds[val_idx] = pipe.predict(X.iloc[val_idx])

                        rmse = float(root_mean_squared_error(y, oof_preds))
                        r2 = float(r2_score(y, oof_preds)) if len(y) >= 4 else 0.0
                        leaderboard.append({
                            "model": name,
                            "rmse": round(rmse, 4),
                            "r2": round(r2, 3)
                        })

                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_name = name
                            best_estimator = reg

                    leaderboard.sort(key=lambda item: item["rmse"])

                    trained_pipeline = Pipeline([
                        ("prep", make_preprocessor()),
                        ("model", clone(best_estimator))
                    ])
                    trained_pipeline.fit(X, y)

                    winning_model = f"{best_name} (N={training_samples})"
                    model_rmse = round(best_rmse, 4)
                    model_r2 = leaderboard[0]["r2"]

                    # Model-agnostic permutation importance (works for SVR, ANN, RF, and GB)
                    perm = permutation_importance(
                        trained_pipeline,
                        X,
                        y,
                        n_repeats=8,
                        random_state=42,
                        scoring="neg_root_mean_squared_error"
                    )
                    pairs = sorted(zip(feature_cols, perm.importances_mean), key=lambda x: x[1], reverse=True)
                    positive_pairs = [(f, imp) for f, imp in pairs if imp > 0][:3]
                    total_imp = sum(imp for _, imp in positive_pairs) or 1.0
                    for fname, imp in positive_pairs:
                        pct = round((imp / total_imp) * 100, 1)
                        top_drivers.append(f"{fname} ({pct}%)")
    except Exception:
        trained_pipeline = None

    def predict_single_step(step_day, step_prev_od, step_curr_od, step_supplement_dose, step_kno3):
        fb = fallback_next_od_prediction(
            current_od=step_curr_od,
            previous_od=step_prev_od,
            avg_ph=avg_ph,
            ph_min=ph_min,
            ph_max=ph_max,
            nitrate=nitrate,
            supplement_type=supplement_type,
            supplement_dose=step_supplement_dose,
            kno3_dose=step_kno3,
            air_flow_rate=air_flow_rate,
            co2_status=co2_status,
            co2_flow_rate=co2_flow_rate
        )
        if trained_pipeline is None:
            return fb

        try:
            row_df = pd.DataFrame([{
                "Day": step_day,
                "Strain": strain,
                "SystemType": system_type,
                "ContainerType": container_type,
                "CultureCondition": culture_condition,
                "Volume(L)": volume_l,
                "SamplingVolume(L)": sampling_volume_l,
                "PreviousOD": step_prev_od,
                "AvgOD": step_curr_od,
                "AvgPH": avg_ph,
                "Nitrate": nitrate,
                "SupplementType": supplement_type,
                "SupplementDose": step_supplement_dose,
                "KNO3Dose": step_kno3,
                "AirFlowRate_L_min": safe_float(air_flow_rate, 0.0),
                "CO2Status": co2_status or "Not Recorded",
                "CO2FlowRate_L_min": safe_float(co2_flow_rate, 0.0),
                "CO2Duration_min": safe_float(co2_duration_min, 0.0),
                "ImageMeanR": safe_float(image_mean_r, 0.0),
                "ImageMeanG": safe_float(image_mean_g, 0.0),
                "ImageMeanB": safe_float(image_mean_b, 0.0),
                "ImageBrightness": safe_float(image_brightness, 0.0),
                "ImageGreenIndex": safe_float(image_green_index, 0.0),
                "ImageExcessGreen": safe_float(image_excess_green, 0.0),
                "ImageBrownIndex": safe_float(image_brown_index, 0.0)
            }])
            delta = float(trained_pipeline.predict(row_df)[0])
            ml_pred = max(step_curr_od + delta, 0.0)
            blended = guardrail_ml_prediction(
                ml_prediction=ml_pred,
                fallback_prediction=fb,
                current_od=step_curr_od,
                avg_ph=avg_ph,
                ph_min=ph_min,
                nitrate=nitrate,
                co2_status=co2_status
            )
            return round(blended, 4)
        except Exception:
            return fb

    # 1. Next-Day (24h) OD680 Prediction
    next_od_predicted = predict_single_step(day, previous_od, avg_od, supplement_dose, kno3_dose)

    # 2. 14-Day Autoregressive Growth Trajectory Rollout
    trajectory = []
    roll_prev = previous_od
    roll_curr = avg_od
    rollout_harvest_day = None
    is_mixotrophic = supplement_type.lower() != "none"

    for offset in range(1, 15):
        future_day = day + offset
        if offset == 1:
            sim_supp = supplement_dose
        else:
            sim_supp = (volume_l * 1.0 if (is_mixotrophic and avg_ph >= ph_min) else 0.0)
        sim_kno3 = kno3_dose if offset == 1 else 0.0
        pred_od = predict_single_step(future_day, roll_prev, roll_curr, sim_supp, sim_kno3)
        trajectory.append({"day": future_day, "predicted_od": pred_od})
        if rollout_harvest_day is None and pred_od >= harvest_target_od:
            rollout_harvest_day = offset
        roll_prev = roll_curr
        roll_curr = pred_od

    # 3. Harvest Time Estimation
    harvest_info = estimate_harvest_time(
        current_od=avg_od,
        predicted_next_od=next_od_predicted,
        target_od=harvest_target_od,
        rollout_days=rollout_harvest_day
    )

    # 4. Prescriptive In-Silico Dose Optimization
    optimal_dosing = optimize_dosing_in_silico(
        predict_fn=lambda s_dose, k_dose: predict_single_step(day, previous_od, avg_od, s_dose, k_dose),
        avg_od=avg_od,
        avg_ph=avg_ph,
        ph_min=ph_min,
        ph_max=ph_max,
        nitrate=nitrate,
        nitrate_status=nitrate_status,
        volume_l=volume_l,
        supplement_type=supplement_type,
        current_supplement_dose=supplement_dose,
        current_kno3_dose=kno3_dose,
        harvest_status=harvest_info["harvest_status"]
    )

    # 5. Strain-Aware DCW (g/L) Calibration & Specific Growth Rate (mu)
    dcw_info = calibrate_dcw_model(pooled_data, strain, avg_od, volume_l)
    next_dcw_info = calibrate_dcw_model(pooled_data, strain, next_od_predicted, volume_l)
    specific_growth_rate = compute_specific_growth_rate(avg_od, previous_od, days_since_last_sample)

    # 6. Domain Driver Attribution
    domain_drivers = build_domain_drivers(
        strain=strain,
        avg_ph=avg_ph,
        ph_min=ph_min,
        ph_max=ph_max,
        nitrate=nitrate,
        nitrate_status=nitrate_status,
        supplement_type=supplement_type,
        mu=specific_growth_rate,
        top_ml_features=top_drivers
    )

    return {
        "next_od_predicted": next_od_predicted,
        "harvest_info": harvest_info,
        "kno3_advice": optimal_dosing["kno3_advice"],
        "supplement_advice": optimal_dosing["supplement_advice"],
        "co2_advice": recommend_co2(avg_ph, ph_min, ph_max, co2_status),
        "optimal_summary": optimal_dosing["summary"],
        "winning_model": winning_model,
        "model_rmse": model_rmse,
        "model_r2": model_r2,
        "leaderboard": leaderboard,
        "dcw_g_l": dcw_info["dcw_g_l"],
        "next_dcw_g_l": next_dcw_info["dcw_g_l"],
        "total_biomass_g": dcw_info["total_biomass_g"],
        "dcw_source": dcw_info["calibration_source"],
        "specific_growth_rate": specific_growth_rate,
        "trajectory": trajectory,
        "drivers": domain_drivers
    }


def optimize_dosing_in_silico(
    predict_fn,
    avg_od,
    avg_ph,
    ph_min,
    ph_max,
    nitrate,
    nitrate_status,
    volume_l,
    supplement_type,
    current_supplement_dose,
    current_kno3_dose,
    harvest_status
):
    is_mixotrophic = supplement_type.lower() != "none"

    if harvest_status == "READY TO HARVEST":
        return {
            "kno3_advice": "No KNO3 addition - harvest target reached",
            "supplement_advice": "No supplement addition - harvest target reached",
            "summary": "Target OD680 reached - proceed to harvest"
        }

    if nitrate_status == "Not Measured":
        supp_fb = (
            recommend_supplement(avg_ph, ph_min, ph_max, 80.0, volume_l, supplement_type, current_supplement_dose)
            if is_mixotrophic else "Autotrophic mode (no organic supplement)"
        )
        return {
            "kno3_advice": "Nitrate not measured - skip KNO3 calculation",
            "supplement_advice": supp_fb,
            "summary": "Measure nitrate for full AI dose optimization"
        }

    base_supp = round(volume_l * 1.0, 2)
    rule_kno3 = recommend_kno3(nitrate, volume_l)
    rule_supp = recommend_supplement(
        avg_ph, ph_min, ph_max, nitrate, volume_l, supplement_type, current_supplement_dose
    )

    if not is_mixotrophic or avg_ph < ph_min:
        supp_candidates = [0.0]
    elif avg_ph > ph_max + 0.4:
        supp_candidates = [0.0, round(base_supp * 0.3, 2)]
    else:
        supp_candidates = [0.0, round(base_supp * 0.5, 2), base_supp, round(base_supp * 1.2, 2)]

    if nitrate > 110:
        kno3_candidates = [0.0]
    elif nitrate < 70:
        target_ml = round(((80.0 - nitrate) / 6.0) * (volume_l / 10.0), 2)
        kno3_candidates = [0.0, round(target_ml * 0.5, 2), target_ml]
    else:
        kno3_candidates = [0.0, round(2.0 * (volume_l / 10.0), 2)]

    best_score = -float("inf")
    best_pair = (0.0, 0.0)
    best_pred_od = avg_od

    for s_cand in supp_candidates:
        for k_cand in kno3_candidates:
            pred = predict_fn(s_cand, k_cand)
            efficiency_penalty = 0.0002 * (s_cand / max(volume_l, 1.0)) + 0.0003 * k_cand
            score = pred - efficiency_penalty
            if score > best_score:
                best_score = score
                best_pair = (s_cand, k_cand)
                best_pred_od = pred

    opt_s, opt_k = best_pair
    gain_pct = round(((best_pred_od - avg_od) / max(avg_od, 0.001)) * 100.0, 1)

    if not is_mixotrophic:
        supp_text = "Autotrophic mode - Standard light + CO2 + nutrients"
    elif avg_ph < ph_min:
        supp_text = f"STOP {supplement_type} - pH below strain floor (< {ph_min})"
    elif opt_s == 0:
        supp_text = f"No extra {supplement_type} needed today"
    elif current_supplement_dose >= opt_s:
        supp_text = f"Target {opt_s} mL {supplement_type} met (dosed {current_supplement_dose} mL)"
    else:
        supp_text = f"AI Optimal: {opt_s} mL {supplement_type} ({rule_supp})"

    if nitrate > 110:
        kno3_text = "HIGH nitrate (> 110 ppm) - Skip KNO3"
    elif opt_k == 0:
        kno3_text = "Nitrate optimal - No KNO3 needed"
    elif current_kno3_dose >= opt_k:
        kno3_text = f"Target {opt_k} mL KNO3 met (dosed {current_kno3_dose} mL)"
    else:
        kno3_text = f"AI Optimal: ADD {opt_k} mL KNO3 ({rule_kno3})"

    if is_mixotrophic:
        summary = f"Simulated Optimal: {opt_s} mL {supplement_type} + {opt_k} mL KNO3 -> Est. OD680 {best_pred_od} ({gain_pct:+.1f}%)"
    else:
        summary = f"Autotrophic Optimal: {opt_k} mL KNO3 -> Est. OD680 {best_pred_od} ({gain_pct:+.1f}%)"

    return {
        "kno3_advice": kno3_text,
        "supplement_advice": supp_text,
        "summary": summary
    }


def build_domain_drivers(strain, avg_ph, ph_min, ph_max, nitrate, nitrate_status, supplement_type, mu, top_ml_features):
    drivers = [f"Strain: {strain} (Target pH {ph_min}-{ph_max})"]

    if ph_min <= avg_ph <= ph_max:
        drivers.append(f"pH {avg_ph} (Optimal window)")
    elif avg_ph < ph_min:
        drivers.append(f"pH {avg_ph} (Acidic stress for {strain})")
    else:
        drivers.append(f"pH {avg_ph} (High alkalinity - CO2 buffer helpful)")

    if nitrate_status == "Not Measured":
        drivers.append("Nitrate unmeasured (80 ppm baseline)")
    elif nitrate < 15:
        drivers.append(f"Nitrate {nitrate} ppm (Depleted - KNO3 needed)")
    elif nitrate > 110:
        drivers.append(f"Nitrate {nitrate} ppm (Saturated)")
    else:
        drivers.append(f"Nitrate {nitrate} ppm (Balanced nitrogen)")

    if supplement_type.lower() != "none":
        drivers.append(f"Mixotrophic mode: {supplement_type}")
    else:
        drivers.append("Autotrophic mode (No organic carbon)")

    if mu > 0:
        drivers.append(f"Specific growth rate mu = {mu} d^-1")
    elif mu < 0:
        drivers.append(f"Declining phase mu = {mu} d^-1")

    if top_ml_features:
        drivers.append("Top ML features: " + ", ".join(top_ml_features[:2]))

    return drivers


def guardrail_ml_prediction(
    ml_prediction,
    fallback_prediction,
    current_od,
    avg_ph,
    ph_min,
    nitrate,
    co2_status="Not Recorded"
):
    ml_prediction = safe_float(ml_prediction, fallback_prediction)
    fallback_prediction = safe_float(fallback_prediction, current_od)
    current_od = safe_float(current_od, 0.0)
    avg_ph = safe_float(avg_ph, 7.5)
    ph_min = safe_float(ph_min, 7.0)
    nitrate = safe_float(nitrate, 0.0)
    co2_status = str(co2_status or "Not Recorded").upper()

    max_reasonable_gap = max(0.18, current_od * 0.25)
    gap = abs(ml_prediction - fallback_prediction)

    if gap > max_reasonable_gap:
        blended = (0.75 * fallback_prediction) + (0.25 * ml_prediction)
    else:
        blended = (0.50 * fallback_prediction) + (0.50 * ml_prediction)

    if avg_ph < ph_min - 1.2:
        blended = min(blended, current_od * 1.03)
        if co2_status in {"ON", "PULSE"}:
            blended = min(blended, current_od * 1.01)

    if nitrate < 5:
        blended = min(blended, current_od * 1.03)

    return max(blended, 0.0)


def fallback_next_od_prediction(
    current_od,
    previous_od,
    avg_ph,
    ph_min,
    ph_max,
    nitrate,
    supplement_type="None",
    supplement_dose=0.0,
    kno3_dose=0.0,
    air_flow_rate=None,
    co2_status="Not Recorded",
    co2_flow_rate=None
):
    current_od = safe_float(current_od, 0.0)
    previous_od = safe_float(previous_od, current_od)
    avg_ph = safe_float(avg_ph, 7.5)
    ph_min = safe_float(ph_min, 7.0)
    ph_max = safe_float(ph_max, 8.5)
    nitrate = safe_float(nitrate, 0.0)
    supplement_dose = safe_float(supplement_dose, 0.0)
    kno3_dose = safe_float(kno3_dose, 0.0)
    air_flow_rate = safe_float(air_flow_rate, 0.0)
    co2_flow_rate = safe_float(co2_flow_rate, 0.0)
    co2_status = str(co2_status or "Not Recorded").upper()
    is_mixotrophic = str(supplement_type or "None").lower() != "none"

    if current_od <= 0:
        return 0.0

    if previous_od <= 0 or previous_od == current_od:
        observed_change = current_od * 0.03
    else:
        observed_change = current_od - previous_od

    observed_change = max(
        min(observed_change, current_od * 0.25),
        -current_od * 0.20
    )

    if observed_change >= 0:
        growth_factor = 1.0

        if avg_ph < ph_min - 1.5:
            growth_factor *= 0.20
        elif avg_ph < ph_min - 0.8:
            growth_factor *= 0.45
        elif avg_ph < ph_min:
            growth_factor *= 0.75
        elif ph_min <= avg_ph <= ph_max:
            growth_factor *= 1.08
        elif ph_max < avg_ph <= ph_max + 0.5:
            growth_factor *= 0.95
        else:
            growth_factor *= 0.75

        if nitrate < 5:
            growth_factor *= 0.45
        elif nitrate < 10:
            growth_factor *= 0.65
        elif 20 <= nitrate <= 100:
            growth_factor *= 1.05
        elif nitrate > 150:
            growth_factor *= 0.90

        if is_mixotrophic and supplement_dose > 0 and avg_ph >= ph_min:
            growth_factor *= 1.04
        elif is_mixotrophic and supplement_dose > 0 and avg_ph < ph_min:
            growth_factor *= 0.85

        if kno3_dose > 0 and nitrate < 70:
            growth_factor *= 1.04

        if air_flow_rate > 0:
            growth_factor *= 1.02

        if co2_status in {"ON", "PULSE"} and avg_ph < ph_min:
            growth_factor *= 0.75
        elif co2_status in {"ON", "PULSE"} and avg_ph > ph_max:
            growth_factor *= 1.04
        elif co2_flow_rate > 0 and avg_ph < ph_min:
            growth_factor *= 0.75

        adjusted_change = observed_change * growth_factor
    else:
        decline_factor = 1.0

        if avg_ph < ph_min - 0.8 or avg_ph > ph_max + 0.8:
            decline_factor *= 1.15
        elif ph_min <= avg_ph <= ph_max:
            decline_factor *= 0.85

        if nitrate < 10:
            decline_factor *= 1.10
        elif 20 <= nitrate <= 100:
            decline_factor *= 0.90

        if co2_status in {"ON", "PULSE"} and avg_ph < ph_min:
            decline_factor *= 1.10

        adjusted_change = observed_change * decline_factor

    if avg_ph < ph_min - 1.5:
        adjusted_change = min(adjusted_change, current_od * 0.02)
        if co2_status in {"ON", "PULSE"} or co2_flow_rate > 0:
            adjusted_change = min(adjusted_change, current_od * 0.01)

    predicted = current_od + adjusted_change
    return round(max(predicted, 0.0), 4)


def estimate_harvest_time(current_od, predicted_next_od, target_od=1.0, rollout_days=None):
    current_od = safe_float(current_od, 0.0)
    predicted_next_od = safe_float(predicted_next_od, current_od)
    target_od = safe_float(target_od, 1.0)

    if target_od <= 0:
        target_od = 1.0

    readiness = min((current_od / target_od) * 100.0, 100.0)
    readiness = round(readiness, 1)

    daily_increase = predicted_next_od - current_od

    if current_od >= target_od:
        return {
            "days_to_harvest": 0,
            "harvest_status": "READY TO HARVEST",
            "readiness_percent": readiness
        }

    if rollout_days is not None:
        days = rollout_days
    elif daily_increase <= 0:
        return {
            "days_to_harvest": "Unknown",
            "harvest_status": "NOT READY - Growth slowing or plateau",
            "readiness_percent": readiness
        }
    else:
        days = math.ceil((target_od - current_od) / daily_increase)

    if readiness < 70:
        status = "NOT READY"
    elif 70 <= readiness < 90:
        status = "GROWING"
    elif 90 <= readiness < 100:
        status = "ALMOST READY"
    else:
        status = "READY TO HARVEST"

    return {
        "days_to_harvest": days,
        "harvest_status": status,
        "readiness_percent": readiness
    }


def recommend_kno3(nitrate, volume_l):
    nitrate = safe_float(nitrate, 0.0)
    volume_l = safe_float(volume_l, 10.0)

    if nitrate < 70:
        kno3_ml = ((80.0 - nitrate) / 6.0) * (volume_l / 10.0)
        return f"ADD {round(kno3_ml, 2)} mL KNO3"

    if nitrate > 110:
        return "HIGH nitrate - Skip KNO3 dosing"

    return "Stable - No KNO3 needed"


def recommend_supplement(avg_ph, ph_min, ph_max, nitrate, volume_l, supplement_type, current_dose):
    if str(supplement_type or "None").lower() == "none":
        return "Autotrophic mode (no organic supplement)"

    avg_ph = safe_float(avg_ph, 7.5)
    ph_min = safe_float(ph_min, 7.0)
    ph_max = safe_float(ph_max, 8.5)
    nitrate = safe_float(nitrate, 0.0)
    volume_l = safe_float(volume_l, 10.0)
    current_dose = safe_float(current_dose, 0.0)

    base_dose = volume_l * 1.0

    if avg_ph < ph_min:
        return f"STOP {supplement_type} - pH below {ph_min}"

    if avg_ph > ph_max + 0.4:
        suggested = round(base_dose * 0.3, 2)
    elif nitrate < 10:
        suggested = round(base_dose * 0.5, 2)
    elif ph_min <= avg_ph <= ph_max:
        suggested = round(base_dose, 2)
    else:
        suggested = round(base_dose * 0.7, 2)

    if current_dose >= suggested and suggested > 0:
        return f"Today's {supplement_type} dose is sufficient"
    return f"Suggested {supplement_type}: {suggested} mL"


def recommend_co2(avg_ph, ph_min, ph_max, current_co2_status="Not Recorded"):
    avg_ph = safe_float(avg_ph, 7.5)
    ph_min = safe_float(ph_min, 7.0)
    ph_max = safe_float(ph_max, 8.5)
    current_co2_status = str(current_co2_status or "Not Recorded").upper()

    if avg_ph < ph_min - 1.2:
        return "CO2 OFF - Critical acidic pH"
    if avg_ph < ph_min:
        return f"CO2 OFF - pH below target ({ph_min})"
    if ph_min <= avg_ph <= ph_max:
        if current_co2_status in {"ON", "PULSE"}:
            return "CO2 pulse only if needed - pH optimal"
        return "CO2 normal / pulse only if needed"
    if avg_ph <= ph_max + 0.8:
        return "CO2 ON - Controlled pulse to lower pH"

    return "CO2 ON - Very high pH, monitor closely"


def classify_culture_health(avg_ph, ph_min, ph_max, nitrate, avg_od, predicted_next_od):
    avg_ph = safe_float(avg_ph, 7.5)
    ph_min = safe_float(ph_min, 7.0)
    ph_max = safe_float(ph_max, 8.5)
    nitrate = safe_float(nitrate, 0.0)
    avg_od = safe_float(avg_od, 0.0)
    predicted_next_od = safe_float(predicted_next_od, avg_od)

    if avg_ph < ph_min - 1.5:
        return "CRITICAL - Strongly acidic culture"
    if avg_ph < ph_min - 0.8:
        return "CRITICAL - Acidic culture"
    if avg_ph < ph_min:
        return "WARNING - Low pH, avoid organic carbon & CO2"
    if avg_ph > ph_max + 0.8:
        return "WARNING - Very high pH"
    if nitrate < 10:
        return "WARNING - Nitrate depleted"
    if predicted_next_od < avg_od:
        return "WARNING - OD680 may decline"

    return "Healthy / Growing"
