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


def safe_float(value, default=0.0):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (ValueError, TypeError):
        return default


def compute_specific_growth_rate(current_od, previous_od, days_elapsed=1.0):
    """
    Compute specific growth rate mu = ln(OD2 / OD1) / dt (day^-1).
    """
    current_od = safe_float(current_od, 0.0)
    previous_od = safe_float(previous_od, 0.0)
    days_elapsed = safe_float(days_elapsed, 1.0)

    if current_od <= 0 or previous_od <= 0 or days_elapsed <= 0:
        return 0.0

    mu = math.log(current_od / previous_od) / days_elapsed
    return round(mu, 4)


def calibrate_dcw_model(pooled_data, od_value, volume_l):
    """
    Convert OD680 to Dry Cell Weight (g/L) and total reactor dry biomass (g).
    Automatically fits a linear calibration curve from harvested rows when
    at least 3 valid (AvgOD, Biomass_g, Volume(L)) records exist across tabs;
    otherwise uses a standard Desmodesmus maximus default factor (0.42 g/L per OD680).
    """
    od_value = max(safe_float(od_value, 0.0), 0.0)
    volume_l = max(safe_float(volume_l, 10.0), 0.0)

    default_factor = 0.42
    dcw_g_l = od_value * default_factor
    calibration_source = "Default Desmodesmus factor (0.42)"

    try:
        if pooled_data and len(pooled_data) > 3:
            df = pd.DataFrame(pooled_data[1:], columns=pooled_data[0])
            if {"AvgOD", "Biomass_g", "Volume(L)"}.issubset(df.columns):
                cal_df = df[["AvgOD", "Biomass_g", "Volume(L)"]].copy()
                for col in ["AvgOD", "Biomass_g", "Volume(L)"]:
                    cal_df[col] = pd.to_numeric(cal_df[col], errors="coerce")

                cal_df = cal_df.dropna()
                cal_df = cal_df[
                    (cal_df["AvgOD"] > 0)
                    & (cal_df["Biomass_g"] > 0)
                    & (cal_df["Volume(L)"] > 0)
                ]

                if len(cal_df) >= 3:
                    X_cal = cal_df[["AvgOD"]].values
                    y_cal = (cal_df["Biomass_g"] / cal_df["Volume(L)"]).values

                    reg = LinearRegression()
                    reg.fit(X_cal, y_cal)

                    if float(reg.coef_[0]) > 0:
                        pred_dcw = float(reg.predict([[od_value]])[0])
                        dcw_g_l = max(pred_dcw, 0.0)
                        calibration_source = f"Lab-calibrated (N={len(cal_df)})"
    except Exception:
        pass

    dcw_g_l = round(dcw_g_l, 4)
    total_biomass_g = round(dcw_g_l * volume_l, 2)

    return {
        "dcw_g_l": dcw_g_l,
        "total_biomass_g": total_biomass_g,
        "calibration_source": calibration_source
    }


def run_advanced_ai_pipeline(
    pooled_data,
    container,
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
    pineapple_dose,
    kno3_dose,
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
    Full prescriptive bioprocess AI pipeline:
    1. Cross-container pooled training with K-Fold tournament across 4 ML models
       (Random Forest, Gradient Boosting, SVR, ANN/MLP).
    2. Model-agnostic permutation importance for live driver attribution.
    3. 24-hour OD680 forecast with biological stress guardrails.
    4. 14-day autoregressive growth trajectory rollout.
    5. In-silico prescriptive (Pineapple, KNO3) dose optimization.
    6. Live OD680 -> DCW (g/L) calibration and specific growth rate (mu).
    """
    trained_pipeline = None
    winning_model = "Biological Guardrail Fallback"
    model_rmse = None
    model_r2 = None
    leaderboard = []
    top_drivers = []

    try:
        if pooled_data and len(pooled_data) >= 12:
            df = pd.DataFrame(pooled_data[1:], columns=pooled_data[0])

            required_cols = [
                "Container",
                "Day",
                "SystemType",
                "ContainerType",
                "CultureCondition",
                "Volume(L)",
                "SamplingVolume(L)",
                "PreviousOD",
                "AvgOD",
                "AvgPH",
                "Nitrate",
                "PineappleDose",
                "KNO3Dose"
            ]

            if all(col in df.columns for col in required_cols):
                optional_numeric_cols = [
                    "AirFlowRate_L_min",
                    "CO2FlowRate_L_min",
                    "CO2Duration_min",
                    "ImageMeanR",
                    "ImageMeanG",
                    "ImageMeanB",
                    "ImageBrightness",
                    "ImageGreenIndex",
                    "ImageExcessGreen",
                    "ImageBrownIndex"
                ]

                numeric_cols = [
                    "Day",
                    "Volume(L)",
                    "SamplingVolume(L)",
                    "PreviousOD",
                    "AvgOD",
                    "AvgPH",
                    "Nitrate",
                    "PineappleDose",
                    "KNO3Dose"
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

                for col in ["Container", "SystemType", "ContainerType", "CultureCondition"]:
                    df[col] = df[col].replace("", "Unknown").fillna("Unknown")

                df = df.dropna(subset=numeric_cols)

                # Group by Container so Day shifts never cross between separate reactors
                df = df.sort_values(by=["Container", "Day"]).reset_index(drop=True)
                df["DaysElapsed"] = df.groupby("Container")["Day"].shift(-1) - df["Day"]
                df["NextRecordedOD"] = df.groupby("Container")["AvgOD"].shift(-1)

                train_df = df.dropna(subset=["DaysElapsed", "NextRecordedOD"]).copy()
                train_df = train_df[train_df["DaysElapsed"] > 0]

                if len(train_df) >= 10:
                    training_samples = len(train_df)
                    train_df["DailyODDelta"] = (
                        (train_df["NextRecordedOD"] - train_df["AvgOD"]) / train_df["DaysElapsed"]
                    )

                    categorical_cols = [
                        "SystemType",
                        "ContainerType",
                        "CultureCondition",
                        "CO2Status"
                    ]

                    feature_cols = [
                        "Day",
                        "SystemType",
                        "ContainerType",
                        "CultureCondition",
                        "Volume(L)",
                        "SamplingVolume(L)",
                        "PreviousOD",
                        "AvgOD",
                        "AvgPH",
                        "Nitrate",
                        "PineappleDose",
                        "KNO3Dose",
                        "AirFlowRate_L_min",
                        "CO2Status",
                        "CO2FlowRate_L_min",
                        "CO2Duration_min",
                        "ImageMeanR",
                        "ImageMeanG",
                        "ImageMeanB",
                        "ImageBrightness",
                        "ImageGreenIndex",
                        "ImageExcessGreen",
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

    def predict_single_step(
        step_day,
        step_prev_od,
        step_curr_od,
        step_pineapple,
        step_kno3
    ):
        fb = fallback_next_od_prediction(
            current_od=step_curr_od,
            previous_od=step_prev_od,
            avg_ph=avg_ph,
            nitrate=nitrate,
            pineapple_dose=step_pineapple,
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
                "SystemType": system_type,
                "ContainerType": container_type,
                "CultureCondition": culture_condition,
                "Volume(L)": volume_l,
                "SamplingVolume(L)": sampling_volume_l,
                "PreviousOD": step_prev_od,
                "AvgOD": step_curr_od,
                "AvgPH": avg_ph,
                "Nitrate": nitrate,
                "PineappleDose": step_pineapple,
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
                nitrate=nitrate,
                co2_status=co2_status
            )
            return round(blended, 4)
        except Exception:
            return fb

    # 1. Next-Day (24h) OD680 Prediction
    next_od_predicted = predict_single_step(day, previous_od, avg_od, pineapple_dose, kno3_dose)

    # 2. 14-Day Autoregressive Growth Trajectory Rollout
    trajectory = []
    roll_prev = previous_od
    roll_curr = avg_od
    rollout_harvest_day = None

    for offset in range(1, 15):
        future_day = day + offset
        sim_pine = pineapple_dose if offset == 1 else (volume_l * 1.0 if avg_ph >= 8.2 else 0.0)
        sim_kno3 = kno3_dose if offset == 1 else 0.0
        pred_od = predict_single_step(future_day, roll_prev, roll_curr, sim_pine, sim_kno3)
        trajectory.append({
            "day": future_day,
            "predicted_od": pred_od
        })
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
        predict_fn=lambda p_dose, k_dose: predict_single_step(day, previous_od, avg_od, p_dose, k_dose),
        avg_od=avg_od,
        avg_ph=avg_ph,
        nitrate=nitrate,
        nitrate_status=nitrate_status,
        volume_l=volume_l,
        current_pineapple_dose=pineapple_dose,
        current_kno3_dose=kno3_dose,
        harvest_status=harvest_info["harvest_status"]
    )

    # 5. Biomass Calibration (DCW g/L) & Specific Growth Rate (mu)
    dcw_info = calibrate_dcw_model(pooled_data, avg_od, volume_l)
    next_dcw_info = calibrate_dcw_model(pooled_data, next_od_predicted, volume_l)
    specific_growth_rate = compute_specific_growth_rate(avg_od, previous_od, days_since_last_sample)

    # 6. Domain Driver Attribution
    domain_drivers = build_domain_drivers(
        avg_ph=avg_ph,
        nitrate=nitrate,
        nitrate_status=nitrate_status,
        pineapple_dose=pineapple_dose,
        co2_status=co2_status,
        mu=specific_growth_rate,
        top_ml_features=top_drivers
    )

    return {
        "next_od_predicted": next_od_predicted,
        "harvest_info": harvest_info,
        "kno3_advice": optimal_dosing["kno3_advice"],
        "pineapple_advice": optimal_dosing["pineapple_advice"],
        "co2_advice": recommend_co2(avg_ph, co2_status),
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
    nitrate,
    nitrate_status,
    volume_l,
    current_pineapple_dose,
    current_kno3_dose,
    harvest_status
):
    if harvest_status == "READY TO HARVEST":
        return {
            "kno3_advice": "No KNO3 addition - harvest target reached",
            "pineapple_advice": "No pineapple addition - harvest target reached",
            "summary": "Target OD680 reached — proceed to harvest"
        }

    if nitrate_status == "Not Measured":
        pine_fallback = recommend_pineapple(avg_ph, 80.0, volume_l, current_pineapple_dose)
        return {
            "kno3_advice": "Nitrate not measured - skip KNO3 calculation",
            "pineapple_advice": pine_fallback,
            "summary": "Measure nitrate for full AI dose optimization"
        }

    base_pine = round(volume_l * 1.0, 2)
    rule_kno3 = recommend_kno3(nitrate, volume_l)
    rule_pine = recommend_pineapple(avg_ph, nitrate, volume_l, current_pineapple_dose)

    if avg_ph < 8.2:
        pine_candidates = [0.0]
    elif avg_ph > 10.2:
        pine_candidates = [0.0, round(base_pine * 0.3, 2)]
    else:
        pine_candidates = [0.0, round(base_pine * 0.5, 2), base_pine, round(base_pine * 1.2, 2)]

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

    for p_cand in pine_candidates:
        for k_cand in kno3_candidates:
            pred = predict_fn(p_cand, k_cand)
            efficiency_penalty = 0.0002 * (p_cand / max(volume_l, 1.0)) + 0.0003 * k_cand
            score = pred - efficiency_penalty
            if score > best_score:
                best_score = score
                best_pair = (p_cand, k_cand)
                best_pred_od = pred

    opt_p, opt_k = best_pair
    gain_pct = round(((best_pred_od - avg_od) / max(avg_od, 0.001)) * 100.0, 1)

    if avg_ph < 8.2:
        pine_text = "STOP pineapple - pH too acidic (< 8.2)"
    elif opt_p == 0:
        pine_text = "No extra pineapple needed today"
    elif current_pineapple_dose >= opt_p:
        pine_text = f"Target {opt_p} mL met (already dosed {current_pineapple_dose} mL)"
    else:
        pine_text = f"AI Optimal: {opt_p} mL pineapple ({rule_pine})"

    if nitrate > 110:
        kno3_text = "HIGH nitrate (> 110 ppm) - Skip KNO3"
    elif opt_k == 0:
        kno3_text = "Nitrate optimal - No KNO3 needed"
    elif current_kno3_dose >= opt_k:
        kno3_text = f"Target {opt_k} mL met (already dosed {current_kno3_dose} mL)"
    else:
        kno3_text = f"AI Optimal: ADD {opt_k} mL KNO3 ({rule_kno3})"

    return {
        "kno3_advice": kno3_text,
        "pineapple_advice": pine_text,
        "summary": f"Simulated Optimal: {opt_p} mL Pineapple + {opt_k} mL KNO3 -> Est. OD680 {best_pred_od} ({gain_pct:+.1f}%)"
    }


def build_domain_drivers(avg_ph, nitrate, nitrate_status, pineapple_dose, co2_status, mu, top_ml_features):
    drivers = []

    if 8.2 <= avg_ph <= 9.8:
        drivers.append(f"pH {avg_ph} (Optimal alkaline window)")
    elif avg_ph < 8.2:
        drivers.append(f"pH {avg_ph} (Acidic stress - limiting growth)")
    else:
        drivers.append(f"pH {avg_ph} (High alkalinity - CO2 buffer helpful)")

    if nitrate_status == "Not Measured":
        drivers.append("Nitrate unmeasured (using 80 ppm baseline)")
    elif nitrate < 15:
        drivers.append(f"Nitrate {nitrate} ppm (Depleted - KNO3 boost needed)")
    elif nitrate > 110:
        drivers.append(f"Nitrate {nitrate} ppm (Saturated)")
    else:
        drivers.append(f"Nitrate {nitrate} ppm (Balanced nitrogen)")

    if mu > 0:
        drivers.append(f"Specific growth rate mu = {mu} d^-1 (Exponential)")
    elif mu < 0:
        drivers.append(f"Specific growth rate mu = {mu} d^-1 (Declining phase)")

    if top_ml_features:
        drivers.append("Top ML features: " + ", ".join(top_ml_features[:2]))

    return drivers


def guardrail_ml_prediction(
    ml_prediction,
    fallback_prediction,
    current_od,
    avg_ph,
    nitrate,
    co2_status="Not Recorded"
):
    ml_prediction = safe_float(ml_prediction, fallback_prediction)
    fallback_prediction = safe_float(fallback_prediction, current_od)
    current_od = safe_float(current_od, 0.0)
    avg_ph = safe_float(avg_ph, 7.0)
    nitrate = safe_float(nitrate, 0.0)
    co2_status = str(co2_status or "Not Recorded").upper()

    max_reasonable_gap = max(0.18, current_od * 0.25)
    gap = abs(ml_prediction - fallback_prediction)

    if gap > max_reasonable_gap:
        blended = (0.75 * fallback_prediction) + (0.25 * ml_prediction)
    else:
        blended = (0.50 * fallback_prediction) + (0.50 * ml_prediction)

    if avg_ph < 6.5:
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
    nitrate,
    pineapple_dose,
    kno3_dose,
    air_flow_rate=None,
    co2_status="Not Recorded",
    co2_flow_rate=None
):
    current_od = safe_float(current_od, 0.0)
    previous_od = safe_float(previous_od, current_od)
    avg_ph = safe_float(avg_ph, 7.0)
    nitrate = safe_float(nitrate, 0.0)
    pineapple_dose = safe_float(pineapple_dose, 0.0)
    kno3_dose = safe_float(kno3_dose, 0.0)
    air_flow_rate = safe_float(air_flow_rate, 0.0)
    co2_flow_rate = safe_float(co2_flow_rate, 0.0)
    co2_status = str(co2_status or "Not Recorded").upper()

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

        if avg_ph < 6.5:
            growth_factor *= 0.20
        elif avg_ph < 7.0:
            growth_factor *= 0.40
        elif avg_ph < 8.2:
            growth_factor *= 0.75
        elif 8.2 <= avg_ph <= 9.8:
            growth_factor *= 1.08
        elif 9.8 < avg_ph <= 10.2:
            growth_factor *= 0.95
        elif avg_ph > 10.2:
            growth_factor *= 0.75

        if nitrate < 5:
            growth_factor *= 0.45
        elif nitrate < 10:
            growth_factor *= 0.65
        elif 20 <= nitrate <= 100:
            growth_factor *= 1.05
        elif nitrate > 150:
            growth_factor *= 0.90

        if pineapple_dose > 0 and avg_ph >= 8.2:
            growth_factor *= 1.04
        elif pineapple_dose > 0 and avg_ph < 8.2:
            growth_factor *= 0.85

        if kno3_dose > 0 and nitrate < 70:
            growth_factor *= 1.04

        if air_flow_rate > 0:
            growth_factor *= 1.02

        if co2_status in {"ON", "PULSE"} and avg_ph < 8.2:
            growth_factor *= 0.75
        elif co2_status in {"ON", "PULSE"} and avg_ph > 10.2:
            growth_factor *= 1.03
        elif co2_flow_rate > 0 and avg_ph < 8.2:
            growth_factor *= 0.75

        adjusted_change = observed_change * growth_factor
    else:
        decline_factor = 1.0

        if avg_ph < 7.0 or avg_ph > 10.5:
            decline_factor *= 1.15
        elif 8.2 <= avg_ph <= 9.8:
            decline_factor *= 0.85

        if nitrate < 10:
            decline_factor *= 1.10
        elif 20 <= nitrate <= 100:
            decline_factor *= 0.90

        if co2_status in {"ON", "PULSE"} and avg_ph < 8.2:
            decline_factor *= 1.10

        adjusted_change = observed_change * decline_factor

    if avg_ph < 6.5:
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
        return f"ADD {round(kno3_ml, 2)} ml KNO3"

    if nitrate > 110:
        return "HIGH nitrate - Skip KNO3 dosing"

    return "Stable - No KNO3 needed"


def recommend_pineapple(avg_ph, nitrate, volume_l, current_pineapple_dose):
    avg_ph = safe_float(avg_ph, 7.0)
    nitrate = safe_float(nitrate, 0.0)
    volume_l = safe_float(volume_l, 10.0)
    current_pineapple_dose = safe_float(current_pineapple_dose, 0.0)

    base_dose = volume_l * 1.0

    if avg_ph < 8.2:
        return "STOP pineapple - pH too acidic"

    if avg_ph > 10.2:
        suggested = round(base_dose * 0.3, 2)
        if current_pineapple_dose >= suggested and suggested > 0:
            return "No extra pineapple - today's dose is already sufficient"
        return f"Reduce pineapple. Suggested: {suggested} ml"

    if nitrate < 10:
        suggested = round(base_dose * 0.5, 2)
        if current_pineapple_dose >= suggested and suggested > 0:
            return "No extra pineapple - today's dose is already sufficient"
        return f"Low nitrate. Suggested pineapple: {suggested} ml"

    if 8.2 <= avg_ph <= 9.5:
        suggested = round(base_dose, 2)
        if current_pineapple_dose >= suggested and suggested > 0:
            return "No extra pineapple - today's dose is already sufficient"
        return f"Suggested pineapple: {suggested} ml"

    if 9.5 < avg_ph <= 10.2:
        suggested = round(base_dose * 0.7, 2)
        if current_pineapple_dose >= suggested and suggested > 0:
            return "No extra pineapple - today's dose is already sufficient"
        return f"Suggested pineapple: {suggested} ml"

    return f"Suggested pineapple: {round(base_dose, 2)} ml"


def recommend_co2(avg_ph, current_co2_status="Not Recorded"):
    avg_ph = safe_float(avg_ph, 7.0)
    current_co2_status = str(current_co2_status or "Not Recorded").upper()

    if avg_ph < 6.5:
        return "CO2 OFF - Critical acidic pH"
    if 6.5 <= avg_ph < 7.0:
        return "CO2 OFF - Acidic pH"
    if 7.0 <= avg_ph < 8.2:
        return "CO2 OFF - pH still low"
    if 8.2 <= avg_ph <= 10.2:
        if current_co2_status in {"ON", "PULSE"}:
            return "CO2 pulse only if needed - pH acceptable"
        return "CO2 normal / pulse only if needed"
    if 10.2 < avg_ph <= 10.8:
        return "CO2 ON - Controlled pulse to reduce high pH"

    return "CO2 ON - Very high pH, monitor closely"


def classify_culture_health(avg_ph, nitrate, avg_od, predicted_next_od):
    avg_ph = safe_float(avg_ph, 7.0)
    nitrate = safe_float(nitrate, 0.0)
    avg_od = safe_float(avg_od, 0.0)
    predicted_next_od = safe_float(predicted_next_od, avg_od)

    if avg_ph < 6.5:
        return "CRITICAL - Strongly acidic culture"
    if 6.5 <= avg_ph < 7.0:
        return "CRITICAL - Acidic culture"
    if 7.0 <= avg_ph < 8.2:
        return "WARNING - Low pH, avoid pineapple and CO2"
    if avg_ph > 10.5:
        return "WARNING - Very high pH"
    if nitrate < 10:
        return "WARNING - Nitrate depleted"
    if predicted_next_od < avg_od:
        return "WARNING - OD680 may decline"

    return "Healthy / Growing"
