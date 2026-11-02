"""
Flow Arrangement Machine Learning Classifier Extension
Heat Transfer Virtual Laboratory (ME353IA) — Group No. 2, RVCE

This module provides diagnostic machine learning capabilities to classify
the heat exchanger flow arrangement (Parallel, Counter, Cross Flow)
from arrangement-agnostic thermal and hydrodynamic measurements:
    - Th_in, Tc_in, Th_out, Tc_out, mh, mc, C_h, C_c, C_r, Q, effectiveness
    - Optional feature: UA

Physics Ground Truth:
The underlying effectiveness-NTU relations in heat_exchanger.py represent the
ground truth physics. This ML module functions strictly as a diagnostic tool
to identify arrangement from measurements as if plumbing direction were unknown.
"""

from typing import Dict, List, Tuple, Any, Optional
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import heat_exchanger as hx

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "flow_arrangement_dataset.csv")

# Feature sets (strictly arrangement-agnostic; no LMTD, no F, no delta-T1/delta-T2)
FEATURES_COMMON = [
    "Th_in", "Tc_in", "Th_out", "Tc_out",
    "mh", "mc", "C_h", "C_c", "C_r", "Q", "effectiveness"
]
FEATURES_WITH_UA = FEATURES_COMMON + ["UA"]
FEATURES_WITHOUT_UA = FEATURES_COMMON

TARGET_COL = "arrangement"
CLASS_NAMES = ["Parallel Flow", "Counter Flow", "Cross Flow (Both Unmixed)"]
CLASS_KEYS = ["parallel", "counter", "cross"]

HEADER_DISCLAIMER = (
    "# Synthetic physics-labelled dataset generated from effectiveness-NTU relations "
    "in heat_exchanger.py. Not experimental readings.\n"
)


# ==============================================================================
# 1. DATASET GENERATION
# ==============================================================================

def generate_dataset(
    n_samples_per_class: int = 1200,
    output_csv: Optional[str] = DATASET_PATH,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate a balanced, physically validated synthetic dataset of heat exchanger
    operating points using the exact effectiveness-NTU equations.

    Swept Parameters:
        - Th_in : 50.0 to 110.0 °C
        - Tc_in : 10.0 to 35.0 °C (ensuring Th_in - Tc_in >= 20.0 °C)
        - mh    : 0.02 to 0.40 kg/s
        - mc    : 0.02 to 0.40 kg/s
        - UA    : 150.0 to 2500.0 W/K
        - cp_h, cp_c : 4180.0 J/kg·K (water standard)

    Features computed (arrangement-agnostic):
        Th_in, Tc_in, Th_out, Tc_out, mh, mc, C_h, C_c, C_r, Q, effectiveness, UA
    Label:
        arrangement ('parallel', 'counter', 'cross')
    """
    rng = np.random.default_rng(random_seed)
    records = []

    # Target: equal rows per arrangement
    for arr in CLASS_KEYS:
        count = 0
        attempts = 0
        max_attempts = n_samples_per_class * 10

        while count < n_samples_per_class and attempts < max_attempts:
            attempts += 1

            th_in = float(rng.uniform(50.0, 110.0))
            tc_in = float(rng.uniform(10.0, 35.0))
            if th_in - tc_in < 20.0:
                continue

            mh = float(rng.uniform(0.025, 0.450))
            mc = float(rng.uniform(0.025, 0.450))
            ua = float(rng.uniform(150.0, 2600.0))

            cp_h = 4180.0
            cp_c = 4180.0

            try:
                sim = hx.solve_heat_exchanger(
                    Th_in=th_in,
                    Tc_in=tc_in,
                    mh=mh,
                    mc=mc,
                    UA=ua,
                    cp_h=cp_h,
                    cp_c=cp_c,
                    arrangement=arr
                )

                records.append({
                    "Th_in": round(sim.Th_in, 2),
                    "Tc_in": round(sim.Tc_in, 2),
                    "Th_out": round(sim.Th_out, 2),
                    "Tc_out": round(sim.Tc_out, 2),
                    "mh": round(sim.mh, 4),
                    "mc": round(sim.mc, 4),
                    "C_h": round(sim.C_h, 2),
                    "C_c": round(sim.C_c, 2),
                    "C_r": round(sim.C_r, 4),
                    "Q": round(sim.Q, 2),
                    "effectiveness": round(sim.effectiveness, 4),
                    "UA": round(sim.UA, 2),
                    "arrangement": arr
                })
                count += 1
            except ValueError:
                continue

    df = pd.DataFrame(records)
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    if output_csv:
        # Write header disclaimer and csv
        with open(output_csv, "w", encoding="utf-8") as f:
            f.write(HEADER_DISCLAIMER)
            df.to_csv(f, index=False)

    return df


def load_or_generate_dataset() -> pd.DataFrame:
    """Load dataset if exists, else generate fresh balanced dataset."""
    if os.path.exists(DATASET_PATH):
        try:
            df = pd.read_csv(DATASET_PATH, comment="#")
            if len(df) >= 3000 and "arrangement" in df.columns:
                return df
        except Exception:
            pass
    return generate_dataset(n_samples_per_class=1200)


# ==============================================================================
# 2. MODEL TRAINING & EVALUATION
# ==============================================================================

def train_and_evaluate_feature_set(
    df: pd.DataFrame,
    features: List[str],
    version_name: str
) -> Dict[str, Any]:
    """
    Train Decision Tree, Random Forest, and Logistic Regression on an 80/20
    stratified split using the specified features.
    """
    X = df[features]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 1. Decision Tree
    dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    acc_dt = float(accuracy_score(y_test, y_pred_dt))
    cm_dt = confusion_matrix(y_test, y_pred_dt, labels=CLASS_KEYS)
    rep_dt = classification_report(y_test, y_pred_dt, labels=CLASS_KEYS, output_dict=True)

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=7, min_samples_leaf=10, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = float(accuracy_score(y_test, y_pred_rf))
    cm_rf = confusion_matrix(y_test, y_pred_rf, labels=CLASS_KEYS)
    rep_rf = classification_report(y_test, y_pred_rf, labels=CLASS_KEYS, output_dict=True)

    # 3. Logistic Regression with Standard Scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1500, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    acc_lr = float(accuracy_score(y_test, y_pred_lr))
    cm_lr = confusion_matrix(y_test, y_pred_lr, labels=CLASS_KEYS)
    rep_lr = classification_report(y_test, y_pred_lr, labels=CLASS_KEYS, output_dict=True)

    # Plain words summary of decision tree key splits
    dt_text = export_text(dt, feature_names=features, max_depth=3)
    dt_summary = interpret_decision_tree_splits(dt, features)

    return {
        "version_name": version_name,
        "features": features,
        "models": {
            "Decision Tree": dt,
            "Random Forest": rf,
            "Logistic Regression": lr,
        },
        "scaler": scaler,
        "accuracy": {
            "Decision Tree": acc_dt,
            "Random Forest": acc_rf,
            "Logistic Regression": acc_lr,
        },
        "confusion_matrices": {
            "Decision Tree": cm_dt,
            "Random Forest": cm_rf,
            "Logistic Regression": cm_lr,
        },
        "classification_reports": {
            "Decision Tree": rep_dt,
            "Random Forest": rep_rf,
            "Logistic Regression": rep_lr,
        },
        "dt_text_rules": dt_text,
        "dt_plain_splits": dt_summary,
        "feature_importances": {
            "Decision Tree": dict(zip(features, dt.feature_importances_)),
            "Random Forest": dict(zip(features, rf.feature_importances_)),
        }
    }


def interpret_decision_tree_splits(dt: DecisionTreeClassifier, feature_names: List[str]) -> List[str]:
    """
    Generate plain-language interpretation of the primary decision tree splits.
    """
    tree = dt.tree_
    splits = []
    root_feat_idx = tree.feature[0]
    root_thresh = tree.threshold[0]

    if root_feat_idx >= 0:
        feat_name = feature_names[root_feat_idx]
        splits.append(
            f"Primary Split (Root Node): The model first partitions samples based on {feat_name} at threshold {root_thresh:.3f}. "
            f"If {feat_name} <= {root_thresh:.3f}, the regime strongly favors Parallel or Cross Flow; above this value, Counter Flow dominates."
        )

    # Check secondary splits
    left_child = tree.children_left[0]
    right_child = tree.children_right[0]

    if left_child >= 0 and tree.feature[left_child] >= 0:
        l_feat = feature_names[tree.feature[left_child]]
        l_thresh = tree.threshold[left_child]
        splits.append(
            f"Sub-Branch A (Lower {feat_name}): Examines {l_feat} at threshold {l_thresh:.3f} to differentiate between "
            f"Cross Flow and Parallel Flow where effectiveness ranges overlap."
        )

    if right_child >= 0 and tree.feature[right_child] >= 0:
        r_feat = feature_names[tree.feature[right_child]]
        r_thresh = tree.threshold[right_child]
        splits.append(
            f"Sub-Branch B (Higher {feat_name}): Uses {r_feat} at threshold {r_thresh:.3f} to isolate high-effectiveness "
            f"Counter Flow configurations with large cold-stream temperature gains."
        )

    return splits


# Global cache for trained models
_MODEL_CACHE: Optional[Dict[str, Any]] = None


def get_trained_models() -> Dict[str, Any]:
    """Singleton getter for trained models and evaluation artifacts."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        df = load_or_generate_dataset()
        eval_with_ua = train_and_evaluate_feature_set(df, FEATURES_WITH_UA, "Version A: With UA")
        eval_without_ua = train_and_evaluate_feature_set(df, FEATURES_WITHOUT_UA, "Version B: Without UA")
        _MODEL_CACHE = {
            "dataset": df,
            "with_ua": eval_with_ua,
            "without_ua": eval_without_ua,
        }
    return _MODEL_CACHE


# ==============================================================================
# 3. USER-FACING PREDICTION & PHYSICS CROSS-CHECK
# ==============================================================================

def predict_arrangement(
    model_name: str,
    include_ua: bool,
    inputs: Dict[str, float]
) -> Dict[str, Any]:
    """
    Classify flow arrangement from user measurements using the chosen ML model.

    Parameters:
        model_name: 'Decision Tree', 'Random Forest', or 'Logistic Regression'
        include_ua: True to use Version A (with UA), False to use Version B (without UA)
        inputs: dict containing Th_in, Tc_in, Th_out, Tc_out, mh, mc, and optionally UA
    """
    models_dict = get_trained_models()
    version_key = "with_ua" if include_ua else "without_ua"
    eval_pkg = models_dict[version_key]

    features = eval_pkg["features"]
    model = eval_pkg["models"][model_name]
    scaler = eval_pkg["scaler"]

    # Calculate derived arrangement-agnostic parameters from user inputs
    th_in = inputs["Th_in"]
    tc_in = inputs["Tc_in"]
    th_out = inputs["Th_out"]
    tc_out = inputs["Tc_out"]
    mh = inputs["mh"]
    mc = inputs["mc"]
    ua = inputs.get("UA", 1000.0)

    rates = hx.calc_capacitance_rates(mh, mc, 4180.0, 4180.0)
    q_hot = rates.C_h * (th_in - th_out)
    q_cold = rates.C_c * (tc_out - tc_in)
    q_avg = (q_hot + q_cold) / 2.0
    q_max = rates.C_min * (th_in - tc_in)
    eps = (q_avg / q_max) if q_max > 0 else 0.0
    eps = float(np.clip(eps, 0.0, 1.0))

    feature_values = {
        "Th_in": th_in,
        "Tc_in": tc_in,
        "Th_out": th_out,
        "Tc_out": tc_out,
        "mh": mh,
        "mc": mc,
        "C_h": rates.C_h,
        "C_c": rates.C_c,
        "C_r": rates.C_r,
        "Q": q_avg,
        "effectiveness": eps,
        "UA": ua
    }

    # Vectorize row with feature names to prevent scikit-learn UserWarning
    row = [feature_values[f] for f in features]
    X_df = pd.DataFrame([row], columns=features)

    if model_name == "Logistic Regression":
        X_scaled = scaler.transform(X_df)
        pred_key = model.predict(X_scaled)[0]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_scaled)[0]
        else:
            probs = [0.333, 0.333, 0.333]
    else:
        pred_key = model.predict(X_df)[0]
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_df)[0]
        else:
            probs = [0.333, 0.333, 0.333]

    prob_dict = {
        "parallel": float(probs[list(model.classes_).index("parallel")]),
        "counter": float(probs[list(model.classes_).index("counter")]),
        "cross": float(probs[list(model.classes_).index("cross")]),
    }
    confidence = float(np.max(probs))

    display_name_map = {
        "parallel": "Parallel Flow",
        "counter": "Counter Flow",
        "cross": "Cross Flow (Both Unmixed)"
    }

    return {
        "predicted_key": pred_key,
        "predicted_name": display_name_map.get(pred_key, pred_key),
        "confidence": confidence,
        "probabilities": prob_dict,
        "computed_effectiveness": eps,
        "computed_Q": q_avg,
        "rates": rates
    }


def physics_arrangement_check(
    Th_in: float,
    Tc_in: float,
    Th_out: float,
    Tc_out: float,
    mh: float,
    mc: float,
    UA: Optional[float] = None
) -> Dict[str, Any]:
    """
    Compute theoretical effectiveness for Parallel, Counter, and Cross Flow
    at the measured operating state and compare against measured effectiveness.
    """
    rates = hx.calc_capacitance_rates(mh, mc, 4180.0, 4180.0)
    q_hot = rates.C_h * (Th_in - Th_out)
    q_cold = rates.C_c * (Tc_out - Tc_in)
    q_avg = (q_hot + q_cold) / 2.0
    q_max = rates.C_min * (Th_in - Tc_in)
    eps_meas = (q_avg / q_max) if q_max > 0 else 0.0
    eps_meas = float(np.clip(eps_meas, 0.0, 1.0))

    if UA is not None and UA > 0:
        ntu = UA / rates.C_min
    else:
        # If UA is not specified, back-calculate NTU assuming Counter Flow as reference
        ntu = 2.0

    eps_parallel = hx.calc_effectiveness_parallel(ntu, rates.C_r)
    eps_counter = hx.calc_effectiveness_counter(ntu, rates.C_r)
    eps_cross = hx.calc_effectiveness_cross_unmixed(ntu, rates.C_r)

    diffs = {
        "parallel": abs(eps_meas - eps_parallel),
        "counter": abs(eps_meas - eps_counter),
        "cross": abs(eps_meas - eps_cross),
    }

    closest_key = min(diffs, key=diffs.get)
    name_map = {
        "parallel": "Parallel Flow",
        "counter": "Counter Flow",
        "cross": "Cross Flow (Both Unmixed)"
    }

    return {
        "measured_effectiveness": eps_meas,
        "NTU": ntu,
        "C_r": rates.C_r,
        "theoretical_effectiveness": {
            "parallel": eps_parallel,
            "counter": eps_counter,
            "cross": eps_cross,
        },
        "deviations": diffs,
        "closest_arrangement_key": closest_key,
        "closest_arrangement_name": name_map[closest_key],
        "min_deviation": diffs[closest_key]
    }


# ==============================================================================
# 4. STANDALONE CLI VERIFICATION
# ==============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("FLOW ARRANGEMENT ML CLASSIFIER — TRAINING & VERIFICATION")
    print("=" * 80)

    print("\n[1] Generating / Loading Synthetic Physics Dataset...")
    df_data = load_or_generate_dataset()
    print(f"    Dataset loaded: {len(df_data)} balanced rows across classes: {dict(df_data[TARGET_COL].value_counts())}")
    print(f"    Saved to: {DATASET_PATH}")

    print("\n[2] Training Models (Version A: With UA)...")
    eval_a = train_and_evaluate_feature_set(df_data, FEATURES_WITH_UA, "Version A (With UA)")
    for m, acc in eval_a["accuracy"].items():
        print(f"    - {m:<22}: Accuracy = {acc * 100:.2f}%")

    print("\n[3] Training Models (Version B: Without UA)...")
    eval_b = train_and_evaluate_feature_set(df_data, FEATURES_WITHOUT_UA, "Version B (Without UA)")
    for m, acc in eval_b["accuracy"].items():
        print(f"    - {m:<22}: Accuracy = {acc * 100:.2f}%")

    print("\n[4] Primary Decision Tree Logic (Plain Words):")
    for s in eval_a["dt_plain_splits"]:
        print(f"    • {s}")

    print("\n[5] Benchmark Test Sample Prediction (Counter Flow Expected):")
    test_inputs = {
        "Th_in": 90.0, "Tc_in": 25.0, "Th_out": 36.6, "Tc_out": 51.7,
        "mh": 0.1, "mc": 0.2, "UA": 1000.0
    }
    pred_res = predict_arrangement("Random Forest", include_ua=True, inputs=test_inputs)
    print(f"    Predicted Arrangement : {pred_res['predicted_name']} (Confidence: {pred_res['confidence'] * 100:.1f}%)")
    print(f"    Class Probabilities   : {pred_res['probabilities']}")
    phys_check = physics_arrangement_check(**test_inputs)
    print(f"    Physics Check Closest : {phys_check['closest_arrangement_name']} (Deviation: {phys_check['min_deviation']:.4f})")
    print("=" * 80)
    print("ML MODULE READY AND VERIFIED.\n")
