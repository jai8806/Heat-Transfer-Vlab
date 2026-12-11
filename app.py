"""
Virtual Laboratory Module for Comparative Analysis of Parallel, Counter
and Cross Flow Heat Exchangers

Heat Transfer Lab (ME353IA) — Group No. 2
Department of Mechanical Engineering, R.V. College of Engineering (RVCE), Bengaluru

Architecture: Streamlit UI layer strictly decoupled from physics engine (heat_exchanger.py).
"""

import io
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import heat_exchanger as hx
import ml_classifier as mlc
import virtual_lab as vl

# ==============================================================================
# 1. PAGE CONFIGURATION & THEME STYLING
# ==============================================================================

st.set_page_config(
    page_title="Heat Exchanger Virtual Laboratory | RVCE ME353IA",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS adhering strictly to the required restrained palette:
# Deep Navy (#0B2545), Slate Grey (#4A5568 / #5F6F7E), White (#FFFFFF), Muted Teal (#177E89).
# Typography: Clean sans-serif, body text >= 16px, high contrast, zero emojis.
st.markdown(
    """
    <style>
    /* Global Typography & Spacing */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        color: #1A2530;
        font-size: 16px;
        line-height: 1.6;
    }

    /* Top Departmental Header */
    .dept-header {
        background-color: #0B2545;
        color: #FFFFFF;
        padding: 24px 28px;
        border-radius: 6px;
        margin-bottom: 24px;
        border-left: 6px solid #177E89;
    }
    .dept-header h1 {
        color: #FFFFFF !important;
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: -0.01em;
    }
    .dept-header h2 {
        color: #B0C4DE !important;
        font-size: 1.05rem;
        font-weight: 500;
        margin: 0 0 10px 0;
    }
    .dept-header p {
        color: #E2E8F0;
        font-size: 0.95rem;
        margin: 0;
    }

    /* Guided Workflow Step Tracker */
    .step-banner {
        background-color: #EDF2F7;
        border: 1px solid #CBD5E0;
        border-radius: 6px;
        padding: 12px 18px;
        margin-bottom: 22px;
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        justify-content: space-between;
        font-size: 0.9rem;
    }
    .step-item {
        color: #2D3748;
        font-weight: 600;
    }
    .step-num {
        background-color: #0B2545;
        color: #FFFFFF;
        padding: 2px 7px;
        border-radius: 4px;
        font-size: 0.8rem;
        margin-right: 6px;
    }

    /* Headline Metric Cards */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        margin-bottom: 16px;
        border-top: 4px solid #0B2545;
    }
    .metric-card-teal {
        border-top-color: #177E89;
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #5F6F7E;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.95rem;
        font-weight: 700;
        color: #0B2545;
        line-height: 1.2;
    }
    .metric-unit {
        font-size: 1.05rem;
        font-weight: 500;
        color: #5F6F7E;
        margin-left: 4px;
    }
    .metric-desc {
        font-size: 0.84rem;
        color: #4A5568;
        margin-top: 6px;
        border-top: 1px solid #EDF2F7;
        padding-top: 6px;
    }

    /* Arrangement Specific Cards & Badges */
    .badge-parallel {
        background-color: #EBF8FF;
        color: #1A5276;
        border: 1px solid #BEE3F8;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-counter {
        background-color: #F0FDF4;
        color: #1E8449;
        border: 1px solid #BBF7D0;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-cross {
        background-color: #FFF7ED;
        color: #D35400;
        border: 1px solid #FFEDD5;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    /* Table Styling */
    .stTable, table {
        font-size: 0.95rem !important;
        width: 100%;
    }
    thead th {
        background-color: #0B2545 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        padding: 10px 14px !important;
    }

    /* Callout & Warning Containers */
    .info-callout {
        background-color: #F8FAFC;
        border-left: 4px solid #177E89;
        padding: 14px 18px;
        border-radius: 0 4px 4px 0;
        margin: 16px 0;
        font-size: 0.92rem;
        color: #2D3748;
    }
    .warning-callout {
        background-color: #FFFBEB;
        border-left: 4px solid #D97706;
        padding: 14px 18px;
        border-radius: 0 4px 4px 0;
        margin: 16px 0;
        font-size: 0.92rem;
        color: #92400E;
    }
    .conclusion-box {
        background-color: #F0FDF4;
        border: 1px solid #86EFAC;
        border-left: 6px solid #1E8449;
        padding: 16px 20px;
        border-radius: 4px;
        margin-top: 20px;
        font-size: 0.96rem;
        color: #14532D;
    }

    /* Virtual lab hero */
    .lab-hero {
        background: linear-gradient(135deg, #0B2545 0%, #13315C 60%, #177E89 140%);
        color: #fff; border-radius: 10px; padding: 20px 24px; margin: 6px 0 14px 0;
        box-shadow: 0 8px 24px rgba(11,37,69,.18);
    }
    .lab-hero-k { font-size: .76rem; letter-spacing: .14em; text-transform: uppercase; color: #9fd6dc; font-weight: 700; }
    .lab-hero-t { font-size: 1.45rem; font-weight: 750; margin: 4px 0 8px 0; color: #fff; }
    .lab-hero-s { font-size: .93rem; color: #dbe6f0; max-width: 1100px; }
    .stTabs [data-baseweb="tab-list"] button:first-child p { font-weight: 800; color: #177E89; }

    /* Form Controls & Labels */
    .stSlider label, .stNumberInput label, .stSelectbox label {
        font-weight: 600;
        color: #1A2530;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. SESSION STATE MANAGEMENT & PRESETS
# ==============================================================================

PRESET_BENCHMARK = {
    "UA": 1000.0,
    "Th_in": 90.0,
    "mh": 0.100,
    "Tc_in": 25.0,
    "mc": 0.200,
    "cp_h": 4180.0,
    "cp_c": 4180.0,
    "arrangement": "Counter Flow",
}

PRESET_LAB_RIG = {
    "UA": 165.0,          # Typical concentric tube overall UA = U_theo * As (~500 W/m2K * 0.0399 m2)
    "Th_in": 68.0,
    "mh": 0.040,
    "Tc_in": 26.0,
    "mc": 0.070,
    "cp_h": 4180.0,
    "cp_c": 4180.0,
    "arrangement": "Counter Flow",
}

# Initialize defaults if not set
for key, val in PRESET_BENCHMARK.items():
    if key not in st.session_state:
        st.session_state[key] = val


def apply_preset(preset_dict: Dict[str, Any]) -> None:
    for k, v in preset_dict.items():
        st.session_state[k] = v


# ==============================================================================
# 3. SIDEBAR: GUIDED CONTROLS & LIVE INPUTS
# ==============================================================================

with st.sidebar:
    st.markdown("### Virtual Lab Controls")
    st.markdown("**Heat Transfer Lab (ME353IA) — Group No. 2**")
    st.markdown("---")

    # One-Click Presets
    st.markdown("**Step 1: Preset Configurations**")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("Benchmark Case", use_container_width=True, help="Load the 1000 W/K benchmark validation scenario"):
            apply_preset(PRESET_BENCHMARK)
            st.rerun()
    with col_p2:
        if st.button("Lab Rig Preset", use_container_width=True, help="Load RVCE 12.7 / 25 / 1000 mm tube-in-tube operating parameters"):
            apply_preset(PRESET_LAB_RIG)
            st.rerun()

    st.markdown("---")
    st.markdown("**Step 2: Arrangement Selection**")
    arrangement_choice = st.selectbox(
        "Primary Flow Arrangement",
        options=["Parallel Flow", "Counter Flow", "Cross Flow (Both Unmixed)"],
        key="arrangement",
        help="Select arrangement to explore in the Simulator, Profiles, and NTU curve tabs."
    )

    arr_internal_map = {
        "Parallel Flow": "parallel",
        "Counter Flow": "counter",
        "Cross Flow (Both Unmixed)": "cross",
    }
    selected_arr_key = arr_internal_map[arrangement_choice]

    st.markdown("---")
    st.markdown("**Step 3: Operating Conditions**")

    # Overall UA
    ua_val = st.slider(
        "Overall Thermal Conductance UA [W/K]",
        min_value=50.0,
        max_value=3000.0,
        step=25.0,
        key="UA",
        help="Product of overall heat transfer coefficient U and effective heat transfer area As (UA = U * As)."
    )

    # Hot Stream Inputs
    st.markdown("**Hot Fluid Stream (Water)**")
    th_in_val = st.slider(
        "Hot Fluid Inlet Temperature Th,in [°C]",
        min_value=35.0,
        max_value=120.0,
        step=0.5,
        key="Th_in"
    )
    mh_val = st.slider(
        "Hot Fluid Mass Flow Rate mh [kg/s]",
        min_value=0.010,
        max_value=0.600,
        step=0.005,
        format="%.3f",
        key="mh"
    )

    # Cold Stream Inputs
    st.markdown("**Cold Fluid Stream (Water)**")
    tc_in_val = st.slider(
        "Cold Fluid Inlet Temperature Tc,in [°C]",
        min_value=5.0,
        max_value=60.0,
        step=0.5,
        key="Tc_in"
    )
    mc_val = st.slider(
        "Cold Fluid Mass Flow Rate mc [kg/s]",
        min_value=0.010,
        max_value=0.600,
        step=0.005,
        format="%.3f",
        key="mc"
    )

    # Specific Heats (Collapsible)
    with st.expander("Fluid Specific Heat Capacities"):
        cp_h_val = st.number_input(
            "Hot Fluid cp,h [J/kg·K]",
            min_value=1000.0,
            max_value=6000.0,
            step=10.0,
            key="cp_h"
        )
        cp_c_val = st.number_input(
            "Cold Fluid cp,c [J/kg·K]",
            min_value=1000.0,
            max_value=6000.0,
            step=10.0,
            key="cp_c"
        )

    st.markdown("---")
    st.markdown("**Data Export**")
    st.caption("Generate a multi-point parameter sweep across UA from 200 to 2000 W/K at current inlet states.")

    # Function to generate synthetic sweep CSV
    def generate_sweep_csv() -> bytes:
        sweep_ua = np.linspace(200.0, 2000.0, 19)
        records = []
        for u in sweep_ua:
            res_all = hx.solve_all_arrangements(
                Th_in=th_in_val,
                Tc_in=tc_in_val,
                mh=mh_val,
                mc=mc_val,
                UA=u,
                cp_h=cp_h_val,
                cp_c=cp_c_val
            )
            for arr_k, s in res_all.items():
                records.append({
                    "Arrangement": s.arrangement_name,
                    "UA_W_per_K": round(u, 1),
                    "Th_in_C": round(s.Th_in, 2),
                    "Tc_in_C": round(s.Tc_in, 2),
                    "mh_kg_per_s": round(s.mh, 3),
                    "mc_kg_per_s": round(s.mc, 3),
                    "NTU": round(s.NTU, 3),
                    "Effectiveness": round(s.effectiveness, 4),
                    "Q_HeatRate_W": round(s.Q, 1),
                    "Th_out_C": round(s.Th_out, 2),
                    "Tc_out_C": round(s.Tc_out, 2),
                    "LMTD_C": round(s.LMTD, 2) if s.LMTD is not None else "N/A (Empirical F Chart)"
                })
        df_sweep = pd.DataFrame(records)
        return df_sweep.to_csv(index=False).encode("utf-8")

    csv_bytes = generate_sweep_csv()
    st.download_button(
        label="Download Sweep as CSV",
        data=csv_bytes,
        file_name="heat_exchanger_synthetic_sweep.csv",
        mime="text/csv",
        use_container_width=True,
        help="Self-generated synthetic sweep computed directly from effectiveness-NTU governing equations."
    )
    st.caption("Note: Self-generated synthetic sweep from analytical equations, not experimental readings.")


# ==============================================================================
# 4. MAIN BANNER & INPUT SANITY CHECKS
# ==============================================================================

st.markdown(
    """
    <div class="dept-header">
        <h1>RVCE Heat Transfer Virtual Laboratory</h1>
        <h2>Department of Mechanical Engineering | Heat Transfer Lab (ME353IA) — Group No. 2</h2>
        <p>Comparative Thermal Analysis of Parallel, Counter and Cross Flow Heat Exchangers</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Workflow Indicator
st.markdown(
    """
    <div class="step-banner">
        <span class="step-item"><span class="step-num">STEP 1</span>Adjust Parameters in Sidebar</span>
        <span class="step-item"><span class="step-num">STEP 2</span>Select Arrangement</span>
        <span class="step-item"><span class="step-num">STEP 3</span>Inspect Analytical Metrics</span>
        <span class="step-item"><span class="step-num">STEP 4</span>Evaluate 3-Way Comparison</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Input Validation / Guardrails
has_input_error = False
if th_in_val <= tc_in_val:
    st.markdown(
        f"""
        <div class="warning-callout">
            <strong>Input Error — Unphysical Temperature Gradient:</strong><br>
            Hot fluid inlet temperature (Th,in = {th_in_val:.1f} °C) must be strictly greater than cold fluid
            inlet temperature (Tc,in = {tc_in_val:.1f} °C). The Second Law of Thermodynamics dictates that net
            spontaneous heat transfer occurs exclusively from higher to lower thermal potentials.
            Please adjust Th,in or Tc,in in the sidebar.
        </div>
        """,
        unsafe_allow_html=True,
    )
    has_input_error = True

if has_input_error:
    st.stop()


# ==============================================================================
# 5. EXECUTE CORE PHYSICS SIMULATIONS
# ==============================================================================

# Simulation for selected arrangement
sim_selected = hx.solve_heat_exchanger(
    Th_in=th_in_val,
    Tc_in=tc_in_val,
    mh=mh_val,
    mc=mc_val,
    UA=ua_val,
    cp_h=cp_h_val,
    cp_c=cp_c_val,
    arrangement=selected_arr_key
)

# Simulation for all three arrangements (for comparative tabs)
sim_all = hx.solve_all_arrangements(
    Th_in=th_in_val,
    Tc_in=tc_in_val,
    mh=mh_val,
    mc=mc_val,
    UA=ua_val,
    cp_h=cp_h_val,
    cp_c=cp_c_val
)


# ==============================================================================
# 6. TABBED INTERFACE (8 COMPREHENSIVE SECTIONS)
# ==============================================================================

tabs_all = st.tabs([
    "Virtual Lab Experiment",
    "1. Simulator",
    "2. Comparison",
    "3. Temperature Profiles",
    "4. Effectiveness vs NTU",
    "5. Lab Rig Mode",
    "6. Validation",
    "7. Theory & Equations",
    "8. Flow arrangement classifier",
    "9. About & References"
])


tabs = tabs_all[1:]

# ------------------------------------------------------------------------------
# TAB 0: VIRTUAL LAB EXPERIMENT (interactive replica of the RVCE bench)
# ------------------------------------------------------------------------------
with tabs_all[0]:
    vl.render_virtual_lab_tab()

# ------------------------------------------------------------------------------
# TAB 1: SIMULATOR (SINGLE ARRANGEMENT COMPLETE VIEW)
# ------------------------------------------------------------------------------
with tabs[0]:
    st.subheader(f"Analytical Thermal Performance: {sim_selected.arrangement_name}")
    st.caption("Direct analytical solution via the Number of Transfer Units (effectiveness-NTU) and LMTD methods.")

    # 4 Headline Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card metric-card-teal">
                <div class="metric-label">Effectiveness (ε)</div>
                <div class="metric-value">{sim_selected.effectiveness:.3f}</div>
                <div class="metric-desc">Ratio of actual heat transfer to maximum possible thermodynamic limit (Q / Qmax).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Actual Heat Duty (Q)</div>
                <div class="metric-value">{sim_selected.Q / 1000.0:.2f}<span class="metric-unit">kW</span></div>
                <div class="metric-desc">Net thermal energy transfer rate exchanged between fluid streams ({sim_selected.Q:.1f} W).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Hot Fluid Outlet (Th,out)</div>
                <div class="metric-value">{sim_selected.Th_out:.1f}<span class="metric-unit">°C</span></div>
                <div class="metric-desc">Temperature of hot stream leaving heat exchanger (temperature drop: {sim_selected.Th_in - sim_selected.Th_out:.1f} °C).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Cold Fluid Outlet (Tc,out)</div>
                <div class="metric-value">{sim_selected.Tc_out:.1f}<span class="metric-unit">°C</span></div>
                <div class="metric-desc">Temperature of cold stream leaving heat exchanger (temperature rise: {sim_selected.Tc_out - sim_selected.Tc_in:.1f} °C).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Detailed Analytical Parameters Table
    st.markdown("#### Comprehensive Thermodynamic Parameters")
    col_t1, col_t2 = st.columns([3, 2])

    with col_t1:
        lmtd_display = f"{sim_selected.LMTD:.2f} °C" if sim_selected.LMTD is not None else "N/A (Chart Lookup)"
        param_data = {
            "Parameter Symbol": [
                "C_h", "C_c", "C_min", "C_max", "C_r", "NTU", "Q_max", "LMTD"
            ],
            "Description": [
                "Hot Fluid Heat Capacity Rate",
                "Cold Fluid Heat Capacity Rate",
                "Minimum Heat Capacity Rate (Cmin)",
                "Maximum Heat Capacity Rate (Cmax)",
                "Heat Capacity Ratio (Cmin / Cmax)",
                "Number of Transfer Units (UA / Cmin)",
                "Maximum Possible Heat Transfer Rate",
                "Log Mean Temperature Difference"
            ],
            "Value": [
                f"{sim_selected.C_h:.1f}",
                f"{sim_selected.C_c:.1f}",
                f"{sim_selected.C_min:.1f}",
                f"{sim_selected.C_max:.1f}",
                f"{sim_selected.C_r:.3f}",
                f"{sim_selected.NTU:.3f}",
                f"{sim_selected.Q_max:.1f}",
                lmtd_display
            ],
            "SI Units": [
                "W/K", "W/K", "W/K", "W/K", "—", "—", "W", "°C"
            ]
        }
        st.table(pd.DataFrame(param_data))

    with col_t2:
        st.markdown("#### Energy Balance & Fluid State")
        st.markdown(
            f"""
            <div class="info-callout">
                <strong>First Law Conservation Verification:</strong><br>
                • Heat given up by hot fluid: <code>Q_h = C_h × (Th,in - Th,out) = {sim_selected.C_h * (sim_selected.Th_in - sim_selected.Th_out):.1f} W</code><br>
                • Heat absorbed by cold fluid: <code>Q_c = C_c × (Tc,out - Tc,in) = {sim_selected.C_c * (sim_selected.Tc_out - sim_selected.Tc_in):.1f} W</code><br>
                • Energy conservation discrepancy: <code>0.00 W (Strict Analytical Identity)</code><br><br>
                <strong>Capacity Rate Identity:</strong><br>
                • Minimum capacity fluid: <strong>{'Hot Stream' if sim_selected.C_h <= sim_selected.C_c else 'Cold Stream'}</strong><br>
                • Maximum achievable temperature range occurs in the minimum capacity fluid.
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("#### LMTD Evaluation Note")
        st.info(sim_selected.LMTD_note)


# ------------------------------------------------------------------------------
# TAB 2: COMPARISON (PARALLEL vs COUNTER vs CROSS FLOW)
# ------------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Comparative Analysis: All Three Arrangements at Identical Inputs")
    st.caption("Comparison under identical fluid mass flow rates, temperatures, and overall UA.")

    # Side-by-side Comparative Table
    comp_records = []
    for arr_name, key in [
        ("Parallel Flow", "parallel"),
        ("Counter Flow", "counter"),
        ("Cross Flow (Both Unmixed)", "cross")
    ]:
        res = sim_all[key]
        lmtd_str = f"{res.LMTD:.2f}" if res.LMTD is not None else "N/A"
        comp_records.append({
            "Flow Arrangement": arr_name,
            "Effectiveness ε [-]": f"{res.effectiveness:.3f}",
            "Heat Rate Q [W]": f"{res.Q:.1f}",
            "Hot Out Th,out [°C]": f"{res.Th_out:.1f}",
            "Cold Out Tc,out [°C]": f"{res.Tc_out:.1f}",
            "Hot Drop ΔTh [°C]": f"{res.Th_in - res.Th_out:.1f}",
            "Cold Rise ΔTc [°C]": f"{res.Tc_out - res.Tc_in:.1f}",
            "LMTD [°C]": lmtd_str,
        })
    st.table(pd.DataFrame(comp_records))

    # Matplotlib High-Contrast Publication Charts (Side-by-side)
    # Visual rules: parallel = Blue (#1A5276), counter = Green (#1E8449), cross = Orange (#D35400)
    arr_labels = ["Parallel Flow", "Counter Flow", "Cross Flow\n(Both Unmixed)"]
    q_vals = [sim_all["parallel"].Q, sim_all["counter"].Q, sim_all["cross"].Q]
    eps_vals = [sim_all["parallel"].effectiveness, sim_all["counter"].effectiveness, sim_all["cross"].effectiveness]
    colors = ["#1A5276", "#1E8449", "#D35400"]

    fig_comp, (ax_q, ax_eps) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=130)

    # Heat Rate Bar Chart
    bars_q = ax_q.bar(arr_labels, q_vals, color=colors, width=0.55, edgecolor="#2D3748", linewidth=1.0)
    ax_q.set_title("Heat Transfer Rate Q [W]", fontsize=13, fontweight="bold", pad=12, color="#0B2545")
    ax_q.set_ylabel("Heat Transfer Rate [W]", fontsize=11, fontweight="bold")
    ax_q.set_ylim(0, max(q_vals) * 1.18)
    ax_q.grid(axis="y", linestyle="--", alpha=0.4)
    ax_q.tick_params(axis="both", labelsize=10)
    for bar in bars_q:
        yval = bar.get_height()
        ax_q.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + max(q_vals) * 0.02,
            f"{yval:.1f} W",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1A2530"
        )

    # Effectiveness Bar Chart
    bars_eps = ax_eps.bar(arr_labels, eps_vals, color=colors, width=0.55, edgecolor="#2D3748", linewidth=1.0)
    ax_eps.set_title("Heat Exchanger Effectiveness ε [-]", fontsize=13, fontweight="bold", pad=12, color="#0B2545")
    ax_eps.set_ylabel("Effectiveness [-]", fontsize=11, fontweight="bold")
    ax_eps.set_ylim(0, min(1.0, max(eps_vals) * 1.25))
    ax_eps.grid(axis="y", linestyle="--", alpha=0.4)
    ax_eps.tick_params(axis="both", labelsize=10)
    for bar in bars_eps:
        yval = bar.get_height()
        ax_eps.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.02,
            f"{yval:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1A2530"
        )

    fig_comp.tight_layout()
    st.pyplot(fig_comp)
    plt.close(fig_comp)

    # Plain-language Engineering Winner Explanation
    q_dict = {"Parallel Flow": sim_all["parallel"].Q, "Counter Flow": sim_all["counter"].Q, "Cross Flow": sim_all["cross"].Q}
    winning_arr = max(q_dict, key=q_dict.get)
    winning_q = q_dict[winning_arr]
    winning_eps = sim_all["counter"].effectiveness if winning_arr == "Counter Flow" else (sim_all["parallel"].effectiveness if winning_arr == "Parallel Flow" else sim_all["cross"].effectiveness)

    st.markdown(
        f"""
        <div class="conclusion-box">
            <strong>Thermodynamic Conclusion:</strong> {winning_arr} achieves the highest thermal duty ({winning_q:.1f} W)
            and effectiveness ({winning_eps:.3f}) at the current operating inputs because the local temperature difference
            between the hot and cold fluid streams remains substantially more uniform along the entire heat transfer surface,
            minimizing entropy generation and permitting the cold fluid outlet to exceed the hot fluid outlet temperature.
        </div>
        """,
        unsafe_allow_html=True
    )


# ------------------------------------------------------------------------------
# TAB 3: TEMPERATURE PROFILES (T vs CUMULATIVE HEAT DUTY)
# ------------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Temperature Profiles: Temperature vs Cumulative Heat Transferred")
    st.caption(
        "Profiles plot fluid local temperatures as cumulative heat transfer q progresses from 0 to total duty Q. "
        "At constant specific heat, the local temperature gradient varies linearly with heat exchanged: "
        "Th(q) = Th,in - q/Ch and Tc(q) depends on flow orientation."
    )

    prof_arr = st.radio(
        "Select Arrangement for Detailed Temperature Profile View:",
        options=["Parallel Flow", "Counter Flow", "Cross Flow (Both Unmixed)"],
        horizontal=True,
        index=["Parallel Flow", "Counter Flow", "Cross Flow (Both Unmixed)"].index(st.session_state["arrangement"])
    )
    prof_key = arr_internal_map[prof_arr]
    curr_sim = sim_all[prof_key]

    prof_data = hx.generate_temperature_profiles(curr_sim, num_points=120)
    q_kw = prof_data["q"] / 1000.0

    fig_prof, ax_p = plt.subplots(figsize=(9, 4.8), dpi=130)

    # Plot Hot and Cold Fluid Streams
    ax_p.plot(q_kw, prof_data["Th"], color="#B91C1C", linewidth=2.5, label=f"Hot Stream Th (Inlet: {curr_sim.Th_in:.1f}°C → Exit: {curr_sim.Th_out:.1f}°C)")
    ax_p.plot(q_kw, prof_data["Tc"], color="#1D4ED8", linewidth=2.5, label=f"Cold Stream Tc (Exit: {curr_sim.Tc_out:.1f}°C ← Inlet: {curr_sim.Tc_in:.1f}°C)" if prof_key == "counter" else f"Cold Stream Tc (Inlet: {curr_sim.Tc_in:.1f}°C → Exit: {curr_sim.Tc_out:.1f}°C)")

    # Fill area between curves to highlight local temperature difference
    ax_p.fill_between(q_kw, prof_data["Tc"], prof_data["Th"], color="#94A3B8", alpha=0.18, label="Local Driving Difference ΔT")

    # Annotate Terminal Differences
    if prof_key == "parallel":
        dt1 = curr_sim.Th_in - curr_sim.Tc_in
        dt2 = curr_sim.Th_out - curr_sim.Tc_out
        ax_p.annotate(f"Inlet ΔT1 = {dt1:.1f}°C", xy=(0, (curr_sim.Th_in + curr_sim.Tc_in) / 2), xytext=(q_kw[-1] * 0.05, (curr_sim.Th_in + curr_sim.Tc_in) / 2),
                     arrowprops=dict(facecolor="#1A2530", arrowstyle="->", lw=1), fontsize=9, fontweight="bold")
        ax_p.annotate(f"Exit ΔT2 = {dt2:.1f}°C", xy=(q_kw[-1], (curr_sim.Th_out + curr_sim.Tc_out) / 2), xytext=(q_kw[-1] * 0.75, (curr_sim.Th_out + curr_sim.Tc_out) / 2),
                     arrowprops=dict(facecolor="#1A2530", arrowstyle="->", lw=1), fontsize=9, fontweight="bold")
    elif prof_key == "counter":
        dt1 = curr_sim.Th_in - curr_sim.Tc_out
        dt2 = curr_sim.Th_out - curr_sim.Tc_in
        ax_p.annotate(f"Hot End ΔT1 = {dt1:.1f}°C", xy=(0, (curr_sim.Th_in + curr_sim.Tc_out) / 2), xytext=(q_kw[-1] * 0.05, (curr_sim.Th_in + curr_sim.Tc_out) / 2),
                     arrowprops=dict(facecolor="#1A2530", arrowstyle="->", lw=1), fontsize=9, fontweight="bold")
        ax_p.annotate(f"Cold End ΔT2 = {dt2:.1f}°C", xy=(q_kw[-1], (curr_sim.Th_out + curr_sim.Tc_in) / 2), xytext=(q_kw[-1] * 0.72, (curr_sim.Th_out + curr_sim.Tc_in) / 2),
                     arrowprops=dict(facecolor="#1A2530", arrowstyle="->", lw=1), fontsize=9, fontweight="bold")

    ax_p.set_title(f"Temperature Profile — {prof_arr} (Total Duty Q = {curr_sim.Q / 1000.0:.2f} kW)", fontsize=13, fontweight="bold", pad=12, color="#0B2545")
    ax_p.set_xlabel("Cumulative Heat Transferred q [kW]", fontsize=11, fontweight="bold")
    ax_p.set_ylabel("Stream Temperature [°C]", fontsize=11, fontweight="bold")
    ax_p.grid(True, linestyle="--", alpha=0.5)
    ax_p.legend(loc="upper right", frameon=True, fontsize=9)
    fig_prof.tight_layout()

    st.pyplot(fig_prof)
    plt.close(fig_prof)

    # Temperature Cross Note for Counter Flow
    if prof_key == "counter" and curr_sim.Tc_out > curr_sim.Th_out:
        st.markdown(
            f"""
            <div class="info-callout">
                <strong>Temperature Crossover Observed (Counter Flow Advantage):</strong><br>
                Notice that the cold fluid outlet temperature (<code>Tc,out = {curr_sim.Tc_out:.1f} °C</code>)
                exceeds the hot fluid outlet temperature (<code>Th,out = {curr_sim.Th_out:.1f} °C</code>).
                This thermodynamic phenomenon is strictly impossible in parallel flow (where Tc,out can never
                exceed Th,out) and illustrates why counter-current heat exchange achieves superior thermal recovery.
            </div>
            """,
            unsafe_allow_html=True
        )


# ------------------------------------------------------------------------------
# TAB 4: EFFECTIVENESS vs NTU CURVES
# ------------------------------------------------------------------------------
with tabs[3]:
    st.subheader(f"Effectiveness vs NTU Sweep: {sim_selected.arrangement_name}")
    st.caption("Parametric curves sweeping NTU from 0 to 5 for capacity ratios Cr = 0.0, 0.25, 0.50, 0.75, and 1.00.")

    ntu_sweep_res = hx.generate_ntu_effectiveness_curves(
        arrangement=selected_arr_key,
        cr_values=[0.0, 0.25, 0.50, 0.75, 1.00],
        ntu_max=5.0
    )

    fig_ntu, ax_n = plt.subplots(figsize=(9, 4.8), dpi=130)
    ntu_vals = ntu_sweep_res["ntu"]
    curve_colors = ["#0B2545", "#1A5276", "#177E89", "#D97706", "#B91C1C"]

    for (cr_val, eps_arr), c in zip(ntu_sweep_res["curves"].items(), curve_colors):
        ax_n.plot(ntu_vals, eps_arr, label=f"Cr = {cr_val:.2f}", color=c, linewidth=2.0)

    # Highlight current operating point
    ax_n.scatter(
        [sim_selected.NTU],
        [sim_selected.effectiveness],
        color="#DC2626",
        s=100,
        zorder=5,
        edgecolor="#FFFFFF",
        linewidth=1.8,
        label=f"Current Operating Point (NTU={sim_selected.NTU:.2f}, ε={sim_selected.effectiveness:.3f})"
    )
    ax_n.axvline(x=sim_selected.NTU, color="#DC2626", linestyle=":", alpha=0.5)
    ax_n.axhline(y=sim_selected.effectiveness, color="#DC2626", linestyle=":", alpha=0.5)

    ax_n.set_title(f"Effectiveness ε vs NTU — {sim_selected.arrangement_name}", fontsize=13, fontweight="bold", pad=12, color="#0B2545")
    ax_n.set_xlabel("Number of Transfer Units NTU = UA / Cmin [-]", fontsize=11, fontweight="bold")
    ax_n.set_ylabel("Effectiveness ε [-]", fontsize=11, fontweight="bold")
    ax_n.set_xlim(0, 5.0)
    ax_n.set_ylim(0, 1.02)
    ax_n.grid(True, linestyle="--", alpha=0.5)
    ax_n.legend(loc="lower right", frameon=True, fontsize=9)
    fig_ntu.tight_layout()

    st.pyplot(fig_ntu)
    plt.close(fig_ntu)

    st.markdown(
        """
        <div class="info-callout">
            <strong>Key Physical Insights from ε-NTU Curves:</strong><br>
            • As <code>Cr → 0</code> (e.g. boilers, condensers, or massive storage streams), all flow arrangements converge to identical effectiveness: <code>ε = 1 - exp(-NTU)</code>.<br>
            • For parallel flow, the asymptotic limit as <code>NTU → ∞</code> is bounded at <code>ε_max = 1 / (1 + Cr)</code> (at Cr = 1, ε cannot exceed 50%).<br>
            • For counter flow, effectiveness approaches <code>100%</code> as <code>NTU → ∞</code> for any <code>Cr < 1</code>, and <code>ε = NTU / (1 + NTU)</code> for <code>Cr = 1</code>.
        </div>
        """,
        unsafe_allow_html=True
    )


# ------------------------------------------------------------------------------
# TAB 5: LAB RIG MODE (MIRRORING RVCE HT LAB MANUAL EXP 8 & 9)
# ------------------------------------------------------------------------------
with tabs[4]:
    st.subheader("RVCE Concentric Tube Rig Mode (Experiments 8 & 9)")
    st.caption(
        "Mirrors the calculation steps prescribed in the RVCE Heat Transfer Laboratory Manual (ME353IA): "
        "Experiment 8 (Parallel Flow) and Experiment 9 (Counter Flow) on the 12.7 / 25 / 1000 mm tube-in-tube test rig."
    )

    st.markdown(
        """
        <div class="info-callout">
            <strong>Physical Rig Specification & Boundary:</strong><br>
            • <strong>Rig Geometry:</strong> Inner tube inner diameter = 12.7 mm, outer tube inner diameter = 25.0 mm, active length = 1000 mm (Inside surface area As = 0.0399 m²).<br>
            • <strong>Scope Clarification:</strong> The RVCE physical laboratory possesses test rigs for <strong>Parallel Flow (Exp 8)</strong> and <strong>Counter Flow (Exp 9)</strong> only.
            Cross flow is an analytical simulation model and is not part of the physical rig hardware.
        </div>
        """,
        unsafe_allow_html=True
    )

    # Rig Preset Buttons
    col_rb1, col_rb2, col_rb3 = st.columns([1.5, 1.5, 3])
    with col_rb1:
        load_sample = st.button("Load Sample Lab Readings", help="Fill realistic observation data from a typical RVCE lab trial.")
    with col_rb2:
        clear_rig = st.button("Reset to Blank Table", help="Clear observation table to enter your own laboratory trial values.")

    if "rig_loaded" not in st.session_state:
        st.session_state["rig_loaded"] = True

    if load_sample:
        st.session_state["rig_loaded"] = True
    elif clear_rig:
        st.session_state["rig_loaded"] = False

    # Default sample data vs blank
    if st.session_state["rig_loaded"]:
        default_arr = "Counter Flow (Exp 9)"
        def_th_in, def_th_out = 65.0, 48.0
        def_tc_in, def_tc_out = 27.0, 36.5
        def_mh, def_mc = 0.040, 0.065
    else:
        default_arr = "Parallel Flow (Exp 8)"
        def_th_in, def_th_out = 60.0, 50.0
        def_tc_in, def_tc_out = 25.0, 30.0
        def_mh, def_mc = 0.030, 0.050

    st.markdown("#### 1. Laboratory Observations Table")
    c_r1, c_r2, c_r3 = st.columns(3)
    with c_r1:
        rig_arrangement = st.selectbox(
            "Experiment Type",
            options=["Parallel Flow (Exp 8)", "Counter Flow (Exp 9)"],
            index=0 if "Parallel" in default_arr else 1
        )
        rig_arr_key = "parallel" if "Parallel" in rig_arrangement else "counter"
    with c_r2:
        rig_mh = st.number_input("Hot Fluid Mass Flow mh [kg/s]", value=def_mh, step=0.005, format="%.4f")
        rig_mc = st.number_input("Cold Fluid Mass Flow mc [kg/s]", value=def_mc, step=0.005, format="%.4f")
    with c_r3:
        rig_th_in = st.number_input("Hot Water Inlet Th,in [°C]", value=def_th_in, step=0.5)
        rig_th_out = st.number_input("Hot Water Outlet Th,out [°C]", value=def_th_out, step=0.5)
        rig_tc_in = st.number_input("Cold Water Inlet Tc,in [°C]", value=def_tc_in, step=0.5)
        rig_tc_out = st.number_input("Cold Water Outlet Tc,out [°C]", value=def_tc_out, step=0.5)

    # Thermo-physical properties (Editable, from data handbook)
    st.markdown("#### 2. Fluid Thermo-Physical Properties (from Heat Transfer Data Handbook)")
    st.caption("Values must be evaluated at bulk mean temperatures and edited here by the user (no hardcoded invented values).")

    with st.expander("Edit Water Properties at Bulk Mean Temperatures", expanded=False):
        cp1, cp2 = st.columns(2)
        with cp1:
            st.markdown("**Hot Fluid Properties (Inner Copper Tube)**")
            r_rho_h = st.number_input("Density ρ_h [kg/m³]", value=985.0, step=1.0)
            r_mu_h = st.number_input("Dynamic Viscosity μ_h [N·s/m²]", value=0.00050, step=0.00005, format="%.6f")
            r_pr_h = st.number_input("Prandtl Number Pr_h [-]", value=3.4, step=0.1)
            r_cp_h = st.number_input("Specific Heat cp_h [J/kg·K]", value=4184.0, step=5.0)
            r_k_h = st.number_input("Thermal Conductivity k_h [W/m·K]", value=0.650, step=0.01, format="%.3f")
        with cp2:
            st.markdown("**Cold Fluid Properties (Annular Space)**")
            r_rho_c = st.number_input("Density ρ_c [kg/m³]", value=996.0, step=1.0)
            r_mu_c = st.number_input("Dynamic Viscosity μ_c [N·s/m²]", value=0.00080, step=0.00005, format="%.6f")
            r_pr_c = st.number_input("Prandtl Number Pr_c [-]", value=5.6, step=0.1)
            r_cp_c = st.number_input("Specific Heat cp_c [J/kg·K]", value=4180.0, step=5.0)
            r_k_c = st.number_input("Thermal Conductivity k_c [W/m·K]", value=0.615, step=0.01, format="%.3f")

    # Perform Rig Calculation
    try:
        rig_res = hx.calc_lab_rig_analysis(
            Th_in=rig_th_in,
            Th_out=rig_th_out,
            Tc_in=rig_tc_in,
            Tc_out=rig_tc_out,
            mh=rig_mh,
            mc=rig_mc,
            arrangement=rig_arr_key,
            d_inner=0.0127,
            d_outer=0.0250,
            length=1.000,
            rho_h=r_rho_h,
            mu_h=r_mu_h,
            pr_h=r_pr_h,
            cp_h=r_cp_h,
            k_h=r_k_h,
            rho_c=r_rho_c,
            mu_c=r_mu_c,
            pr_c=r_pr_c,
            cp_c=r_cp_c,
            k_c=r_k_c
        )

        st.markdown("#### 3. Step-by-Step Lab Manual Results")

        # Row 1: Temperatures & Duties
        rm1, rm2, rm3, rm4 = st.columns(4)
        with rm1:
            st.metric("Bulk Mean Th,bm", f"{rig_res.T_bm_h:.2f} °C")
            st.caption("(Th,in + Th,out) / 2")
        with rm2:
            st.metric("Bulk Mean Tc,bm", f"{rig_res.T_bm_c:.2f} °C")
            st.caption("(Tc,in + Tc,out) / 2")
        with rm3:
            st.metric("Heat Lost Qh", f"{rig_res.Q_h:.1f} W")
            st.caption("mh × cp,h × ΔTh")
        with rm4:
            st.metric("Heat Gained Qc", f"{rig_res.Q_c:.1f} W")
            st.caption("mc × cp,c × ΔTc")

        # Row 2: Average Q, Effectiveness, LMTD
        rm5, rm6, rm7, rm8 = st.columns(4)
        with rm5:
            st.metric("Mean Heat Duty Qavg", f"{rig_res.Q_avg:.1f} W")
            st.caption("(Qh + Qc) / 2")
        with rm6:
            st.metric("Rig Effectiveness ε", f"{rig_res.effectiveness:.3f}")
            st.caption("Qavg / (Cmin × (Th,in - Tc,in))")
        with rm7:
            st.metric("LMTD", f"{rig_res.LMTD:.2f} °C")
            st.caption("Log mean temperature difference")
        with rm8:
            st.metric("Experimental U_exp", f"{rig_res.U_exp:.1f} W/m²·K")
            st.caption("Qavg / (As × LMTD)")

        # Row 3: Hydrodynamics, Nusselt & Theoretical Coefficients
        st.markdown("#### 4. Hydrodynamic & Boundary Layer Correlations")
        col_h1, col_h2 = st.columns(2)

        with col_h1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Inner Tube (Hot Water — Cooling)</div>
                    <div style="font-size: 1.1rem; font-weight: 600; color: #0B2545;">
                        • Reynolds Number Re_i: <strong>{rig_res.Re_i:.0f}</strong> ({rig_res.flow_regime_i})<br>
                        • Nusselt Number Nu_i: <strong>{rig_res.Nu_i:.2f}</strong><br>
                        • Convective Coefficient h_i: <strong>{rig_res.h_i:.1f} W/m²·K</strong>
                    </div>
                    <div class="metric-desc">
                        Correlation: {'Dittus-Boelter Nu = 0.023 × Re^0.8 × Pr^0.3 (n=0.3 for cooling)' if rig_res.flow_regime_i == 'Turbulent' else 'Laminar fully developed Nu = 3.66'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_h2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Annular Space (Cold Water — Heating)</div>
                    <div style="font-size: 1.1rem; font-weight: 600; color: #0B2545;">
                        • Reynolds Number Re_o: <strong>{rig_res.Re_o:.0f}</strong> ({rig_res.flow_regime_o})<br>
                        • Nusselt Number Nu_o: <strong>{rig_res.Nu_o:.2f}</strong><br>
                        • Convective Coefficient h_o: <strong>{rig_res.h_o:.1f} W/m²·K</strong>
                    </div>
                    <div class="metric-desc">
                        Correlation: {'Dittus-Boelter Nu = 0.023 × Re^0.8 × Pr^0.4 (n=0.4 for heating)' if rig_res.flow_regime_o == 'Turbulent' else 'Laminar fully developed Nu = 3.66'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Row 4: Final Comparison between Experimental and Theoretical Values
        st.markdown("#### 5. Experimental vs Theoretical Validation on Lab Rig")
        val_rig_col1, val_rig_col2, val_rig_col3 = st.columns(3)
        with val_rig_col1:
            st.metric("Theoretical U_theo", f"{rig_res.U_theo:.1f} W/m²·K", help="1/U = 1/hi + 1/ho")
        with val_rig_col2:
            st.metric("Theoretical Q_theo", f"{rig_res.Q_theo:.1f} W", help="Q_theo = U_theo * As * LMTD")
        with val_rig_col3:
            st.metric("Deviation (U_exp vs U_theo)", f"{rig_res.dev_U_pct:+.1f} %")

    except ValueError as ve:
        st.markdown(
            f"""
            <div class="warning-callout">
                <strong>Observation Error:</strong> {ve}<br>
                Please verify that temperature differences are positive and hot fluid inlet is strictly higher than cold fluid inlet.
            </div>
            """,
            unsafe_allow_html=True
        )


# ------------------------------------------------------------------------------
# TAB 6: VALIDATION (PRESCRIBED BENCHMARK BENCH)
# ------------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Benchmark Verification & Accuracy Audit")
    st.caption("Verification against the prescribed benchmark case. Acceptance criterion: Deviation <= 1.50%.")

    val_res = hx.run_benchmark_validation(max_dev_pct=1.5)

    if val_res["overall_passed"]:
        st.markdown(
            """
            <div class="conclusion-box">
                <strong>VERIFICATION STATUS: ALL ARRANGEMENTS PASSED [ACCEPTANCE CRITERION MET]</strong><br>
                Every computed metric (Effectiveness, Heat Duty Q, Th,out, and Tc,out) is within 1.50% of the benchmark expectation.
                The underlying effectiveness-NTU and LMTD physics formulations in <code>heat_exchanger.py</code> are verified.
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.error("Validation failed! One or more parameters deviated beyond 1.50%.")

    # Table of benchmark metrics
    val_rows = []
    for arr_k, arr_dat in val_res["arrangements"].items():
        arr_disp = arr_dat["name"]
        for m_k, m_v in arr_dat["metrics"].items():
            label_map = {
                "effectiveness": "Effectiveness ε [-]",
                "Q": "Heat Rate Q [W]",
                "Th_out": "Th,out [°C]",
                "Tc_out": "Tc,out [°C]",
            }
            exp_fmt = f"{m_v['expected']:.3f}" if m_k == "effectiveness" else f"{m_v['expected']:.1f}"
            calc_fmt = f"{m_v['calculated']:.3f}" if m_k == "effectiveness" else f"{m_v['calculated']:.1f}"
            val_rows.append({
                "Arrangement": arr_disp,
                "Metric": label_map[m_k],
                "Benchmark Expected": exp_fmt,
                "Virtual Lab Computed": calc_fmt,
                "Deviation [%]": f"{m_v['deviation_pct']:.2f} %",
                "Status": "PASS" if m_v["passed"] else "FAIL"
            })
    st.table(pd.DataFrame(val_rows))

    st.markdown("#### Prescribed Benchmark Operating State")
    st.code(
        """
Inputs:
  UA = 1000 W/K
  Hot fluid (Water) : Th,in = 90.0 °C, mh = 0.100 kg/s, cp = 4180 J/kg·K  => Ch = 418.0 W/K
  Cold fluid (Water): Tc,in = 25.0 °C, mc = 0.200 kg/s, cp = 4180 J/kg·K  => Cc = 836.0 W/K
Derived:
  Cmin = 418.0 W/K, Cmax = 836.0 W/K, Cr = 0.5000, NTU = 2.3923, Qmax = 27,170.0 W
        """,
        language="text"
    )


# ------------------------------------------------------------------------------
# TAB 7: THEORY & EQUATIONS
# ------------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Governing Heat Exchanger Theory & Formulations")
    st.caption("Mathematical derivation and formulation summary as per Çengel, Incropera, and RVCE HT Lab Manual.")

    st.markdown("#### 1. Heat Capacity Rates & Capacity Ratio")
    st.latex(r"C_h = \dot{m}_h \cdot c_{p,h}, \quad C_c = \dot{m}_c \cdot c_{p,c}")
    st.latex(r"C_{min} = \min(C_h, C_c), \quad C_{max} = \max(C_h, C_c), \quad C_r = \frac{C_{min}}{C_{max}}")

    st.markdown("#### 2. Number of Transfer Units (NTU) & Maximum Heat Duty")
    st.latex(r"NTU = \frac{UA}{C_{min}}, \quad Q_{max} = C_{min} (T_{h,in} - T_{c,in})")

    st.markdown("#### 3. Effectiveness-NTU Relations")
    st.markdown("**Parallel Flow (Co-current):**")
    st.latex(r"\varepsilon = \frac{1 - \exp[-NTU \cdot (1 + C_r)]}{1 + C_r}")

    st.markdown("**Counter Flow (Counter-current):**")
    st.latex(r"\varepsilon = \frac{1 - \exp[-NTU \cdot (1 - C_r)]}{1 - C_r \cdot \exp[-NTU \cdot (1 - C_r)]} \quad (C_r < 1)")
    st.latex(r"\varepsilon = \frac{NTU}{1 + NTU} \quad (C_r = 1)")

    st.markdown("**Cross Flow (Both Fluids Unmixed):**")
    st.latex(r"\varepsilon = 1 - \exp\left[ \frac{\exp(-NTU^{0.78} \cdot C_r) - 1}{C_r \cdot NTU^{0.22}} \right]")

    st.markdown("#### 4. Stream Outlets & Energy Conservation")
    st.latex(r"Q = \varepsilon \cdot Q_{max}")
    st.latex(r"T_{h,out} = T_{h,in} - \frac{Q}{C_h}, \quad T_{c,out} = T_{c,in} + \frac{Q}{C_c}")

    st.markdown("#### 5. Logarithmic Mean Temperature Difference (LMTD)")
    st.markdown("**Parallel Flow:** $\\Delta T_1 = T_{h,in} - T_{c,in}, \\quad \\Delta T_2 = T_{h,out} - T_{c,out}$")
    st.markdown("**Counter Flow:** $\\Delta T_1 = T_{h,in} - T_{c,out}, \\quad \\Delta T_2 = T_{h,out} - T_{c,in}$")
    st.latex(r"LMTD = \frac{\Delta T_1 - \Delta T_2}{\ln(\Delta T_1 / \Delta T_2)}")

    st.markdown("#### 6. Nomenclature & Units")
    nom_data = {
        "Symbol": [
            "UA", "Th,in", "Th,out", "Tc,in", "Tc,out", "mh", "mc",
            "cp_h", "cp_c", "Ch", "Cc", "Cmin", "Cr", "NTU",
            "Qmax", "Q", "ε", "LMTD", "Re", "Nu", "hi, ho", "U"
        ],
        "Description": [
            "Overall thermal conductance (U × As)",
            "Hot fluid inlet temperature",
            "Hot fluid outlet temperature",
            "Cold fluid inlet temperature",
            "Cold fluid outlet temperature",
            "Hot fluid mass flow rate",
            "Cold fluid mass flow rate",
            "Hot fluid specific heat capacity",
            "Cold fluid specific heat capacity",
            "Hot fluid heat capacity rate",
            "Cold fluid heat capacity rate",
            "Minimum heat capacity rate",
            "Capacity ratio (Cmin / Cmax)",
            "Number of Transfer Units (UA / Cmin)",
            "Maximum thermodynamically possible heat transfer",
            "Actual heat transfer rate",
            "Heat exchanger thermal effectiveness",
            "Logarithmic Mean Temperature Difference",
            "Reynolds number",
            "Nusselt number",
            "Convective heat transfer coefficients",
            "Overall heat transfer coefficient"
        ],
        "SI Unit": [
            "W/K", "°C", "°C", "°C", "°C", "kg/s", "kg/s",
            "J/kg·K", "J/kg·K", "W/K", "W/K", "W/K", "—", "—",
            "W", "W", "—", "°C", "—", "—", "W/m²·K", "W/m²·K"
        ]
    }
    st.table(pd.DataFrame(nom_data))

    st.markdown("#### 7. Stated Analytical Assumptions")
    st.markdown(
        """
        1. **Steady-State Operation:** Fluid flow rates and inlet temperatures do not fluctuate with time ($\\partial T / \\partial t = 0$).
        2. **Constant Thermophysical Properties:** Fluid specific heat ($c_p$), thermal conductivity ($k$), density ($\\rho$), and viscosity ($\\mu$) are evaluated at stream bulk mean temperatures.
        3. **Adiabatic Outer Boundary:** The exterior casing is perfectly insulated; ambient heat losses are negligible ($Q_h = Q_c = Q$).
        4. **Negligible Fouling Resistance:** Clean surface operation with zero fouling factor ($R_f \\approx 0$).
        5. **Negligible Tube Wall Thermal Resistance:** The inner tube consists of thin-walled, high-conductivity copper.
        6. **Negligible Axial Conduction:** Conduction along the longitudinal axis of both the fluid streams and pipe wall is negligible compared to bulk convective advection.
        7. **Cross-Flow Phase Specification:** Both fluid streams are considered completely unmixed in their respective perpendicular traverse paths.
        """
    )


# ------------------------------------------------------------------------------
# TAB 8: FLOW ARRANGEMENT CLASSIFIER (ML EXTENSION)
# ------------------------------------------------------------------------------
with tabs[7]:
    st.subheader("Flow Arrangement Diagnostic Classifier (Machine Learning Extension)")
    st.caption(
        "Classifies heat exchanger flow arrangement (Parallel, Counter, Cross Flow) "
        "from arrangement-agnostic thermal and flow measurements as if internal plumbing were unknown."
    )

    st.markdown(
        """
        <div class="info-callout">
            <strong>Diagnostic Extension Scope & Physical Ground Truth:</strong><br>
            • <strong>Ground Truth:</strong> The analytical effectiveness-NTU relations in <code>heat_exchanger.py</code>
            represent the governing physical ground truth and are never replaced by this ML model.<br>
            • <strong>Physical Non-Uniqueness:</strong> Terminal temperatures alone do not uniquely separate Parallel
            from Cross Flow in all operating regimes because their effectiveness curves overlap at moderate NTU and Cr.<br>
            • <strong>Rig Boundary:</strong> Cross-flow data is simulation-only since the RVCE laboratory has concentric tube (parallel/counter) rigs only.<br>
            • <strong>Agnostic Features:</strong> Model inputs exclude any arrangement-specific parameters (no plumbing/valve flags,
            no ΔT1/ΔT2, no arrangement LMTD, and no F correction factor) to strictly prevent label leakage.
        </div>
        """,
        unsafe_allow_html=True
    )

    # 1. Preset & Synchronization Controls
    col_sync1, col_sync2, col_sync3 = st.columns([2, 2, 3])
    with col_sync1:
        sync_active = st.button("Sync with Active Simulation State", help="Pull temperatures, flow rates, and UA from current sidebar inputs.")
    with col_sync2:
        sync_benchmark = st.button("Load Benchmark Counter Sample", help="Load the 1000 W/K benchmark counter flow test point.")

    # State management for classifier inputs
    if "clf_th_in" not in st.session_state or sync_active:
        st.session_state["clf_th_in"] = float(th_in_val)
        st.session_state["clf_tc_in"] = float(tc_in_val)
        st.session_state["clf_th_out"] = float(sim_selected.Th_out)
        st.session_state["clf_tc_out"] = float(sim_selected.Tc_out)
        st.session_state["clf_mh"] = float(mh_val)
        st.session_state["clf_mc"] = float(mc_val)
        st.session_state["clf_ua"] = float(ua_val)

    if sync_benchmark:
        st.session_state["clf_th_in"] = 90.0
        st.session_state["clf_tc_in"] = 25.0
        st.session_state["clf_th_out"] = 36.6
        st.session_state["clf_tc_out"] = 51.7
        st.session_state["clf_mh"] = 0.100
        st.session_state["clf_mc"] = 0.200
        st.session_state["clf_ua"] = 1000.0

    st.markdown("#### 1. Measured Thermal & Hydrodynamic Inputs")
    cin1, cin2, cin3 = st.columns(3)
    with cin1:
        clf_th_in = st.number_input("Hot Fluid Inlet Th,in [°C]", value=st.session_state["clf_th_in"], step=0.5, key="c_thin")
        clf_th_out = st.number_input("Hot Fluid Outlet Th,out [°C]", value=st.session_state["clf_th_out"], step=0.5, key="c_thout")
        clf_mh = st.number_input("Hot Mass Flow mh [kg/s]", value=st.session_state["clf_mh"], step=0.005, format="%.3f", key="c_mh")
    with cin2:
        clf_tc_in = st.number_input("Cold Fluid Inlet Tc,in [°C]", value=st.session_state["clf_tc_in"], step=0.5, key="c_tcin")
        clf_tc_out = st.number_input("Cold Fluid Outlet Tc,out [°C]", value=st.session_state["clf_tc_out"], step=0.5, key="c_tcout")
        clf_mc = st.number_input("Cold Mass Flow mc [kg/s]", value=st.session_state["clf_mc"], step=0.005, format="%.3f", key="c_mc")
    with cin3:
        include_ua_feat = st.checkbox("Include Conductance UA as Feature", value=True, help="Toggle Version A (with UA) vs Version B (pure terminal measurements without UA).")
        if include_ua_feat:
            clf_ua = st.number_input("Overall Conductance UA [W/K]", value=st.session_state["clf_ua"], step=25.0, key="c_ua")
        else:
            clf_ua = 1000.0
            st.caption("Version B active: UA excluded from feature vector.")

        clf_model_choice = st.selectbox(
            "Classification Algorithm",
            options=["Random Forest", "Decision Tree", "Logistic Regression"],
            help="Select trained scikit-learn model for prediction."
        )

    # Sanity validation on inputs
    if clf_th_in <= clf_tc_in or clf_th_in <= clf_th_out or clf_tc_out <= clf_tc_in:
        st.markdown(
            """
            <div class="warning-callout">
                <strong>Input Discrepancy:</strong> Temperatures must satisfy Th,in > Tc,in, Th,in > Th,out, and Tc,out > Tc,in
                to reflect thermodynamic heat transfer.
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        # 2. Run ML Prediction & Physics Cross-Check
        sample_inputs = {
            "Th_in": clf_th_in, "Tc_in": clf_tc_in,
            "Th_out": clf_th_out, "Tc_out": clf_tc_out,
            "mh": clf_mh, "mc": clf_mc,
            "UA": clf_ua if include_ua_feat else 1000.0
        }

        ml_res = mlc.predict_arrangement(clf_model_choice, include_ua=include_ua_feat, inputs=sample_inputs)
        phys_res = mlc.physics_arrangement_check(
            Th_in=clf_th_in, Tc_in=clf_tc_in,
            Th_out=clf_th_out, Tc_out=clf_tc_out,
            mh=clf_mh, mc=clf_mc,
            UA=clf_ua if include_ua_feat else None
        )

        st.markdown("#### 2. Diagnostic Prediction & Physics Cross-Check")
        c_res1, c_res2 = st.columns(2)

        badge_class_map = {
            "Parallel Flow": "badge-parallel",
            "Counter Flow": "badge-counter",
            "Cross Flow (Both Unmixed)": "badge-cross"
        }

        with c_res1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">ML Diagnostic Classification ({clf_model_choice})</div>
                    <div style="font-size: 1.6rem; font-weight: 700; margin: 6px 0;">
                        <span class="{badge_class_map.get(ml_res['predicted_name'], 'badge-parallel')}">{ml_res['predicted_name']}</span>
                    </div>
                    <div style="font-size: 1.15rem; color: #0B2545; font-weight: 600; margin-bottom: 8px;">
                        Prediction Confidence: <strong>{ml_res['confidence'] * 100.0:.1f} %</strong>
                    </div>
                    <div class="metric-desc">
                        Feature set: <strong>{'Version A (With Conductance UA)' if include_ua_feat else 'Version B (Without UA)'}</strong><br>
                        Computed Measured Effectiveness: <strong>{ml_res['computed_effectiveness']:.3f}</strong> | Heat Duty: <strong>{ml_res['computed_Q']:.1f} W</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Class probability distribution table
            st.markdown("**Arrangement Probability Distribution:**")
            prob_df = pd.DataFrame({
                "Arrangement": ["Parallel Flow", "Counter Flow", "Cross Flow (Both Unmixed)"],
                "Probability [%]": [
                    f"{ml_res['probabilities']['parallel'] * 100.0:.1f} %",
                    f"{ml_res['probabilities']['counter'] * 100.0:.1f} %",
                    f"{ml_res['probabilities']['cross'] * 100.0:.1f} %"
                ]
            })
            st.table(prob_df)

        with c_res2:
            st.markdown(
                f"""
                <div class="metric-card metric-card-teal">
                    <div class="metric-label">Physics Ground-Truth Cross-Check (heat_exchanger.py)</div>
                    <div style="font-size: 1.6rem; font-weight: 700; margin: 6px 0;">
                        <span class="{badge_class_map.get(phys_res['closest_arrangement_name'], 'badge-counter')}">{phys_res['closest_arrangement_name']}</span>
                    </div>
                    <div style="font-size: 1.15rem; color: #0B2545; font-weight: 600; margin-bottom: 8px;">
                        Analytical Discrepancy: <strong>|Δε| = {phys_res['min_deviation']:.4f}</strong>
                    </div>
                    <div class="metric-desc">
                        Measured ε from heat balance: <strong>{phys_res['measured_effectiveness']:.3f}</strong> (at NTU = {phys_res['NTU']:.2f}, Cr = {phys_res['C_r']:.3f})
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("**Theoretical Effectiveness at Same NTU & Cr:**")
            phys_comp_df = pd.DataFrame({
                "Arrangement": ["Parallel Flow", "Counter Flow", "Cross Flow (Both Unmixed)"],
                "Theoretical ε": [
                    f"{phys_res['theoretical_effectiveness']['parallel']:.3f}",
                    f"{phys_res['theoretical_effectiveness']['counter']:.3f}",
                    f"{phys_res['theoretical_effectiveness']['cross']:.3f}"
                ],
                "Discrepancy |ε_meas - ε_theo|": [
                    f"{phys_res['deviations']['parallel']:.4f}",
                    f"{phys_res['deviations']['counter']:.4f}",
                    f"{phys_res['deviations']['cross']:.4f}"
                ],
                "Physics Match": [
                    "Best Match" if phys_res['closest_arrangement_key'] == "parallel" else "—",
                    "Best Match" if phys_res['closest_arrangement_key'] == "counter" else "—",
                    "Best Match" if phys_res['closest_arrangement_key'] == "cross" else "—"
                ]
            })
            st.table(phys_comp_df)

    # 3. Model Performance, Confusion Matrices & Decision Tree Splits
    st.markdown("---")
    st.markdown("#### 3. Model Training & Validation Performance")
    st.caption("Trained on 3,600 balanced synthetic samples (1,200 rows per class) on an 80/20 stratified test split.")

    models_data = mlc.get_trained_models()
    version_key = "with_ua" if include_ua_feat else "without_ua"
    eval_pkg = models_data[version_key]

    # Metrics Summary Table
    metrics_records = []
    for m_name in ["Decision Tree", "Random Forest", "Logistic Regression"]:
        acc = eval_pkg["accuracy"][m_name]
        rep = eval_pkg["classification_reports"][m_name]
        metrics_records.append({
            "Classification Model": m_name,
            "Test Accuracy": f"{acc * 100.0:.2f} %",
            "Precision (Parallel)": f"{rep['parallel']['precision']:.3f}",
            "Recall (Parallel)": f"{rep['parallel']['recall']:.3f}",
            "Precision (Counter)": f"{rep['counter']['precision']:.3f}",
            "Recall (Counter)": f"{rep['counter']['recall']:.3f}",
            "Precision (Cross)": f"{rep['cross']['precision']:.3f}",
            "Recall (Cross)": f"{rep['cross']['recall']:.3f}",
        })
    st.table(pd.DataFrame(metrics_records))

    col_cm, col_splits = st.columns([1, 1])

    # Confusion Matrix Plot
    with col_cm:
        st.markdown(f"**Confusion Matrix: {clf_model_choice} ({eval_pkg['version_name']})**")
        cm = eval_pkg["confusion_matrices"][clf_model_choice]

        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.4), dpi=120)
        im = ax_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax_cm.set_title(f"Confusion Matrix: {clf_model_choice}", fontsize=11, fontweight="bold", color="#0B2545")

        tick_marks = np.arange(len(mlc.CLASS_KEYS))
        short_labels = ["Parallel", "Counter", "Cross"]
        ax_cm.set_xticks(tick_marks)
        ax_cm.set_xticklabels(short_labels, fontsize=9)
        ax_cm.set_yticks(tick_marks)
        ax_cm.set_yticklabels(short_labels, fontsize=9)

        # Annotate numbers
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_cm.text(
                    j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#1A2530",
                    fontsize=10, fontweight="bold"
                )

        ax_cm.set_ylabel("True Class", fontsize=10, fontweight="bold")
        ax_cm.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    # Decision Tree Plain Words Interpretation
    with col_splits:
        st.markdown("**Decision Tree Primary Splits in Plain Words:**")
        for split_desc in eval_pkg["dt_plain_splits"]:
            st.markdown(
                f"""
                <div class="info-callout" style="margin-bottom: 8px;">
                    {split_desc}
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            r"""
            <div class="metric-desc" style="margin-top: 10px;">
                <strong>Key Physical Pattern Learned by Trees:</strong><br>
                High effectiveness values ($\varepsilon > 0.85$) uniquely isolate Counter Flow because Parallel Flow is asymptotically bounded at $\varepsilon \le 1/(1+Cr) \le 50\%-100\%$. The primary classification challenge lies in differentiating Cross Flow from Parallel Flow at low-to-moderate effectiveness where their theoretical curves run close together.
            </div>
            """,
            unsafe_allow_html=True
        )


# ------------------------------------------------------------------------------
# TAB 9: ABOUT & REFERENCES
# ------------------------------------------------------------------------------
with tabs[8]:
    st.subheader("About the Project")
    st.markdown(
        """
        ### Development of a Virtual Laboratory Module for Comparative Analysis of Parallel, Counter and Cross Flow Heat Exchangers

        **Course:** Heat Transfer Lab (ME353IA) — Experiential Learning (EL) Component  
        **Project Group:** Group No. 2  
        **Department:** Department of Mechanical Engineering  
        **Institution:** R.V. College of Engineering (RVCE), Autonomous Institution affiliated to VTU, Bengaluru — 560059  

        ---

        #### Educational Objective
        This virtual laboratory module is engineered to provide undergraduate mechanical engineering students with an interactive, mathematically rigorous platform for:
        1. Direct simulation of Logarithmic Mean Temperature Difference (LMTD) and Number of Transfer Units (effectiveness-NTU) formulations.
        2. Direct side-by-side comparative benchmarking of **Parallel**, **Counter**, and **Cross Flow** heat exchangers under strictly identical operating conditions.
        3. Bridging physical laboratory testing (RVCE Experiments 8 & 9 concentric tube rig) with analytical hydrodynamic and boundary layer theory (Dittus-Boelter equations).
        4. Diagnostic Machine Learning Extension: Classifying internal flow arrangements from arrangement-agnostic thermal measurements while maintaining first-principles physics as ground truth.

        #### Methodological Framework
        - **First-Principles Foundation:** All thermal duties, temperatures, and effectiveness curves are calculated from first-principles thermodynamic conservation equations in `heat_exchanger.py`.
        - **Decoupled Architecture:** Pure physics functions are maintained in `heat_exchanger.py` with static type hints and docstrings; `ml_classifier.py` houses dataset generation and scikit-learn models; `app.py` serves exclusively as the presentation layer.
        - **Rig Validation:** Verified against benchmark cases with maximum deviation < 0.1% (well within the prescribed 1.5% acceptance tolerance).

        #### Software Limitations & Boundary
        - **No Fouling Model:** Surface scaling and fouling resistance ($R_f$) are neglected.
        - **No Pressure Drop Model:** Friction factors, pressure drops ($\\Delta P$), and pumping power requirements are omitted.
        - **Cross Flow Rig Data:** The RVCE physical laboratory possesses concentric tube rigs for parallel and counter flow only. Cross flow is an analytical simulation model and does not correspond to physical rig hardware.
        - **Fluid Property Lookup:** Water thermo-physical properties must be evaluated from standard thermodynamic data handbooks at bulk mean temperatures.
        - **ML Scope:** The ML classifier is a diagnostic tool for flow arrangement identification; it is not a laminar/turbulent regime classifier.

        ---

        #### References
        1. **RVCE Department of Mechanical Engineering**, *Heat Transfer Laboratory Manual (ME353IA)*, Experiments 8 & 9: Concentric Tube Heat Exchanger.
        2. **Yunus A. Çengel and Afshin J. Ghajar**, *Heat and Mass Transfer: Fundamentals and Applications*, 6th Edition, McGraw-Hill Education.
        3. **Frank P. Incropera, David P. DeWitt, Theodore L. Bergman, and Adrienne S. Lavine**, *Fundamentals of Heat and Mass Transfer*, 8th Edition, John Wiley & Sons.
        """
    )

