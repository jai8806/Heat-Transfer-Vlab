"""
Virtual Lab Experiment tab (Experiments 8 & 9, RVCE Heat Transfer Lab Manual).

The interactive bench (components/hx_bench/index.html) is a replica of the
parallel/counter flow tube-in-tube rig. It plays the role of the hardware:
students operate it, wait for steady state, and copy readings off the
temperature indicator and rotameters into a lab notebook. Recorded trials are
sent back here, where they are worked through the lab manual's calculation
sheet (sections A to I) using heat_exchanger.calc_lab_rig_analysis.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import heat_exchanger as hx

_BENCH = components.declare_component(
    "hx_bench", path=str(Path(__file__).parent / "components" / "hx_bench")
)

D_I, D_O, LENGTH = 0.0127, 0.0250, 1.000          # rig geometry [m] (wall chart / manual)
A_S = np.pi * D_I * LENGTH                         # inside surface area [m^2]
ARR_LABEL = {"parallel": "Parallel flow (Exp 8)", "counter": "Counter flow (Exp 9)"}


# ------------------------------------------------------------------------------
# Calculation sheet
# ------------------------------------------------------------------------------

def analyse_trial(tr: Dict[str, Any]) -> Dict[str, Any]:
    """Work one recorded trial through the lab manual procedure."""
    Tmh = (tr["Thi"] + tr["Tho"]) / 2.0
    Tmc = (tr["Tci"] + tr["Tco"]) / 2.0
    ph, pc = hx.water_properties(Tmh), hx.water_properties(Tmc)
    mh = ph["rho"] * tr["Vh"] / 60000.0             # LPM -> m^3/s -> kg/s
    mc = pc["rho"] * tr["Vc"] / 60000.0
    out: Dict[str, Any] = {"trial": tr, "ph": ph, "pc": pc, "mh": mh, "mc": mc, "error": None, "res": None}
    try:
        out["res"] = hx.calc_lab_rig_analysis(
            Th_in=tr["Thi"], Th_out=tr["Tho"], Tc_in=tr["Tci"], Tc_out=tr["Tco"],
            mh=mh, mc=mc, arrangement=tr["arrangement"],
            d_inner=D_I, d_outer=D_O, length=LENGTH,
            rho_h=ph["rho"], mu_h=ph["mu"], pr_h=ph["Pr"], cp_h=ph["cp"], k_h=ph["k"],
            rho_c=pc["rho"], mu_c=pc["mu"], pr_c=pc["Pr"], cp_c=pc["cp"], k_c=pc["k"],
        )
    except (ValueError, ZeroDivisionError) as exc:
        out["error"] = str(exc)
    return out


def _sheet_markdown(a: Dict[str, Any], n: int) -> str:
    tr, r, ph, pc = a["trial"], a["res"], a["ph"], a["pc"]
    par = tr["arrangement"] == "parallel"
    th_i = tr["Thi"] - tr["Tci"] if par else tr["Thi"] - tr["Tco"]
    th_o = tr["Tho"] - tr["Tco"] if par else tr["Tho"] - tr["Tci"]
    Ai = np.pi * D_I ** 2 / 4
    Ao = np.pi * (D_O ** 2 - D_I ** 2) / 4
    vi = a["mh"] / (ph["rho"] * Ai)
    vo = a["mc"] / (pc["rho"] * Ao)
    corr_i = ("Nuᵢ = 0.023 Re⁰·⁸ Pr⁰·³ (turbulent, hot fluid cooled)" if r.flow_regime_i == "Turbulent"
              else "Nuᵢ = 3.66 + 0.0668 (dᵢ/L)Re·Pr / [1 + 0.04 ((dᵢ/L)Re·Pr)^0.67] (laminar)")
    corr_o = ("Nuₒ = 0.023 Re⁰·⁸ Pr⁰·⁴ (turbulent, cold fluid heated)" if r.flow_regime_o == "Turbulent"
              else "Nuₒ = 3.66 + 0.0668 ((dₒ−dᵢ)/L)Re·Pr / [1 + 0.04 (((dₒ−dᵢ)/L)Re·Pr)^0.67] (laminar)")
    q_cmp = r.Q_avg / r.Q_theo * 100 if r.Q_theo else float("nan")
    return _hard_breaks(f"""
**Trial {n}: {ARR_LABEL[tr['arrangement']]}.** Readings: T<sub>hi</sub> = {tr['Thi']:.1f} °C, T<sub>ho</sub> = {tr['Tho']:.1f} °C, T<sub>ci</sub> = {tr['Tci']:.1f} °C, T<sub>co</sub> = {tr['Tco']:.1f} °C, V̇<sub>h</sub> = {tr['Vh']:.2f} LPM, V̇<sub>c</sub> = {tr['Vc']:.2f} LPM

**A) Log mean temperature difference** ({'parallel: θᵢ = Thi − Tci, θₒ = Tho − Tco' if par else 'counter: θᵢ = Thi − Tco, θₒ = Tho − Tci'})
θᵢ = {th_i:.2f} °C, θₒ = {th_o:.2f} °C → ΔTₘ = (θᵢ − θₒ) / ln(θᵢ/θₒ) = **{r.LMTD:.3f} °C**

**B) Cold water properties** at T<sub>mc</sub> = (T<sub>ci</sub> + T<sub>co</sub>)/2 = {r.T_bm_c:.2f} °C (Çengel Table A-9)
ρ = {pc['rho']:.1f} kg/m³, ν = {pc['nu']:.3e} m²/s, Pr = {pc['Pr']:.2f}, c<sub>p</sub> = {pc['cp']:.0f} J/kg·K, k = {pc['k']:.3f} W/m·K
ṁ<sub>c</sub> = ρ·V̇<sub>c</sub> = **{a['mc']:.5f} kg/s** → Q<sub>c</sub> = ṁ<sub>c</sub>c<sub>pc</sub>(T<sub>co</sub> − T<sub>ci</sub>) = **{r.Q_c:.1f} W**

**C) Hot water properties** at T<sub>mh</sub> = (T<sub>hi</sub> + T<sub>ho</sub>)/2 = {r.T_bm_h:.2f} °C
ρ = {ph['rho']:.1f} kg/m³, ν = {ph['nu']:.3e} m²/s, Pr = {ph['Pr']:.2f}, c<sub>p</sub> = {ph['cp']:.0f} J/kg·K, k = {ph['k']:.3f} W/m·K
ṁ<sub>h</sub> = ρ·V̇<sub>h</sub> = **{a['mh']:.5f} kg/s** → Q<sub>h</sub> = ṁ<sub>h</sub>c<sub>ph</sub>(T<sub>hi</sub> − T<sub>ho</sub>) = **{r.Q_h:.1f} W**

**D) C<sub>min</sub>:** C<sub>c</sub> = {r.C_c:.2f} W/K, C<sub>h</sub> = {r.C_h:.2f} W/K → C<sub>min</sub> = **{r.C_min:.2f} W/K** (C<sub>r</sub> = {r.C_r:.3f})

**E) Effectiveness:** ε = Q / [C<sub>min</sub>(T<sub>hi</sub> − T<sub>ci</sub>)] with Q = (Q<sub>h</sub> + Q<sub>c</sub>)/2 = {r.Q_avg:.1f} W → **ε = {r.effectiveness:.4f}**

**F) Inside (hot) fluid:** Aᵢ = πdᵢ²/4 = {Ai:.4e} m², vᵢ = {vi:.4f} m/s, Reᵢ = vᵢdᵢ/ν = **{r.Re_i:.0f}** ({r.flow_regime_i})
{corr_i} = {r.Nu_i:.3f} → hᵢ = Nuᵢk/dᵢ = **{r.h_i:.1f} W/m²·K**

**G) Annulus (cold) fluid:** Aₒ = π(dₒ² − dᵢ²)/4 = {Ao:.4e} m², vₒ = {vo:.4f} m/s, Reₒ = vₒ(dₒ − dᵢ)/ν = **{r.Re_o:.0f}** ({r.flow_regime_o})
{corr_o} = {r.Nu_o:.3f} → hₒ = Nuₒk/(dₒ − dᵢ) = **{r.h_o:.1f} W/m²·K**

**H) Overall heat transfer coefficient:** U = hᵢhₒ/(hᵢ + hₒ) = **{r.U_theo:.1f} W/m²·K**
Experimental: U<sub>exp</sub> = Q / (A<sub>s</sub>ΔTₘ), A<sub>s</sub> = πdᵢL = {A_S:.4f} m² → **{r.U_exp:.1f} W/m²·K** (deviation {r.dev_U_pct:+.1f} %)

**I) Heat transfer rate:** Q = U·A<sub>s</sub>·ΔTₘ = {r.U_theo:.1f} × {A_S:.4f} × {r.LMTD:.3f} = **{r.Q_theo:.1f} W** (measured Q is {q_cmp:.0f} % of this)
""")


def _hard_breaks(md: str) -> str:
    """Keep the sheet's line structure: markdown hard break at each line end."""
    out, lines = [], md.splitlines()
    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        out.append(ln + "<br>" if ln.strip() and nxt.strip() else ln)
    return "\n".join(out)


# ------------------------------------------------------------------------------
# Tab renderer
# ------------------------------------------------------------------------------

def _intro() -> None:
    st.markdown(
        """
        <div class="lab-hero">
          <div class="lab-hero-k">Experiments 8 &amp; 9 · Virtual bench</div>
          <div class="lab-hero-t">Effectiveness of Parallel Flow and Counter Flow Heat Exchangers</div>
          <div class="lab-hero-s"><b>Aim:</b> determine the overall heat transfer coefficient, heat transfer rate and effectiveness
          of a tube-in-tube heat exchanger in parallel and counter flow. Operate the bench exactly as in the laboratory:
          power up, open the water, set the valves and rotameters, switch on the heater, wait for steady state, then take readings.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Apparatus, specifications and safety", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                """
**Apparatus:** tube-in-tube heat exchanger, instant water heater (geyser, 3 kW), cold water supply,
two rotameters (0–2 LPM), four ball valves to select parallel or counter flow, six thermocouples (T1–T6) with an
8-channel selector and digital temperature indicator, stopwatch.

| Specification | Value |
|---|---|
| Inner tube (hot fluid), copper | dᵢ = 12.7 mm |
| Outer tube (cold fluid, annulus) | dₒ = 25 mm |
| Length of annular pipe | L = 1000 mm |
| Heat transfer area Aₛ = πdᵢL | 0.0399 m² |
| Volumetric flow rate | 0.5 to 1 LPM |
"""
            )
        with c2:
            st.markdown(
                """
**Thermocouple map**
- T1 = hot water inlet · T2 = hot water outlet
- Parallel flow: T3 = cold inlet, T4 = cold outlet
- Counter flow: T6 = cold inlet, T5 = cold outlet
- T7 = ambient air

**Safety (as in the real laboratory)**
- Never switch the heater on without water flowing. On the virtual bench the safety cut-out trips.
- Let water run for about 2 minutes after switching the heater off, before you close the tap.

**Tip:** hover over any part of the bench to identify it. Use the time buttons (5×, 20×, 60×) to fast-forward warm-up.
"""
            )


def render_virtual_lab_tab() -> None:
    _intro()

    if "vl_clear_nonce" not in st.session_state:
        st.session_state["vl_clear_nonce"] = 0
    value = _BENCH(clear_nonce=st.session_state["vl_clear_nonce"], key="hx_bench", default=None)
    trials: List[Dict[str, Any]] = (value or {}).get("trials", []) if isinstance(value, dict) else []

    st.markdown("#### Observation table")
    if not trials:
        st.markdown(
            '<div class="info-callout">No readings yet. Run the bench to steady state, fill in the lab notebook '
            '(below the bench) and press <b>Add to observation table</b>. Each trial appears here and is worked '
            'through the lab manual calculation sheet automatically.</div>',
            unsafe_allow_html=True,
        )
        return

    analyses = [analyse_trial(t) for t in trials]
    obs = pd.DataFrame([{
        "Sl. No.": i + 1,
        "Arrangement": ARR_LABEL[a["trial"]["arrangement"]],
        "Tci (°C)": a["trial"]["Tci"], "Tco (°C)": a["trial"]["Tco"],
        "Thi (°C)": a["trial"]["Thi"], "Tho (°C)": a["trial"]["Tho"],
        "Cold water (LPM)": a["trial"]["Vc"], "Hot water (LPM)": a["trial"]["Vh"],
        "Effectiveness ε": None if a["res"] is None else round(a["res"].effectiveness, 4),
        "U (W/m²·K)": None if a["res"] is None else round(a["res"].U_exp, 1),
        "Q (W)": None if a["res"] is None else round(a["res"].Q_avg, 1),
        "Steady?": "Yes" if a["trial"].get("steady") else "No",
    } for i, a in enumerate(analyses)])
    st.dataframe(obs, hide_index=True, use_container_width=True)

    cdl, cclr, _ = st.columns([1.3, 1.1, 4])
    with cdl:
        st.download_button("Download observations (CSV)", obs.to_csv(index=False).encode("utf-8"),
                           file_name="hx_virtual_lab_observations.csv", mime="text/csv", use_container_width=True)
    with cclr:
        if st.button("Clear all trials", use_container_width=True):
            st.session_state["vl_clear_nonce"] += 1
            st.rerun()

    unsteady = [i + 1 for i, a in enumerate(analyses) if not a["trial"].get("steady")]
    if unsteady:
        st.markdown(
            f'<div class="warning-callout">Trial(s) {", ".join(map(str, unsteady))} were recorded before the rig reached '
            'steady state. Energy balance and U values from transient readings are not reliable. Repeat them after the '
            'readings stop drifting.</div>', unsafe_allow_html=True)

    st.markdown("#### Calculations (lab manual procedure, sections A–I)")
    for i, a in enumerate(analyses):
        title = f"Trial {i + 1}: {ARR_LABEL[a['trial']['arrangement']]}, hot {a['trial']['Vh']:.2f} LPM / cold {a['trial']['Vc']:.2f} LPM"
        with st.expander(title, expanded=(i == len(analyses) - 1)):
            if a["error"]:
                st.markdown(f'<div class="warning-callout"><b>Cannot evaluate this trial:</b> {a["error"]}<br>'
                            'Check that each temperature was read from the right channel for this arrangement.</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(_sheet_markdown(a, i + 1), unsafe_allow_html=True)

    good = [a for a in analyses if a["res"] is not None]
    if not good:
        return

    st.markdown("#### Results")
    res_df = pd.DataFrame([{
        "Trial": i + 1,
        "Arrangement": a["trial"]["arrangement"].capitalize(),
        "LMTD (°C)": round(a["res"].LMTD, 3),
        "Qh (W)": round(a["res"].Q_h, 1), "Qc (W)": round(a["res"].Q_c, 1),
        "Reᵢ": round(a["res"].Re_i), "Reₒ": round(a["res"].Re_o),
        "hᵢ (W/m²K)": round(a["res"].h_i, 1), "hₒ (W/m²K)": round(a["res"].h_o, 1),
        "U theory (W/m²K)": round(a["res"].U_theo, 1), "U exp (W/m²K)": round(a["res"].U_exp, 1),
        "ε": round(a["res"].effectiveness, 4),
    } for i, a in enumerate(analyses) if a["res"] is not None])
    st.dataframe(res_df, hide_index=True, use_container_width=True)

    _plots(good)
    _inference(good)


def _plots(good: List[Dict[str, Any]]) -> None:
    colors = {"parallel": "#1A5276", "counter": "#C0392B"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for arr in ("parallel", "counter"):
        sub = [a for a in good if a["trial"]["arrangement"] == arr]
        if not sub:
            continue
        x = [a["trial"]["Vh"] for a in sub]
        axes[0].scatter(x, [a["res"].effectiveness for a in sub], s=60, color=colors[arr],
                        label=ARR_LABEL[arr], edgecolor="white", linewidth=1.2, zorder=3)
        axes[1].scatter(x, [a["res"].U_exp for a in sub], s=60, color=colors[arr], marker="o",
                        label=f"{ARR_LABEL[arr]}: U exp", edgecolor="white", linewidth=1.2, zorder=3)
        axes[1].scatter(x, [a["res"].U_theo for a in sub], s=70, color=colors[arr], marker="x",
                        label=f"{ARR_LABEL[arr]}: U theory", zorder=3)
    axes[0].set_title("Effectiveness vs hot water flow rate", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Hot water flow rate (LPM)"); axes[0].set_ylabel("Effectiveness ε (–)")
    axes[1].set_title("Overall heat transfer coefficient", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Hot water flow rate (LPM)"); axes[1].set_ylabel("U (W/m²·K)")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8.5, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _inference(good: List[Dict[str, Any]]) -> None:
    lines = []
    for arr in ("parallel", "counter"):
        sub = [a for a in good if a["trial"]["arrangement"] == arr]
        if not sub:
            continue
        eps = np.mean([a["res"].effectiveness for a in sub])
        u = np.mean([a["res"].U_exp for a in sub])
        ut = np.mean([a["res"].U_theo for a in sub])
        lm = np.mean([a["res"].LMTD for a in sub])
        regimes = sorted({a["res"].flow_regime_i for a in sub})
        lines.append(
            f"<b>{ARR_LABEL[arr]}</b> ({len(sub)} trial{'s' if len(sub) > 1 else ''}): mean ε = {eps:.3f}, "
            f"mean LMTD = {lm:.2f} °C, mean U<sub>exp</sub> = {u:.0f} W/m²K against U<sub>theory</sub> = {ut:.0f} W/m²K. "
            f"Inner-tube flow: {', '.join(regimes).lower()}; the annulus is laminar at these flow rates, so the annulus "
            f"film (hₒ) controls U."
        )
    have_both = all(any(a["trial"]["arrangement"] == k for a in good) for k in ("parallel", "counter"))
    if have_both:
        ep = np.mean([a["res"].effectiveness for a in good if a["trial"]["arrangement"] == "parallel"])
        ec = np.mean([a["res"].effectiveness for a in good if a["trial"]["arrangement"] == "counter"])
        lines.append(
            f"Counter flow gave {'a higher' if ec > ep else 'a similar or lower'} effectiveness ({ec:.3f} vs {ep:.3f}). "
            "On this 1 m rig NTU is small (about 0.1–0.2), and in that limit the parallel and counter flow ε–NTU curves "
            "nearly coincide. Use the <i>Effectiveness vs NTU</i> tab to see how the gap widens at higher NTU."
        )
    st.markdown('<div class="conclusion-box"><b>Result and inference</b><br>' + "<br><br>".join(lines) + "</div>",
                unsafe_allow_html=True)
