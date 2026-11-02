"""
Validation Benchmark Script for Heat Exchanger Virtual Laboratory
Heat Transfer Lab (ME353IA) — Group No. 2, RVCE

This script verifies the physics engine (heat_exchanger.py) against the
prescribed benchmark case:
    UA = 1000 W/K
    Hot water:  Th_in = 90.0 C, mh = 0.1 kg/s, cp_h = 4180 J/kg·K
    Cold water: Tc_in = 25.0 C, mc = 0.2 kg/s, cp_c = 4180 J/kg·K
    => C_min = 418.0 W/K, C_r = 0.5, NTU = 2.3923 W/K

Acceptance criterion: Percentage deviation <= 1.5% across all arrangements.
"""

import sys

# Configure UTF-8 output if supported to avoid Windows cp1252 charmap errors
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from heat_exchanger import (
    BENCHMARK_INPUTS,
    BENCHMARK_EXPECTED,
    run_benchmark_validation,
    solve_heat_exchanger
)


def print_banner():
    banner = """
================================================================================
       RVCE HEAT TRANSFER VIRTUAL LABORATORY - BENCHMARK VALIDATION
             Heat Transfer Lab (ME353IA) - Group No. 2
================================================================================
"""
    print(banner.strip())


def main():
    print_banner()
    print("\n[1] BENCHMARK OPERATING CONDITIONS:")
    print(f"    - Overall Conductance (UA) : {BENCHMARK_INPUTS['UA']:.1f} W/K")
    print(f"    - Hot Fluid (Inlet, mh)    : {BENCHMARK_INPUTS['Th_in']:.1f} C, {BENCHMARK_INPUTS['mh']:.3f} kg/s (cp = {BENCHMARK_INPUTS['cp_h']:.0f} J/kg.K)")
    print(f"    - Cold Fluid (Inlet, mc)   : {BENCHMARK_INPUTS['Tc_in']:.1f} C, {BENCHMARK_INPUTS['mc']:.3f} kg/s (cp = {BENCHMARK_INPUTS['cp_c']:.0f} J/kg.K)")

    # Derived rates
    rates_sim = solve_heat_exchanger(
        Th_in=BENCHMARK_INPUTS["Th_in"],
        Tc_in=BENCHMARK_INPUTS["Tc_in"],
        mh=BENCHMARK_INPUTS["mh"],
        mc=BENCHMARK_INPUTS["mc"],
        UA=BENCHMARK_INPUTS["UA"],
        arrangement="parallel"
    )
    print(f"    - Heat Capacitance Rates   : C_h = {rates_sim.C_h:.1f} W/K, C_c = {rates_sim.C_c:.1f} W/K")
    print(f"    - Capacity Ratio (C_r)     : {rates_sim.C_r:.4f} (C_min = {rates_sim.C_min:.1f} W/K)")
    print(f"    - Number of Transfer Units : NTU = {rates_sim.NTU:.4f}")
    print(f"    - Maximum Possible Duty    : Q_max = {rates_sim.Q_max:.1f} W")
    print("-" * 80)

    val_data = run_benchmark_validation(max_dev_pct=1.5)

    print("\n[2] COMPARATIVE BENCHMARK RESULTS (Tolerance: <= 1.50%):")

    header = f"{'Arrangement':<24} | {'Metric':<16} | {'Expected':<10} | {'Computed':<10} | {'Dev (%)':<8} | {'Status'}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    metric_labels = {
        "effectiveness": "Effectiveness eps",
        "Q": "Heat Rate Q [W]",
        "Th_out": "Th,out [C]",
        "Tc_out": "Tc,out [C]",
    }

    for arr_key, arr_info in val_data["arrangements"].items():
        arr_name = arr_info["name"]
        first = True
        for m_key, m_info in arr_info["metrics"].items():
            disp_name = arr_name if first else ""
            lbl = metric_labels[m_key]
            exp_str = f"{m_info['expected']:.3f}" if m_key == "effectiveness" else f"{m_info['expected']:.1f}"
            calc_str = f"{m_info['calculated']:.3f}" if m_key == "effectiveness" else f"{m_info['calculated']:.1f}"
            dev_str = f"{m_info['deviation_pct']:.2f}%"
            status_str = "[PASS]" if m_info["passed"] else "[FAIL]"
            print(f"{disp_name:<24} | {lbl:<16} | {exp_str:<10} | {calc_str:<10} | {dev_str:<8} | {status_str}")
            first = False
        print("-" * len(header))

    print("\n[3] SUMMARY & VERIFICATION OUTCOME:")
    if val_data["overall_passed"]:
        print("    STATUS: ALL BENCHMARK CHECKS PASSED (Deviation < 1.50%).")
        print("    The effectiveness-NTU and LMTD physics formulations are strictly verified.\n")
        return 0
    else:
        print("    STATUS: VALIDATION FAILED! One or more parameters deviated > 1.50%.")
        print("    Review equations in heat_exchanger.py.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
