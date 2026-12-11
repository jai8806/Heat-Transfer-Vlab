"""
Heat Exchanger Physics and Thermal Analysis Module
Virtual Laboratory for Heat Transfer Lab (ME353IA) — Group No. 2
Department of Mechanical Engineering, RVCE

This module provides pure physics and analytical equations for:
1. Logarithmic Mean Temperature Difference (LMTD) method.
2. Number of Transfer Units (effectiveness-NTU) method for:
   - Parallel flow (co-current)
   - Counter flow (counter-current)
   - Cross flow (both fluids unmixed)
3. RVCE Lab Manual Rig Analysis (Experiments 8 & 9):
   Concentric tube (tube-in-tube) thermal and hydrodynamic calculations.

All functions use static typing and comprehensive docstrings with governing equations.
No UI or Streamlit dependencies exist within this file.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


@dataclass
class CapacitanceRates:
    """Fluid capacity rates and associated ratios."""
    C_h: float      # Hot fluid heat capacity rate [W/K]
    C_c: float      # Cold fluid heat capacity rate [W/K]
    C_min: float    # Minimum heat capacity rate [W/K]
    C_max: float    # Maximum heat capacity rate [W/K]
    C_r: float      # Capacity ratio C_min / C_max [-]
    min_fluid: str  # Fluid with minimum capacity ('hot' or 'cold')


@dataclass
class SimulationResult:
    """Results from an effectiveness-NTU simulation for a given arrangement."""
    arrangement: str            # 'parallel', 'counter', or 'cross'
    arrangement_name: str       # Display title
    Th_in: float                # Hot fluid inlet temperature [°C]
    Tc_in: float                # Cold fluid inlet temperature [°C]
    Th_out: float               # Hot fluid outlet temperature [°C]
    Tc_out: float               # Cold fluid outlet temperature [°C]
    mh: float                   # Hot fluid mass flow rate [kg/s]
    mc: float                   # Cold fluid mass flow rate [kg/s]
    cp_h: float                 # Hot fluid specific heat [J/kg·K]
    cp_c: float                 # Cold fluid specific heat [J/kg·K]
    UA: float                   # Overall thermal conductance [W/K]
    C_h: float                  # Hot fluid capacity rate [W/K]
    C_c: float                  # Cold fluid capacity rate [W/K]
    C_min: float                # Minimum capacity rate [W/K]
    C_max: float                # Maximum capacity rate [W/K]
    C_r: float                  # Capacity ratio C_min / C_max [-]
    NTU: float                  # Number of Transfer Units [-]
    Q_max: float                # Maximum thermodynamically possible heat transfer [W]
    effectiveness: float        # Heat exchanger effectiveness [-]
    Q: float                    # Actual heat transfer rate [W]
    LMTD: Optional[float]       # Logarithmic Mean Temperature Difference [°C or K]
    LMTD_note: str              # Explanatory note regarding LMTD applicability


@dataclass
class LabRigResult:
    """Results from the RVCE Heat Transfer Lab Manual concentric tube rig analysis."""
    arrangement: str            # 'parallel' or 'counter'
    Th_in: float                # Hot fluid inlet temperature [°C]
    Th_out: float               # Hot fluid outlet temperature [°C]
    Tc_in: float                # Cold fluid inlet temperature [°C]
    Tc_out: float               # Cold fluid outlet temperature [°C]
    mh: float                   # Hot fluid mass flow rate [kg/s]
    mc: float                   # Cold fluid mass flow rate [kg/s]
    T_bm_h: float               # Bulk mean temperature of hot fluid [°C]
    T_bm_c: float               # Bulk mean temperature of cold fluid [°C]
    Q_h: float                  # Heat lost by hot fluid [W]
    Q_c: float                  # Heat gained by cold fluid [W]
    Q_avg: float                # Mean actual heat transfer rate [W]
    C_h: float                  # Hot fluid capacity rate [W/K]
    C_c: float                  # Cold fluid capacity rate [W/K]
    C_min: float                # Minimum capacity rate [W/K]
    C_r: float                  # Capacity ratio [-]
    effectiveness: float        # Experimental effectiveness [-]
    Re_i: float                 # Reynolds number in inner pipe (hot fluid) [-]
    flow_regime_i: str          # 'Laminar' or 'Turbulent'
    Nu_i: float                 # Nusselt number in inner pipe [-]
    h_i: float                  # Convective heat transfer coefficient (inner) [W/m²·K]
    Re_o: float                 # Reynolds number in annulus (cold fluid) [-]
    flow_regime_o: str          # 'Laminar' or 'Turbulent'
    Nu_o: float                 # Nusselt number in annulus [-]
    h_o: float                  # Convective heat transfer coefficient (annulus) [W/m²·K]
    U_theo: float               # Theoretical overall heat transfer coefficient [W/m²·K]
    LMTD: float                 # Logarithmic Mean Temperature Difference [°C]
    U_exp: float                # Experimental overall heat transfer coefficient [W/m²·K]
    Q_theo: float               # Theoretical heat transfer rate Q = U_theo * As * LMTD [W]
    dev_U_pct: float            # Percentage deviation between U_exp and U_theo [%]
    dev_Q_pct: float            # Percentage deviation between Q_avg and Q_theo [%]


# ==============================================================================
# SECTION 1: CORE CAPACITY AND NTU CALCULATIONS
# ==============================================================================

def calc_capacitance_rates(
    mh: float,
    mc: float,
    cp_h: float = 4180.0,
    cp_c: float = 4180.0
) -> CapacitanceRates:
    r"""
    Calculate heat capacity rates and capacity ratio.

    Governing Equations:
        C_h = \dot{m}_h \cdot c_{p,h}
        C_c = \dot{m}_c \cdot c_{p,c}
        C_{min} = \min(C_h, C_c)
        C_{max} = \max(C_h, C_c)
        C_r = \frac{C_{min}}{C_{max}}

    Parameters
    ----------
    mh : float
        Hot fluid mass flow rate [kg/s]. Must be > 0.
    mc : float
        Cold fluid mass flow rate [kg/s]. Must be > 0.
    cp_h : float, default=4180.0
        Specific heat capacity of hot fluid [J/(kg·K)]. Must be > 0.
    cp_c : float, default=4180.0
        Specific heat capacity of cold fluid [J/(kg·K)]. Must be > 0.

    Returns
    -------
    CapacitanceRates
        Dataclass containing C_h, C_c, C_min, C_max, C_r, and min_fluid.
    """
    if mh <= 0 or mc <= 0:
        raise ValueError(f"Mass flow rates must be strictly positive. Got mh={mh}, mc={mc}")
    if cp_h <= 0 or cp_c <= 0:
        raise ValueError(f"Specific heats must be strictly positive. Got cp_h={cp_h}, cp_c={cp_c}")

    C_h = mh * cp_h
    C_c = mc * cp_c

    if C_h <= C_c:
        C_min = C_h
        C_max = C_c
        min_fluid = "hot"
    else:
        C_min = C_c
        C_max = C_h
        min_fluid = "cold"

    C_r = C_min / C_max if C_max > 0 else 0.0

    return CapacitanceRates(
        C_h=C_h,
        C_c=C_c,
        C_min=C_min,
        C_max=C_max,
        C_r=C_r,
        min_fluid=min_fluid
    )


def calc_ntu(UA: float, C_min: float) -> float:
    r"""
    Calculate Number of Transfer Units (NTU).

    Governing Equation:
        NTU = \frac{UA}{C_{min}}

    Parameters
    ----------
    UA : float
        Overall thermal conductance [W/K]. Must be >= 0.
    C_min : float
        Minimum heat capacity rate [W/K]. Must be > 0.

    Returns
    -------
    float
        Dimensionless Number of Transfer Units (NTU).
    """
    if UA < 0:
        raise ValueError(f"Overall UA must be non-negative. Got UA={UA}")
    if C_min <= 0:
        raise ValueError(f"C_min must be strictly positive. Got C_min={C_min}")
    return UA / C_min


def calc_q_max(C_min: float, Th_in: float, Tc_in: float) -> float:
    r"""
    Calculate maximum thermodynamically possible heat transfer rate.

    Governing Equation:
        Q_{max} = C_{min} \cdot (T_{h,in} - T_{c,in})

    Parameters
    ----------
    C_min : float
        Minimum heat capacity rate [W/K].
    Th_in : float
        Hot fluid inlet temperature [°C].
    Tc_in : float
        Cold fluid inlet temperature [°C].

    Returns
    -------
    float
        Maximum heat transfer rate [W].
    """
    return C_min * (Th_in - Tc_in)


# ==============================================================================
# SECTION 2: EFFECTIVENESS-NTU RELATIONS
# ==============================================================================

def calc_effectiveness_parallel(NTU: float, Cr: float) -> float:
    r"""
    Calculate effectiveness for Parallel Flow (co-current) heat exchanger.

    Governing Equation:
        \varepsilon = \frac{1 - \exp[-NTU \cdot (1 + C_r)]}{1 + C_r}

    Parameters
    ----------
    NTU : float
        Number of Transfer Units [-]. Must be >= 0.
    Cr : float
        Capacity ratio C_min / C_max [-]. Must be in [0, 1].

    Returns
    -------
    float
        Heat exchanger effectiveness \varepsilon \in [0, 1].
    """
    if NTU < 0:
        raise ValueError(f"NTU cannot be negative. Got NTU={NTU}")
    if Cr < 0 or Cr > 1.0001:
        raise ValueError(f"Capacity ratio Cr must be between 0 and 1. Got Cr={Cr}")

    exponent = -NTU * (1.0 + Cr)
    eps = (1.0 - np.exp(exponent)) / (1.0 + Cr)
    return float(np.clip(eps, 0.0, 1.0))


def calc_effectiveness_counter(NTU: float, Cr: float) -> float:
    r"""
    Calculate effectiveness for Counter Flow (counter-current) heat exchanger.

    Governing Equations:
        For C_r < 1:
            \varepsilon = \frac{1 - \exp[-NTU \cdot (1 - C_r)]}{1 - C_r \cdot \exp[-NTU \cdot (1 - C_r)]}

        For C_r = 1 (indeterminate limit via L'Hôpital's rule):
            \varepsilon = \frac{NTU}{1 + NTU}

    Parameters
    ----------
    NTU : float
        Number of Transfer Units [-]. Must be >= 0.
    Cr : float
        Capacity ratio C_min / C_max [-]. Must be in [0, 1].

    Returns
    -------
    float
        Heat exchanger effectiveness \varepsilon \in [0, 1].
    """
    if NTU < 0:
        raise ValueError(f"NTU cannot be negative. Got NTU={NTU}")
    if Cr < 0 or Cr > 1.0001:
        raise ValueError(f"Capacity ratio Cr must be between 0 and 1. Got Cr={Cr}")

    # Handle indeterminate case C_r = 1 (or extremely close)
    if abs(Cr - 1.0) < 1e-6:
        eps = NTU / (1.0 + NTU)
    else:
        exponent = -NTU * (1.0 - Cr)
        exp_term = np.exp(exponent)
        eps = (1.0 - exp_term) / (1.0 - Cr * exp_term)

    return float(np.clip(eps, 0.0, 1.0))


def calc_effectiveness_cross_unmixed(NTU: float, Cr: float) -> float:
    r"""
    Calculate effectiveness for Cross Flow with both fluids unmixed.

    Governing Equation:
        \varepsilon = 1 - \exp\left[ \frac{NTU^{0.22}}{C_r} \left( \exp(-C_r \cdot NTU^{0.78}) - 1 \right) \right]

    (Incropera et al., Table 11.3. Agrees with the exact series solution to
    within about 1-2 % over the range used here; see validation.py.)

    Edge cases handled:
        - When NTU = 0: \varepsilon = 0
        - When C_r = 0 (e.g. phase change / boiler / condenser):
            \lim_{C_r \to 0} \varepsilon = 1 - \exp(-NTU)

    Parameters
    ----------
    NTU : float
        Number of Transfer Units [-]. Must be >= 0.
    Cr : float
        Capacity ratio C_min / C_max [-]. Must be in [0, 1].

    Returns
    -------
    float
        Heat exchanger effectiveness \varepsilon \in [0, 1].
    """
    if NTU < 0:
        raise ValueError(f"NTU cannot be negative. Got NTU={NTU}")
    if Cr < 0 or Cr > 1.0001:
        raise ValueError(f"Capacity ratio Cr must be between 0 and 1. Got Cr={Cr}")

    if NTU == 0.0:
        return 0.0

    # Limit as Cr -> 0
    if Cr < 1e-6:
        eps = 1.0 - np.exp(-NTU)
        return float(np.clip(eps, 0.0, 1.0))

    # General both-unmixed cross-flow correlation
    inner_exp = np.exp(- (NTU ** 0.78) * Cr)
    outer_exponent = (NTU ** 0.22) / Cr * (inner_exp - 1.0)
    eps = 1.0 - np.exp(outer_exponent)

    return float(np.clip(eps, 0.0, 1.0))


def calc_effectiveness(arrangement: str, NTU: float, Cr: float) -> float:
    r"""
    Dispatch function for heat exchanger effectiveness by arrangement name.

    Parameters
    ----------
    arrangement : str
        One of 'parallel', 'counter', or 'cross'.
    NTU : float
        Number of Transfer Units [-].
    Cr : float
        Capacity ratio C_min / C_max [-].

    Returns
    -------
    float
        Effectiveness \varepsilon.
    """
    arr = arrangement.strip().lower()
    if arr == "parallel":
        return calc_effectiveness_parallel(NTU, Cr)
    elif arr == "counter":
        return calc_effectiveness_counter(NTU, Cr)
    elif arr in ("cross", "cross_flow", "crossflow"):
        return calc_effectiveness_cross_unmixed(NTU, Cr)
    else:
        raise ValueError(
            f"Unknown arrangement: '{arrangement}'. Supported: 'parallel', 'counter', 'cross'."
        )


# ==============================================================================
# SECTION 3: LOGARITHMIC MEAN TEMPERATURE DIFFERENCE (LMTD)
# ==============================================================================

def calc_lmtd_parallel(
    Th_in: float,
    Th_out: float,
    Tc_in: float,
    Tc_out: float
) -> float:
    r"""
    Calculate LMTD for Parallel Flow configuration.

    Governing Equations:
        \Delta T_1 = T_{h,in} - T_{c,in}
        \Delta T_2 = T_{h,out} - T_{c,out}
        LMTD = \frac{\Delta T_1 - \Delta T_2}{\ln(\Delta T_1 / \Delta T_2)}
        If \Delta T_1 = \Delta T_2, then LMTD = \Delta T_1 (pure arithmetic limit).

    Parameters
    ----------
    Th_in : float
        Hot fluid inlet temperature [°C].
    Th_out : float
        Hot fluid outlet temperature [°C].
    Tc_in : float
        Cold fluid inlet temperature [°C].
    Tc_out : float
        Cold fluid outlet temperature [°C].

    Returns
    -------
    float
        Logarithmic Mean Temperature Difference [°C or K].
    """
    dt1 = Th_in - Tc_in
    dt2 = Th_out - Tc_out

    if dt1 <= 0 or dt2 <= 0:
        raise ValueError(
            f"Unphysical terminal temperature differences for parallel flow: "
            f"ΔT1={dt1:.2f}°C, ΔT2={dt2:.2f}°C. Heat cannot flow against thermal gradient."
        )

    if abs(dt1 - dt2) < 1e-7:
        return dt1

    return (dt1 - dt2) / np.log(dt1 / dt2)


def calc_lmtd_counter(
    Th_in: float,
    Th_out: float,
    Tc_in: float,
    Tc_out: float
) -> float:
    r"""
    Calculate LMTD for Counter Flow configuration.

    Governing Equations:
        \Delta T_1 = T_{h,in} - T_{c,out}
        \Delta T_2 = T_{h,out} - T_{c,in}
        LMTD = \frac{\Delta T_1 - \Delta T_2}{\ln(\Delta T_1 / \Delta T_2)}
        If \Delta T_1 = \Delta T_2, then LMTD = \Delta T_1.

    Parameters
    ----------
    Th_in : float
        Hot fluid inlet temperature [°C].
    Th_out : float
        Hot fluid outlet temperature [°C].
    Tc_in : float
        Cold fluid inlet temperature [°C].
    Tc_out : float
        Cold fluid outlet temperature [°C].

    Returns
    -------
    float
        Logarithmic Mean Temperature Difference [°C or K].
    """
    dt1 = Th_in - Tc_out
    dt2 = Th_out - Tc_in

    if dt1 <= 0 or dt2 <= 0:
        raise ValueError(
            f"Unphysical terminal temperature differences for counter flow: "
            f"ΔT1={dt1:.2f}°C, ΔT2={dt2:.2f}°C. Temperature crossover detected."
        )

    if abs(dt1 - dt2) < 1e-7:
        return dt1

    return (dt1 - dt2) / np.log(dt1 / dt2)


# ==============================================================================
# SECTION 4: FULL HEAT EXCHANGER SOLVER
# ==============================================================================

def solve_heat_exchanger(
    Th_in: float,
    Tc_in: float,
    mh: float,
    mc: float,
    UA: float,
    cp_h: float = 4180.0,
    cp_c: float = 4180.0,
    arrangement: str = "parallel"
) -> SimulationResult:
    r"""
    Solve heat exchanger thermal performance via effectiveness-NTU method.

    Calculation Sequence:
        1. C_h = \dot{m}_h \cdot c_{p,h}, \quad C_c = \dot{m}_c \cdot c_{p,c}
        2. C_{min} = \min(C_h, C_c), \quad C_{max} = \max(C_h, C_c), \quad C_r = C_{min} / C_{max}
        3. NTU = UA / C_{min}
        4. Q_{max} = C_{min} \cdot (T_{h,in} - T_{c,in})
        5. \varepsilon = f_{arrangement}(NTU, C_r)
        6. Q = \varepsilon \cdot Q_{max}
        7. T_{h,out} = T_{h,in} - Q / C_h
        8. T_{c,out} = T_{c,in} + Q / C_c
        9. LMTD calculated for parallel & counter; note provided for cross flow.

    Parameters
    ----------
    Th_in : float
        Hot fluid inlet temperature [°C]. Must be > Tc_in.
    Tc_in : float
        Cold fluid inlet temperature [°C].
    mh : float
        Hot fluid mass flow rate [kg/s].
    mc : float
        Cold fluid mass flow rate [kg/s].
    UA : float
        Overall conductance [W/K].
    cp_h : float, default=4180.0
        Hot fluid specific heat [J/kg·K].
    cp_c : float, default=4180.0
        Cold fluid specific heat [J/kg·K].
    arrangement : str, default='parallel'
        'parallel', 'counter', or 'cross'.

    Returns
    -------
    SimulationResult
        Comprehensive dataclass with all parameters and temperatures.
    """
    if Th_in <= Tc_in:
        raise ValueError(
            f"Hot inlet temperature ({Th_in}°C) must be greater than cold inlet ({Tc_in}°C)."
        )

    rates = calc_capacitance_rates(mh, mc, cp_h, cp_c)
    NTU = calc_ntu(UA, rates.C_min)
    Q_max = calc_q_max(rates.C_min, Th_in, Tc_in)

    arr = arrangement.strip().lower()
    eps = calc_effectiveness(arr, NTU, rates.C_r)

    Q = eps * Q_max
    Th_out = Th_in - (Q / rates.C_h)
    Tc_out = Tc_in + (Q / rates.C_c)

    # LMTD calculations
    lmtd: Optional[float] = None
    lmtd_note: str = ""

    if arr == "parallel":
        arr_name = "Parallel Flow"
        try:
            lmtd = calc_lmtd_parallel(Th_in, Th_out, Tc_in, Tc_out)
            lmtd_note = "Exact LMTD from terminal differences (ΔT1 = Th,in - Tc,in; ΔT2 = Th,out - Tc,out)."
        except ValueError as err:
            lmtd = None
            lmtd_note = f"LMTD calculation warning: {err}"

    elif arr == "counter":
        arr_name = "Counter Flow"
        try:
            lmtd = calc_lmtd_counter(Th_in, Th_out, Tc_in, Tc_out)
            lmtd_note = "Exact LMTD from terminal differences (ΔT1 = Th,in - Tc,out; ΔT2 = Th,out - Tc,in)."
        except ValueError as err:
            lmtd = None
            lmtd_note = f"LMTD calculation warning: {err}"

    elif arr in ("cross", "cross_flow", "crossflow"):
        arr_name = "Cross Flow (Both Unmixed)"
        lmtd = None
        lmtd_note = (
            "Cross flow uses the both-unmixed effectiveness-NTU relation. "
            "In engineering practice, LMTD is computed via LMTD_counter with an empirical "
            "correction factor F (Q = F × UA × LMTD_counter) obtained from chart lookup. "
            "No synthetic or invented F values are applied here."
        )
    else:
        raise ValueError(f"Unknown arrangement '{arrangement}'")

    return SimulationResult(
        arrangement=arr,
        arrangement_name=arr_name,
        Th_in=Th_in,
        Tc_in=Tc_in,
        Th_out=Th_out,
        Tc_out=Tc_out,
        mh=mh,
        mc=mc,
        cp_h=cp_h,
        cp_c=cp_c,
        UA=UA,
        C_h=rates.C_h,
        C_c=rates.C_c,
        C_min=rates.C_min,
        C_max=rates.C_max,
        C_r=rates.C_r,
        NTU=NTU,
        Q_max=Q_max,
        effectiveness=eps,
        Q=Q,
        LMTD=lmtd,
        LMTD_note=lmtd_note
    )


def solve_all_arrangements(
    Th_in: float,
    Tc_in: float,
    mh: float,
    mc: float,
    UA: float,
    cp_h: float = 4180.0,
    cp_c: float = 4180.0
) -> Dict[str, SimulationResult]:
    r"""
    Solve heat exchanger thermal performance for Parallel, Counter, and Cross flow
    at identical operating inputs.

    Parameters
    ----------
    Th_in, Tc_in, mh, mc, UA, cp_h, cp_c:
        Identical parameters passed to solve_heat_exchanger.

    Returns
    -------
    Dict[str, SimulationResult]
        Dictionary keyed by 'parallel', 'counter', and 'cross'.
    """
    arrangements = ["parallel", "counter", "cross"]
    return {
        arr: solve_heat_exchanger(
            Th_in=Th_in,
            Tc_in=Tc_in,
            mh=mh,
            mc=mc,
            UA=UA,
            cp_h=cp_h,
            cp_c=cp_c,
            arrangement=arr
        )
        for arr in arrangements
    }


# ==============================================================================
# SECTION 5: TEMPERATURE PROFILES AND EFFECTIVENESS-NTU CURVES
# ==============================================================================

def generate_temperature_profiles(
    res: SimulationResult,
    num_points: int = 100
) -> Dict[str, np.ndarray]:
    r"""
    Generate temperature profiles as a function of cumulative heat transfer Q [W].

    Physics Principle:
        At steady state and constant specific heat, fluid enthalpy varies linearly
        with cumulative heat transferred q \in [0, Q]:
            T_h(q) = T_{h,in} - \frac{q}{C_h}

        For Parallel Flow:
            Both fluids enter at the same physical end (q = 0):
            T_c(q) = T_{c,in} + \frac{q}{C_c}

        For Counter Flow:
            Cold fluid enters at the opposite physical end (where q = Q for hot fluid)
            and leaves at the hot fluid entrance (q = 0):
            T_c(q) = T_{c,in} + \frac{Q - q}{C_c} = T_{c,out} - \frac{q}{C_c}
            At q = 0 (hot inlet): T_c = T_{c,out}
            At q = Q (hot outlet): T_c = T_{c,in}

        For Cross Flow:
            Depicts the 1D bulk stream-wise mean fluid temperature along the heat duty path:
            T_c(q) = T_{c,in} + \frac{q}{C_c}

    Parameters
    ----------
    res : SimulationResult
        Output of solve_heat_exchanger.
    num_points : int, default=100
        Number of discrete points along heat duty.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary with keys:
            'q': cumulative heat transfer [W] (from 0 to res.Q)
            'Th': hot fluid temperature [°C]
            'Tc': cold fluid temperature [°C]
    """
    q_vals = np.linspace(0.0, res.Q, num_points)
    Th_vals = res.Th_in - (q_vals / res.C_h)

    arr = res.arrangement.lower()
    if arr == "counter":
        # In counter flow, at hot entrance (q=0), cold fluid is at its hottest (Tc_out).
        # At hot exit (q=Q), cold fluid has just entered (Tc_in).
        Tc_vals = res.Tc_out - (q_vals / res.C_c)
    else:
        # Parallel & Cross flow 1D stream-wise bulk temperature
        Tc_vals = res.Tc_in + (q_vals / res.C_c)

    return {
        "q": q_vals,
        "Th": Th_vals,
        "Tc": Tc_vals
    }


def generate_ntu_effectiveness_curves(
    arrangement: str,
    cr_values: Optional[List[float]] = None,
    ntu_max: float = 5.0,
    num_points: int = 150
) -> Dict[str, Union[np.ndarray, Dict[float, np.ndarray]]]:
    r"""
    Generate effectiveness vs NTU curves across multiple capacity ratios C_r.

    Parameters
    ----------
    arrangement : str
        'parallel', 'counter', or 'cross'.
    cr_values : List[float], default=[0.0, 0.25, 0.5, 0.75, 1.0]
        Values of C_r to sweep.
    ntu_max : float, default=5.0
        Maximum NTU value.
    num_points : int, default=150
        Number of points in NTU vector.

    Returns
    -------
    Dict[str, Any]
        'ntu': array of NTU points from 0 to ntu_max
        'curves': dict mapping each Cr to an array of effectiveness values
    """
    if cr_values is None:
        cr_values = [0.0, 0.25, 0.50, 0.75, 1.00]

    ntu_vec = np.linspace(0.0, ntu_max, num_points)
    curves: Dict[float, np.ndarray] = {}

    for cr in cr_values:
        eps_vec = np.array([calc_effectiveness(arrangement, ntu, cr) for ntu in ntu_vec])
        curves[cr] = eps_vec

    return {
        "ntu": ntu_vec,
        "curves": curves
    }


# ==============================================================================
# SECTION 6: RVCE LAB RIG MODE (EXPERIMENTS 8 & 9)
# ==============================================================================

# ==============================================================================
# WATER PROPERTIES & LAMINAR CORRELATION (Lab manual procedure)
# ==============================================================================

# Saturated liquid water, Cengel & Ghajar, Heat and Mass Transfer, Table A-9.
# Columns: T [C], rho [kg/m3], cp [J/kg K], k [W/m K], mu [Pa s], Pr [-]
_WATER_TABLE = np.array([
    [10.0, 999.7, 4194.0, 0.580, 1.307e-3, 9.45],
    [15.0, 999.1, 4185.0, 0.589, 1.138e-3, 8.09],
    [20.0, 998.0, 4182.0, 0.598, 1.002e-3, 7.01],
    [25.0, 997.0, 4180.0, 0.607, 0.891e-3, 6.14],
    [30.0, 996.0, 4178.0, 0.615, 0.798e-3, 5.42],
    [35.0, 994.0, 4178.0, 0.623, 0.720e-3, 4.83],
    [40.0, 992.1, 4179.0, 0.631, 0.653e-3, 4.32],
    [45.0, 990.1, 4180.0, 0.637, 0.596e-3, 3.91],
    [50.0, 988.1, 4181.0, 0.644, 0.547e-3, 3.55],
    [55.0, 985.2, 4183.0, 0.649, 0.504e-3, 3.25],
    [60.0, 983.3, 4185.0, 0.654, 0.467e-3, 2.99],
    [65.0, 980.4, 4187.0, 0.659, 0.433e-3, 2.75],
    [70.0, 977.5, 4190.0, 0.663, 0.404e-3, 2.55],
    [75.0, 974.7, 4193.0, 0.667, 0.378e-3, 2.38],
    [80.0, 971.8, 4197.0, 0.670, 0.355e-3, 2.22],
    [90.0, 965.3, 4206.0, 0.675, 0.315e-3, 1.96],
])


def water_properties(T: float) -> Dict[str, float]:
    """
    Thermo-physical properties of liquid water at temperature T [C], linearly
    interpolated from Cengel & Ghajar Table A-9 (the "data handbook" step of
    the lab manual). Returns rho, cp, k, mu, nu (kinematic) and Pr.
    """
    t = _WATER_TABLE[:, 0]
    T = float(np.clip(T, t[0], t[-1]))
    rho, cp, k, mu, pr = (float(np.interp(T, t, _WATER_TABLE[:, i])) for i in range(1, 6))
    return {"T": T, "rho": rho, "cp": cp, "k": k, "mu": mu, "nu": mu / rho, "Pr": pr}


def calc_nu_laminar_hausen(Re: float, Pr: float, d: float, L: float) -> float:
    r"""
    Laminar Nusselt number with developing-flow (Hausen) correction, as printed
    in the RVCE lab manual (Exp 8/9):

        Nu = 3.66 + 0.0668 (d/L) Re Pr / (1 + 0.04 [(d/L) Re Pr]^{2/3})
    """
    gz = (d / L) * Re * Pr
    return 3.66 + (0.0668 * gz) / (1.0 + 0.04 * gz ** (2.0 / 3.0))



def calc_lab_rig_analysis(
    Th_in: float,
    Th_out: float,
    Tc_in: float,
    Tc_out: float,
    mh: float,
    mc: float,
    arrangement: str = "parallel",
    d_inner: float = 0.0127,    # 12.7 mm inner pipe inside diameter [m]
    d_outer: float = 0.0250,    # 25.0 mm outer pipe inside diameter [m]
    length: float = 1.000,      # 1000 mm effective heat transfer length [m]
    # Hot water properties at bulk mean temperature (editable)
    rho_h: float = 998.0,       # [kg/m³]
    mu_h: float = 0.0008,       # Dynamic viscosity [N·s/m² or Pa·s]
    pr_h: float = 5.4,          # Prandtl number [-]
    cp_h: float = 4180.0,       # [J/kg·K]
    k_h: float = 0.62,          # Thermal conductivity [W/m·K]
    # Cold water properties at bulk mean temperature (editable)
    rho_c: float = 998.0,       # [kg/m³]
    mu_c: float = 0.0010,       # Dynamic viscosity [N·s/m² or Pa·s]
    pr_c: float = 7.0,          # Prandtl number [-]
    cp_c: float = 4180.0,       # [J/kg·K]
    k_c: float = 0.60           # Thermal conductivity [W/m·K]
) -> LabRigResult:
    r"""
    Analyze concentric tube-in-tube heat exchanger mirroring the RVCE Lab Manual
    (Experiment 8: Parallel Flow, Experiment 9: Counter Flow).

    Rig Specifications (from RVCE Heat Transfer Lab Manual):
        - Inner tube inner diameter d_i = 12.7 mm (0.0127 m)
        - Outer tube inner diameter D_i = 25.0 mm (0.025 m)
        - Test section length L = 1000 mm (1.0 m)
        - Surface area A_{s,i} = \pi \cdot d_i \cdot L
        - Hot fluid flows through the inner copper tube (cooling)
        - Cold fluid flows through the annulus (heating)

    Calculation Procedure:
        1. Bulk mean temperatures:
           T_{bm,h} = (T_{h,in} + T_{h,out}) / 2
           T_{bm,c} = (T_{c,in} + T_{c,out}) / 2
        2. Heat transfer rates:
           Q_h = \dot{m}_h \cdot c_{p,h} \cdot (T_{h,in} - T_{h,out})
           Q_c = \dot{m}_c \cdot c_{p,c} \cdot (T_{c,out} - T_{c,in})
           Q_{avg} = (Q_h + Q_c) / 2
        3. Effectiveness:
           \varepsilon = \frac{Q_{avg}}{C_{min} \cdot (T_{h,in} - T_{c,in})}
        4. Inner tube hydrodynamics & Nusselt number (hot fluid cooling):
           Flow area A_{c,i} = \frac{\pi}{4} d_i^2
           Velocity v_i = \dot{m}_h / (\rho_h A_{c,i})
           Re_i = \frac{\rho_h v_i d_i}{\mu_h} = \frac{4 \dot{m}_h}{\pi d_i \mu_h}
           If Re_i < 2300 (Laminar, Hausen): Nu_i = 3.66 + 0.0668 Gz / (1 + 0.04 Gz^{2/3}), Gz = (d_i/L) Re Pr
           If Re_i >= 2300 (Turbulent Dittus-Boelter, cooling hot fluid, n=0.3):
               Nu_i = 0.023 \cdot Re_i^{0.8} \cdot Pr_h^{0.3}
           h_i = Nu_i \cdot k_h / d_i
        5. Annulus hydrodynamics & Nusselt number (cold fluid heating):
           Hydraulic diameter D_h = D_i - d_o \approx D_i - d_i
           Annulus flow area A_{c,o} = \frac{\pi}{4} (D_i^2 - d_i^2)
           Velocity v_o = \dot{m}_c / (\rho_c A_{c,o})
           Re_o = \frac{\rho_c v_o D_h}{\mu_c} = \frac{4 \dot{m}_c}{\pi (D_i + d_i) \mu_c}
           If Re_o < 2300 (Laminar, Hausen): same form with D_h in place of d_i
           If Re_o >= 2300 (Turbulent Dittus-Boelter, heating cold fluid, n=0.4):
               Nu_o = 0.023 \cdot Re_o^{0.8} \cdot Pr_c^{0.4}
           h_o = Nu_o \cdot k_c / D_h
        6. Overall theoretical heat transfer coefficient:
           1 / U_{theo} = 1 / h_i + 1 / h_o \implies U_{theo} = (h_i \cdot h_o) / (h_i + h_o)
        7. LMTD & Experimental overall coefficient:
           Q_{avg} = U_{exp} \cdot A_s \cdot LMTD \implies U_{exp} = \frac{Q_{avg}}{A_s \cdot LMTD}
           Q_{theo} = U_{theo} \cdot A_s \cdot LMTD

    Parameters
    ----------
    Th_in, Th_out, Tc_in, Tc_out : float
        Measured rig temperatures [°C].
    mh, mc : float
        Measured mass flow rates [kg/s].
    arrangement : str
        'parallel' or 'counter'.
    d_inner : float, default=0.0127 [m]
    d_outer : float, default=0.0250 [m]
    length : float, default=1.000 [m]
    Properties : editable floats for rho, mu, Pr, cp, k for both streams.

    Returns
    -------
    LabRigResult
        All computed hydrodynamics, convective coefficients, LMTD, and U values.
    """
    arr = arrangement.strip().lower()
    if arr not in ("parallel", "counter"):
        raise ValueError(
            f"Lab rig mode strictly supports 'parallel' (Exp 8) and 'counter' (Exp 9). "
            f"Got: '{arrangement}'. Cross flow is not physically present in the RVCE rig."
        )

    # 1. Bulk mean temperatures
    T_bm_h = (Th_in + Th_out) / 2.0
    T_bm_c = (Tc_in + Tc_out) / 2.0

    # 2. Heat transfer rates
    Q_h = mh * cp_h * (Th_in - Th_out)
    Q_c = mc * cp_c * (Tc_out - Tc_in)
    Q_avg = (Q_h + Q_c) / 2.0

    # 3. Capacity rates and effectiveness
    rates = calc_capacitance_rates(mh, mc, cp_h, cp_c)
    Q_max = rates.C_min * (Th_in - Tc_in)
    eps = (Q_avg / Q_max) if Q_max > 0 else 0.0
    eps = float(np.clip(eps, 0.0, 1.0))

    # 4. Geometry and Surface Area
    A_s = np.pi * d_inner * length  # Inside surface area [m²]

    # Inner tube (hot fluid)
    flow_area_i = (np.pi / 4.0) * (d_inner ** 2)
    v_i = mh / (rho_h * flow_area_i)
    Re_i = (rho_h * v_i * d_inner) / mu_h

    if Re_i < 2300:
        flow_regime_i = "Laminar"
        # Lab manual (Hausen, developing laminar flow)
        Nu_i = calc_nu_laminar_hausen(Re_i, pr_h, d_inner, length)
    else:
        flow_regime_i = "Turbulent"
        # Cooling exponent n = 0.3
        Nu_i = 0.023 * (Re_i ** 0.8) * (pr_h ** 0.3)

    h_i = (Nu_i * k_h) / d_inner

    # Annulus (cold fluid)
    # Hydraulic diameter D_h = D_i - d_o
    D_h = d_outer - d_inner
    flow_area_o = (np.pi / 4.0) * (d_outer ** 2 - d_inner ** 2)
    v_o = mc / (rho_c * flow_area_o)
    Re_o = (rho_c * v_o * D_h) / mu_c

    if Re_o < 2300:
        flow_regime_o = "Laminar"
        # Lab manual (Hausen, developing laminar flow, hydraulic diameter)
        Nu_o = calc_nu_laminar_hausen(Re_o, pr_c, D_h, length)
    else:
        flow_regime_o = "Turbulent"
        # Heating exponent n = 0.4
        Nu_o = 0.023 * (Re_o ** 0.8) * (pr_c ** 0.4)

    h_o = (Nu_o * k_c) / D_h

    # 5. Theoretical U
    U_theo = (h_i * h_o) / (h_i + h_o)

    # 6. LMTD
    if arr == "parallel":
        lmtd = calc_lmtd_parallel(Th_in, Th_out, Tc_in, Tc_out)
    else:
        lmtd = calc_lmtd_counter(Th_in, Th_out, Tc_in, Tc_out)

    # 7. Experimental U & Theoretical Q
    U_exp = Q_avg / (A_s * lmtd) if (A_s * lmtd) > 0 else 0.0
    Q_theo = U_theo * A_s * lmtd

    # 8. Deviations
    dev_U_pct = ((U_exp - U_theo) / U_theo) * 100.0 if U_theo > 0 else 0.0
    dev_Q_pct = ((Q_avg - Q_theo) / Q_theo) * 100.0 if Q_theo > 0 else 0.0

    return LabRigResult(
        arrangement=arr,
        Th_in=Th_in,
        Th_out=Th_out,
        Tc_in=Tc_in,
        Tc_out=Tc_out,
        mh=mh,
        mc=mc,
        T_bm_h=T_bm_h,
        T_bm_c=T_bm_c,
        Q_h=Q_h,
        Q_c=Q_c,
        Q_avg=Q_avg,
        C_h=rates.C_h,
        C_c=rates.C_c,
        C_min=rates.C_min,
        C_r=rates.C_r,
        effectiveness=eps,
        Re_i=Re_i,
        flow_regime_i=flow_regime_i,
        Nu_i=Nu_i,
        h_i=h_i,
        Re_o=Re_o,
        flow_regime_o=flow_regime_o,
        Nu_o=Nu_o,
        h_o=h_o,
        U_theo=U_theo,
        LMTD=lmtd,
        U_exp=U_exp,
        Q_theo=Q_theo,
        dev_U_pct=dev_U_pct,
        dev_Q_pct=dev_Q_pct
    )


# ==============================================================================
# CROSS FLOW (AIR-WATER FINNED-TUBE) VIRTUAL RIG
# ==============================================================================
# The RVCE laboratory has concentric-tube rigs only. The cross flow bench is a
# virtual extension: a single-pass radiator core (both fluids unmixed) in a
# 250 x 250 mm air duct, fed with hot water by the same instant geyser.

CROSS_RIG: Dict[str, float] = {
    "duct_w": 0.250, "duct_h": 0.250,          # duct / core frontal size [m]
    "depth": 0.040,                            # core depth in air direction [m]
    "n_tubes": 12,                             # flat tubes, water flows vertically
    "tube_a": 0.0016, "tube_b": 0.036,         # tube internal gap x width [m]
    "tube_len": 0.250,                         # tube (water path) length [m]
    "tube_t_out": 0.0020,                      # tube outer thickness [m]
    "fin_pitch": 0.0020, "fin_t": 0.0001,      # plain aluminium fins [m]
    "k_fin": 200.0,                            # fin conductivity [W/m K]
}


def _cross_geometry() -> Dict[str, float]:
    g = CROSS_RIG
    n = g["n_tubes"]
    tube_pitch = g["duct_w"] / n
    gap = tube_pitch - g["tube_t_out"]                       # air gap between tubes
    fins_per_gap = g["duct_h"] / g["fin_pitch"]
    A_fin = 2.0 * gap * g["depth"] * fins_per_gap * n         # both faces of every fin
    A_tube_out = n * 2.0 * g["depth"] * g["duct_h"]
    s_ch = g["fin_pitch"] - g["fin_t"]                        # channel spacing
    Dh_air = 2.0 * s_ch * gap / (s_ch + gap)
    sigma = (gap / tube_pitch) * (s_ch / g["fin_pitch"])     # free-flow / frontal area
    a, b = g["tube_a"], g["tube_b"]
    Dh_w = 2.0 * a * b / (a + b)
    A_w = n * 2.0 * (a + b) * g["tube_len"]
    return {"gap": gap, "A_fin": A_fin, "A_air": A_fin + A_tube_out, "Dh_air": Dh_air,
            "sigma": sigma, "Dh_w": Dh_w, "A_w": A_w, "Ac_w": n * a * b,
            "A_duct": g["duct_w"] * g["duct_h"]}


CROSS_GEOM = _cross_geometry()

# Dry air at 1 atm, Cengel & Ghajar Table A-15. Columns: T, rho, cp, k, mu, Pr
_AIR_TABLE = np.array([
    [10.0, 1.246, 1006.0, 0.02439, 1.778e-5, 0.7336],
    [20.0, 1.204, 1007.0, 0.02514, 1.825e-5, 0.7309],
    [25.0, 1.184, 1007.0, 0.02551, 1.849e-5, 0.7296],
    [30.0, 1.164, 1007.0, 0.02588, 1.872e-5, 0.7282],
    [35.0, 1.145, 1007.0, 0.02625, 1.895e-5, 0.7268],
    [40.0, 1.127, 1007.0, 0.02662, 1.918e-5, 0.7255],
    [50.0, 1.092, 1007.0, 0.02735, 1.963e-5, 0.7228],
    [60.0, 1.059, 1007.0, 0.02808, 2.008e-5, 0.7202],
])


def air_properties(T: float) -> Dict[str, float]:
    """Dry air properties at T [C] (Cengel & Ghajar Table A-15, interpolated)."""
    t = _AIR_TABLE[:, 0]
    T = float(np.clip(T, t[0], t[-1]))
    rho, cp, k, mu, pr = (float(np.interp(T, t, _AIR_TABLE[:, i])) for i in range(1, 6))
    return {"T": T, "rho": rho, "cp": cp, "k": k, "mu": mu, "nu": mu / rho, "Pr": pr}


def calc_nu_parallel_plates(Re: float, Pr: float, Dh: float, L: float) -> float:
    r"""
    Laminar flow between parallel plates, thermally developing (Cengel & Ghajar):
        Nu = 7.54 + 0.03 (Dh/L) Re Pr / (1 + 0.016 [(Dh/L) Re Pr]^{2/3})
    Dittus-Boelter is used above Re = 2300.
    """
    if Re >= 2300:
        return 0.023 * Re ** 0.8 * Pr ** 0.4
    gz = (Dh / L) * Re * Pr
    return 7.54 + 0.03 * gz / (1.0 + 0.016 * gz ** (2.0 / 3.0))


def calc_crossflow_rig_theory(m_w: float, m_a: float, T_w: float, T_a: float) -> Dict[str, float]:
    """
    Theoretical UA of the virtual cross flow radiator core.

    Air side : fin channels treated as parallel plates, h_a from Nu above,
               straight-fin efficiency eta_f = tanh(mL)/(mL), m = sqrt(2h/(k t)),
               L = half the gap between tubes; overall surface efficiency
               eta_o = 1 - (A_fin/A_air)(1 - eta_f).
    Water side: flat tubes treated as parallel plates.
    1/UA = 1/(eta_o h_a A_air) + 1/(h_w A_w)   (thin metal wall neglected)
    """
    g, G = CROSS_RIG, CROSS_GEOM
    pa, pw = air_properties(T_a), water_properties(T_w)
    V_core = m_a / (pa["rho"] * G["A_duct"] * G["sigma"])
    Re_a = pa["rho"] * V_core * G["Dh_air"] / pa["mu"]
    Nu_a = calc_nu_parallel_plates(Re_a, pa["Pr"], G["Dh_air"], g["depth"])
    h_a = Nu_a * pa["k"] / G["Dh_air"]
    mL = np.sqrt(2.0 * h_a / (g["k_fin"] * g["fin_t"])) * (G["gap"] / 2.0)
    eta_f = float(np.tanh(mL) / mL) if mL > 0 else 1.0
    eta_o = 1.0 - (G["A_fin"] / G["A_air"]) * (1.0 - eta_f)
    v_w = m_w / (pw["rho"] * G["Ac_w"])
    Re_w = pw["rho"] * v_w * G["Dh_w"] / pw["mu"]
    Nu_w = calc_nu_parallel_plates(Re_w, pw["Pr"], G["Dh_w"], g["tube_len"])
    h_w = Nu_w * pw["k"] / G["Dh_w"]
    UA = 1.0 / (1.0 / (eta_o * h_a * G["A_air"]) + 1.0 / (h_w * G["A_w"]))
    return {"V_core": V_core, "Re_a": Re_a, "Nu_a": Nu_a, "h_a": h_a, "mL": mL, "eta_f": eta_f,
            "eta_o": eta_o, "v_w": v_w, "Re_w": Re_w, "Nu_w": Nu_w, "h_w": h_w, "UA": UA,
            "A_air": G["A_air"], "A_w": G["A_w"]}


def invert_ntu_cross_unmixed(eps: float, Cr: float) -> float:
    """NTU that gives effectiveness eps for cross flow, both fluids unmixed (bisection)."""
    hi = 50.0
    if not (0.0 < eps < calc_effectiveness_cross_unmixed(hi, Cr)):
        raise ValueError(f"Effectiveness {eps:.3f} is outside the range reachable in cross flow at Cr = {Cr:.3f}.")
    lo = 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if calc_effectiveness_cross_unmixed(mid, Cr) < eps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_crossflow_grid(Thi: float, Tci: float, C_w: float, C_a: float, UA: float, n: int = 24):
    """
    Finite-volume solution of a single-pass cross flow core, both fluids unmixed.
    Water flows down the columns, air flows along the rows. Returns
    (Tw_out_mean, Ta_out_mean, Tw_field, Ta_field).
    """
    ua, cw, ca = UA / n ** 2, C_w / n, C_a / n
    Tw = np.full(n, Thi, dtype=float)          # water entering each column (top)
    Tw_field = np.zeros((n, n)); Ta_field = np.zeros((n, n))
    Ta_out = np.zeros(n)
    for j in range(n):                         # rows, top to bottom
        ta = Tci
        for i in range(n):                     # columns, air left to right
            q = ua * (Tw[i] - ta) / (1.0 + 0.5 * ua * (1.0 / cw + 1.0 / ca))
            Tw[i] -= q / cw
            ta += q / ca
            Tw_field[j, i] = Tw[i]; Ta_field[j, i] = ta
        Ta_out[j] = ta
    return float(Tw.mean()), float(Ta_out.mean()), Tw_field, Ta_field


# ==============================================================================
# SECTION 7: VALIDATION BENCHMARK RUNNER
# ==============================================================================

BENCHMARK_INPUTS = {
    "UA": 1000.0,
    "Th_in": 90.0,
    "mh": 0.1,
    "Tc_in": 25.0,
    "mc": 0.2,
    "cp_h": 4180.0,
    "cp_c": 4180.0,
}

BENCHMARK_EXPECTED = {
    "parallel": {
        "effectiveness": 0.648,
        "Q": 17613.0,
        "Th_out": 47.9,
        "Tc_out": 46.1,
    },
    "counter": {
        "effectiveness": 0.822,
        "Q": 22331.0,
        "Th_out": 36.6,
        "Tc_out": 51.7,
    },
    "cross": {
        # Reference: exact series solution for cross flow, both fluids unmixed
        # (Mason; Incropera Sec. 11.4), independent of the closed-form relation.
        "effectiveness": 0.7733,
        "Q": 21011.8,
        "Th_out": 39.73,
        "Tc_out": 50.13,
    },
}


def run_benchmark_validation(max_dev_pct: float = 1.5) -> Dict[str, Any]:
    r"""
    Execute benchmark validation against the user's specification.

    Tolerance: All computed values must be within max_dev_pct (default 1.5%).

    Returns
    -------
    Dict[str, Any]
        Dictionary with per-arrangement comparison, percentage deviations,
        and overall pass/fail boolean status.
    """
    results: Dict[str, Any] = {}
    all_passed = True

    for arr, expected in BENCHMARK_EXPECTED.items():
        sim = solve_heat_exchanger(
            Th_in=BENCHMARK_INPUTS["Th_in"],
            Tc_in=BENCHMARK_INPUTS["Tc_in"],
            mh=BENCHMARK_INPUTS["mh"],
            mc=BENCHMARK_INPUTS["mc"],
            UA=BENCHMARK_INPUTS["UA"],
            cp_h=BENCHMARK_INPUTS["cp_h"],
            cp_c=BENCHMARK_INPUTS["cp_c"],
            arrangement=arr
        )

        metrics = {}
        arr_passed = True

        for key in ["effectiveness", "Q", "Th_out", "Tc_out"]:
            exp_val = expected[key]
            calc_val = getattr(sim, key)
            dev_pct = abs(calc_val - exp_val) / exp_val * 100.0
            passed = dev_pct <= max_dev_pct

            metrics[key] = {
                "expected": exp_val,
                "calculated": calc_val,
                "deviation_pct": dev_pct,
                "passed": passed
            }
            if not passed:
                arr_passed = False
                all_passed = False

        results[arr] = {
            "name": sim.arrangement_name,
            "passed": arr_passed,
            "metrics": metrics,
            "sim_result": sim
        }

    return {
        "overall_passed": all_passed,
        "max_dev_pct": max_dev_pct,
        "arrangements": results
    }
