# Heat Transfer Virtual Laboratory (ME353IA)
## Development of a Virtual Laboratory Module for Comparative Analysis of Parallel, Counter and Cross Flow Heat Exchangers

**Department of Mechanical Engineering**  
**R.V. College of Engineering (RVCE), Bengaluru — 560059**  
**Course:** Heat Transfer Lab (ME353IA) — Experiential Learning (EL) Component  
**Group No.:** Group No. 2  

**▶ Live app: [rvce-hx-vlab.streamlit.app](https://rvce-hx-vlab.streamlit.app/)** (no install needed; runs in any browser, best on a laptop or tablet in landscape)

---

## 1. Project Aim & Objectives
This virtual laboratory module is developed to provide mechanical engineering students and lab instructors with a mathematically rigorous, interactive, and transparent simulation environment for:
1. **Direct First-Principles Simulation:** Direct numerical evaluation of Logarithmic Mean Temperature Difference (LMTD) and Number of Transfer Units (effectiveness-NTU) formulations without black-box approximations or machine learning.
2. **Side-by-Side Comparative Analysis:** Evaluating **Parallel Flow**, **Counter Flow**, and **Cross Flow (both fluids unmixed)** heat exchangers under strictly identical operating temperatures, flow rates, and thermal conductance ($UA$).
3. **RVCE Lab Rig Integration:** Seamlessly mirroring the calculation procedures of Experiments 8 & 9 from the RVCE Heat Transfer Laboratory Manual for a concentric tube (tube-in-tube: $d_i = 12.7\text{ mm}$, $D_i = 25.0\text{ mm}$, $L = 1000\text{ mm}$) heat exchanger with Dittus-Boelter boundary layer correlations.
4. **Instant Web Accessibility:** Zero-install, cloud-deployable platform enabling lab evaluations from any smartphone, tablet, or PC browser.

---

## 1A. Virtual Lab Experiment (interactive bench)

The first tab is a working replica of the RVCE parallel/counter flow bench (Experiments 8 & 9), drawn from the lab's own rig:
- **Apparatus:** the panel with brass nameplate, cold and hot water rotameters (0–2 LPM) with needle valves, the digital temperature indicator, the 8-channel selector, MAINS/HEATER lamps and the CONSOLE/HEATER cam switches. Also the spec plate, the 3 kW instant geyser (HEATING/CUTOFF lamps), the wall MCB and the supply tap. The rope-lagged tube-in-tube exchanger has flanges, thermocouples T1–T6 and four ball valves (V1–V4) that select parallel or counter flow.
- **Live rig behaviour:** geyser warm-up with a thermostat (≈60 °C) and line and exchanger transport lags. Readings drift to steady state. Thermocouples carry calibration offsets and noise, and the display reads to 0.1 °C. A safety cut-out trips if the heater runs without water. Time acceleration runs at 1×, 5×, 20× or 60×.
- **Visualisation:** a cutaway view of the annulus and inner tube, coloured by local temperature with moving flow arrows. Flow-path overlay, hover identification of every component, a data logger (T1–T6 trends) and a stopwatch.
- **Guided procedure:** the lab manual procedure as a live checklist that ticks itself off as the student operates the bench, plus the valve chart.
- **Lab notebook → observation table:** students copy readings off the indicator (channel by channel) and the rotameter floats. Each recorded trial is worked through the lab manual calculation sheet (sections A–I). Water properties come at bulk mean temperatures (Çengel Table A-9); Re, Nu, hᵢ, hₒ and U follow, with U<sub>exp</sub> compared against U<sub>theory</sub>, plus graphs and an auto-generated result and inference.

The rig model uses the same correlations as `heat_exchanger.calc_lab_rig_analysis`: Dittus–Boelter for turbulent flow, and the manual's Hausen developing-flow correlation for laminar flow. So U<sub>exp</sub> from virtual readings agrees with U<sub>theory</sub> to within a few percent (sensor noise).

### Cross flow bench (virtual extension)

The RVCE laboratory has concentric-tube rigs only. A second bench tab therefore adds an air–water cross flow rig, so all three arrangements can be tested hands-on. It reuses the same console hardware: MCB, geyser, rotameter, temperature indicator, channel selector, lamps and cam switches.
- **Apparatus:** a galvanised 250 × 250 mm duct with a bell-mouth intake, and a radiator core (12 flat tubes, 1.6 × 36 mm, aluminium plate fins at 2 mm pitch, 250 × 250 × 40 mm) between header tanks, seen through an acrylic window. An axial blower with a speed regulator draws the air, and a hot-wire anemometer probe feeds a green velocity display. Thermocouples: T1 water in, T2 water out, T3 air in, T4 air out (a 3-point averaging rake), T5 ambient.
- **Model:** a finite-volume grid solution of the unmixed–unmixed core (10 × 10 cells on the bench, 40 × 40 for the theory column) with first-order sensor lags. Air side: laminar developing flow between parallel plates (Nu = 7.54 + 0.03 Gz / (1 + 0.016 Gz<sup>2/3</sup>)), with fin efficiency tanh(mL)/mL. Water side: the same correlation in the flat tubes. UA ≈ 95–105 W/K, so NTU is about 1–1.5, roughly ten times the concentric rig's.
- **Calculation sheet (A–I):**
  - Q<sub>w</sub>, Q<sub>a</sub> (air ṁ = ρ(T3)·V·A<sub>duct</sub>), C<sub>min</sub>, C<sub>r</sub> and ε.
  - NTU by inverting the cross flow ε–NTU relation; UA and U<sub>air</sub>.
  - Counterflow-basis LMTD, P, R and the correction factor F = Q/(UA·ΔT<sub>lm,cf</sub>).
  - Theoretical h<sub>a</sub>, η<sub>f</sub>, η<sub>o</sub>, h<sub>w</sub> and UA, and the predicted ε, outlet temperatures and F.
  - Plots of ε and UA against air velocity, and F against P with theoretical F curves.
- **Three-arrangement comparison:** every trial from both benches is placed on the ε–NTU chart against its own theoretical curve. A grouped bar chart then shows what parallel, cross and counter flow would give at each trial's measured NTU and C<sub>r</sub>.

Files: `components/hx_bench/index.html` (both benches in one dependency-free Streamlit component; the `rig` argument selects `concentric` or `cross`, and opening the file directly with `?rig=cross` runs it standalone) and `virtual_lab.py` (tab layout and calculation sheets). The cross rig geometry and theory are in `heat_exchanger.py` (`CROSS_RIG`, `calc_crossflow_rig_theory`, `invert_ntu_cross_unmixed`, `solve_crossflow_grid`, `air_properties`).

---

## 2. Theoretical Framework & Governing Physics

### 2.1 Heat Capacity Rates & Capacity Ratio
$$\dot{C}_h = \dot{m}_h \cdot c_{p,h}, \quad \dot{C}_c = \dot{m}_c \cdot c_{p,c}$$
$$C_{min} = \min(C_h, C_c), \quad C_{max} = \max(C_h, C_c), \quad C_r = \frac{C_{min}}{C_{max}}$$

### 2.2 Number of Transfer Units (NTU) & Maximum Heat Duty
$$NTU = \frac{UA}{C_{min}}, \quad Q_{max} = C_{min} (T_{h,in} - T_{c,in})$$

### 2.3 Effectiveness-NTU Relations
- **Parallel Flow (Co-current):**
  $$\varepsilon = \frac{1 - \exp[-NTU \cdot (1 + C_r)]}{1 + C_r}$$

- **Counter Flow (Counter-current):**
  $$\varepsilon = \frac{1 - \exp[-NTU \cdot (1 - C_r)]}{1 - C_r \cdot \exp[-NTU \cdot (1 - C_r)]} \quad (C_r < 1)$$
  $$\varepsilon = \frac{NTU}{1 + NTU} \quad (C_r = 1)$$

- **Cross Flow (Both Fluids Unmixed):**
  $$\varepsilon = 1 - \exp\left[ \frac{NTU^{0.22}}{C_r} \left( \exp(-C_r \cdot NTU^{0.78}) - 1 \right) \right]$$

### 2.4 Actual Duty & Stream Outlets
$$Q = \varepsilon \cdot Q_{max}$$
$$T_{h,out} = T_{h,in} - \frac{Q}{C_h}, \quad T_{c,out} = T_{c,in} + \frac{Q}{C_c}$$

### 2.5 Logarithmic Mean Temperature Difference (LMTD)
$$LMTD = \frac{\Delta T_1 - \Delta T_2}{\ln(\Delta T_1 / \Delta T_2)}$$
- **Parallel Flow:** $\Delta T_1 = T_{h,in} - T_{c,in}$, $\Delta T_2 = T_{h,out} - T_{c,out}$
- **Counter Flow:** $\Delta T_1 = T_{h,in} - T_{c,out}$, $\Delta T_2 = T_{h,out} - T_{c,in}$
- **Cross Flow Note:** Cross flow uses the both-unmixed $\varepsilon$-NTU relation directly; empirical chart correction factors ($F$) are the standard cross-check and are not synthetically invented.

### 2.6 RVCE Concentric Tube Rig Hydrodynamics (Exp 8 & 9)
- Inner pipe inside diameter: $d_i = 12.7\text{ mm}$
- Annulus inside diameter: $D_i = 25.0\text{ mm}$
- Active heat transfer length: $L = 1000\text{ mm}$
- Inside surface area: $A_s = \pi d_i L = 0.0399\text{ m}^2$
- **Reynolds Numbers:**
  $$Re_i = \frac{4 \dot{m}_h}{\pi d_i \mu_h}, \quad Re_o = \frac{4 \dot{m}_c}{\pi (D_i + d_i) \mu_c}$$
- **Nusselt Number Correlations:**
  - Laminar ($Re < 2300$, lab manual / Hausen): $Nu = 3.66 + \dfrac{0.0668\,(d/L)\,Re\,Pr}{1 + 0.04\,[(d/L)\,Re\,Pr]^{2/3}}$
  - Turbulent ($Re \ge 2300$, Dittus-Boelter):
    $$Nu_i = 0.023 \cdot Re_i^{0.8} \cdot Pr_h^{0.3} \quad (\text{cooling hot fluid, } n = 0.3)$$
    $$Nu_o = 0.023 \cdot Re_o^{0.8} \cdot Pr_c^{0.4} \quad (\text{heating cold fluid, } n = 0.4)$$
- **Overall Heat Transfer Coefficients:**
  $$\frac{1}{U_{theo}} = \frac{1}{h_i} + \frac{1}{h_o}, \quad U_{exp} = \frac{Q_{avg}}{A_s \cdot LMTD}$$

---

## 3. Project Architecture

The software is structured with strict separation between physics and UI:
```
d:/5th sem/HT EL/
├── heat_exchanger.py           # Pure analytical physics module (strictly typed, fully documented)
├── ml_classifier.py            # ML dataset generator, model training (scikit-learn), and evaluation
├── flow_arrangement_dataset.csv # Balanced synthetic physics-labelled training dataset (3,600 rows)
├── app.py                      # Streamlit user interface & publication-grade Matplotlib plots
├── virtual_lab.py              # Virtual Lab Experiment tab: two benches, observation tables, A–I calculation sheets, 3-way comparison
├── components/hx_bench/        # Interactive benches: concentric replica + cross flow rig (HTML/SVG/JS Streamlit component)
├── validation.py               # Automated benchmark validation script
├── requirements.txt            # Python package dependencies
├── .streamlit/
│   └── config.toml             # Streamlit visual styling and light theme configuration
└── README.md                   # Project documentation, theory, and deployment guide
```

---

## 4. Benchmark Verification Audit

The physics engine is audited against the benchmark case:
- $UA = 1000\text{ W/K}$
- Hot water inlet: $T_{h,in} = 90.0\text{ °C}, \dot{m}_h = 0.100\text{ kg/s}, c_{p,h} = 4180\text{ J/kg}\cdot\text{K}$
- Cold water inlet: $T_{c,in} = 25.0\text{ °C}, \dot{m}_c = 0.200\text{ kg/s}, c_{p,c} = 4180\text{ J/kg}\cdot\text{K}$

### Audit Results:
| Arrangement | Metric | Expected | Computed | Deviation (%) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Parallel Flow** | Effectiveness $\varepsilon$ | 0.648 | 0.648 | 0.04% | **PASS** |
| | Heat Rate $Q$ | 17613.0 W | 17612.7 W | 0.00% | **PASS** |
| | $T_{h,out}$ | 47.9 °C | 47.9 °C | 0.07% | **PASS** |
| | $T_{c,out}$ | 46.1 °C | 46.1 °C | 0.07% | **PASS** |
| **Counter Flow** | Effectiveness $\varepsilon$ | 0.822 | 0.822 | 0.01% | **PASS** |
| | Heat Rate $Q$ | 22331.0 W | 22331.1 W | 0.00% | **PASS** |
| | $T_{h,out}$ | 36.6 °C | 36.6 °C | 0.06% | **PASS** |
| | $T_{c,out}$ | 51.7 °C | 51.7 °C | 0.02% | **PASS** |
| **Cross Flow (Unmixed)** | Effectiveness $\varepsilon$ | 0.773 | 0.781 | 1.04% | **PASS** |
| | Heat Rate $Q$ | 21011.8 W | 21229.4 W | 1.04% | **PASS** |
| | $T_{h,out}$ | 39.7 °C | 39.2 °C | 1.30% | **PASS** |
| | $T_{c,out}$ | 50.1 °C | 50.4 °C | 0.53% | **PASS** |

*Cross flow expected values are from the exact series solution for both fluids unmixed (independent of the closed-form relation used by the engine). The other rows are hand calculations of the closed-form relations.*

*All parameters pass within the $1.5\%$ specification limit.*

---

## 5. Flow Arrangement Classifier (Machine Learning Extension)

The **Flow Arrangement Classifier** tab provides a diagnostic extension to identify internal flow arrangements (Parallel, Counter, or Cross Flow) from arrangement-agnostic thermal and hydrodynamic measurements ($T_{h,in}, T_{c,in}, T_{h,out}, T_{c,out}, \dot{m}_h, \dot{m}_c, C_h, C_c, C_r, Q, \varepsilon$, and optionally $UA$), as if the physical plumbing direction were unknown.
- **Diagnostic Extension Only:** The governing effectiveness-NTU equations in `heat_exchanger.py` remain the physical ground truth and are never superseded by ML predictions.
- **Strictly Arrangement-Agnostic:** Excludes plumbing flags, arrangement-specific $\Delta T_1/\Delta T_2$, LMTD, and $F$ correction factors to eliminate label leakage.
- **Trained Models (Scikit-Learn):** Decision Tree, Random Forest, and Logistic Regression evaluated on an 80/20 stratified split across two configurations: Version A (with $UA$) and Version B (pure terminal measurements without $UA$).
- **Physics Cross-Check:** Displays live ML class predictions and confidences alongside an analytical cross-check comparing measured effectiveness against theoretical values at the same $NTU$ and $C_r$.
- **Transparent Limitations:** Notes that terminal temperatures alone cannot separate the arrangements at low NTU or low Cr, where the effectiveness curves converge, and cross-flow data is simulation-only as the RVCE laboratory contains concentric tube (parallel/counter) rigs only.

---

## 6. How to Run Locally

### Prerequisites
- Python 3.9 to 3.14 installed on your system.

### Steps
1. **Clone or navigate to the project directory:**
   ```bash
   cd "d:/5th sem/HT EL"
   ```

2. **Create and activate a virtual environment (recommended):**
   - On Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - On Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Execute benchmark verification:**
   ```bash
   python validation.py
   ```

5. **Launch the Streamlit Virtual Laboratory:**
   ```bash
   streamlit run app.py
   ```
   The browser will automatically open at `http://localhost:8501`.

---

## 7. How to Deploy Free on Streamlit Community Cloud

Streamlit Community Cloud hosts Streamlit applications directly from GitHub at zero cost, producing a permanent public link that opens in any browser with **no installation and no login required for viewers**.

### Step 1: Push Project to GitHub
1. Repository: [GitHub](https://github.com/jai8806/Heat-Transfer-Vlab).
2. Initialize and push your files:
   ```bash
   git init
   git add heat_exchanger.py ml_classifier.py flow_arrangement_dataset.csv app.py validation.py requirements.txt .streamlit/config.toml README.md .gitignore
   git commit -m "Add ML Flow arrangement classifier extension"
   git branch -M main
   git remote add origin https://github.com/jai8806/Heat-Transfer-Vlab.git
   git push -u origin main
   ```

### Step 2: Deploy on Streamlit Community Cloud
1. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **"New app"**.
3. Select your repository: `jai8806/Heat-Transfer-Vlab`.
4. Set the branch to `main`.
5. Set the Main file path to `app.py`.
6. Click **"Deploy"**.

### Step 3: Access and Share
In under two minutes, Streamlit will provision the environment, install `requirements.txt`, and generate a public URL (e.g. `https://rvce-heat-exchanger-vlab.streamlit.app`).
- Anyone with the link can explore all 9 virtual lab tabs instantly without any installation or account.

---

## 8. Assumptions & Engineering Limitations
1. **Steady-State:** Fluid flow rates and inlet temperatures are time-invariant ($\partial T / \partial t = 0$).
2. **Constant Properties:** Evaluated at stream bulk mean temperatures ($T_{bm}$).
3. **Adiabatic Shell:** Zero heat loss to ambient air ($Q_h = Q_c$).
4. **Negligible Fouling:** $R_f = 0\text{ m}^2\text{K/W}$.
5. **No Wall Conduction Resistance:** Tube wall is thin-walled copper.
6. **No Pressure Drop:** Fluid friction and pumping power are not modeled.
7. **Physical Rig Boundary:** The RVCE lab possesses concentric tube rigs for Parallel and Counter flow only; Cross flow is an analytical simulation.
8. **ML Scope:** The ML classifier is a diagnostic tool for flow arrangement identification; it is not a laminar/turbulent regime classifier.

---

## 9. Academic References
1. **RVCE Department of Mechanical Engineering**, *Heat Transfer Laboratory Manual (ME353IA)*, Experiments 8 & 9: Concentric Tube Heat Exchanger.
2. **Yunus A. Çengel and Afshin J. Ghajar**, *Heat and Mass Transfer: Fundamentals and Applications*, 6th Edition, McGraw-Hill Education.
3. **Frank P. Incropera, David P. DeWitt, Theodore L. Bergman, and Adrienne S. Lavine**, *Fundamentals of Heat and Mass Transfer*, 8th Edition, John Wiley & Sons.
