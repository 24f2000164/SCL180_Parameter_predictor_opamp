"""
SCL 180 nm Two-Stage Miller Op-Amp: Physics-Informed ML Surrogate & Inverse Sizing Suite
Streamlit Web App (streamlit_app.py) — Ready for Streamlit Community Cloud Deployment
"""
import streamlit as st
import pandas as pd

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="SCL180 Op-Amp AI Co-Design",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= CUSTOM STYLING =================
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #1D4ED8 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #DBEAFE;
        margin: 0 0 0.8rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #F8FAFC;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 0.75rem 1rem;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
        color: #0F172A;
    }
    .section-note {
        background: #EFF6FF;
        border-left: 4px solid #2563EB;
        padding: 0.65rem 1rem;
        border-radius: 6px;
        color: #1E3A8A;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading SCL 180 nm PINN, Validity Gate & Conformal Models...")
def load_engine():
    import engine
    return engine


try:
    eng = load_engine()
except Exception as e:
    st.error(
        f"**Model files could not be loaded (`models/` folder check karein):**\n\n`{e}`\n\n"
        "Ensure `models/run_config.json`, `models/m1_v4_NMOS_final.pt`, `models/m1_v4_PMOS_final.pt`, "
        "`models/m2_v4/m2_validity_bundle.joblib`, `models/m3_m4_m5_v4/m3_m4_meta.joblib`, and "
        "`models/m3_m4_m5_v4/m3_pinn_ens.pt` are uploaded to your repository."
    )
    st.stop()


# ================= SESSION STATE DEFAULTS =================
PRESETS = {
    "General Purpose (70 dB / 20 MHz)": dict(
        gain=70.0, ugf=20.0, pm=65.0, cmrr=75.0, psrr=45.0, sr=20.0, pwr=0.50, cl=0.50,
        active=list(eng.ALL_SPEC_LABELS),
    ),
    "Biomedical Ultra-Low-Power (68 dB / 2 MHz)": dict(
        gain=68.0, ugf=2.0, pm=68.0, cmrr=70.0, psrr=45.0, sr=2.0, pwr=0.10, cl=0.10,
        active=["DC Gain", "UGF", "Phase Margin", "Max Power"],
    ),
    "High-Speed Driver (60 dB / 35 MHz)": dict(
        gain=60.0, ugf=35.0, pm=60.0, cmrr=70.0, psrr=45.0, sr=30.0, pwr=1.00, cl=0.50,
        active=["DC Gain", "UGF", "Phase Margin", "Slew Rate", "Max Power"],
    ),
}

def _init_state():
    defaults = dict(
        inv_gain=65.0, inv_ugf=15.0, inv_pm=60.0, inv_cmrr=70.0, inv_psrr=45.0,
        inv_sr=25.0, inv_pwr=0.50, inv_cl=0.50, inv_active=list(eng.ALL_SPEC_LABELS),
        inv_result=None,
        fwd_pm01_w=7.0, fwd_pm01_l=0.5, fwd_nm34_w=3.0, fwd_nm34_l=0.5,
        fwd_n5_w=6.0, fwd_n5_l=0.5, fwd_n7_w=6.009, fwd_n7_l=0.5,
        fwd_n6_w=37.5, fwd_n6_l=0.5, fwd_p8_w=87.0, fwd_p8_l=0.5,
        fwd_cc=0.55, fwd_ibias=14.523, fwd_vdd=1.8, fwd_vcm=0.9, fwd_cl=0.5,
        fwd_result=None,
        loop_df=pd.DataFrame(columns=eng.LOOP_COLS),
        loop_md="",
        loop_ocn="",
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


def _apply_preset(name):
    p = PRESETS[name]
    st.session_state.inv_gain = p["gain"]
    st.session_state.inv_ugf = p["ugf"]
    st.session_state.inv_pm = p["pm"]
    st.session_state.inv_cmrr = p["cmrr"]
    st.session_state.inv_psrr = p["psrr"]
    st.session_state.inv_sr = p["sr"]
    st.session_state.inv_pwr = p["pwr"]
    st.session_state.inv_cl = p["cl"]
    st.session_state.inv_active = list(p["active"])


def _send_top1_to_forward(row, cl_val):
    st.session_state.fwd_pm01_w = float(row["PM01_W_um"])
    st.session_state.fwd_pm01_l = float(row["PM01_L_um"])
    st.session_state.fwd_nm34_w = float(row["NM34_W_um"])
    st.session_state.fwd_nm34_l = float(row["NM34_L_um"])
    st.session_state.fwd_n5_w = float(row["N5_W_um"])
    st.session_state.fwd_n5_l = float(row["N5_L_um"])
    st.session_state.fwd_n7_w = float(row["N7_W_um"])
    st.session_state.fwd_n7_l = float(row["N7_L_um"])
    st.session_state.fwd_n6_w = float(row["N6_W_um"])
    st.session_state.fwd_n6_l = float(row["N6_L_um"])
    st.session_state.fwd_p8_w = float(row["P8_W_um"])
    st.session_state.fwd_p8_l = float(row["P8_L_um"])
    st.session_state.fwd_cc = float(row["Cc_pF"])
    st.session_state.fwd_ibias = float(row["IBIAS_uA"])
    st.session_state.fwd_vdd = float(row["VDD_V"])
    st.session_state.fwd_vcm = float(row["VCM_V"])
    st.session_state.fwd_cl = float(cl_val)


# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("### ⚡ SCL 180 nm Co-Design")
    st.caption("NIT Uttarakhand — Dept. of ECE\nB.Tech Major Project")
    st.markdown("**Authors:** Arun Naudiyal, Sahil Kumar  \n**Supervisor:** Dr. Sarita Yadav")

    st.markdown("#### Pipeline Status")
    st.success(
        f"• **M1 Device PINN**: NMOS & PMOS Active  \n"
        f"• **M2 Validity Gate**: Thr `{eng.M2_THR:.2f}` (AUC `0.9977`)  \n"
        f"• **M3 ResidualPINN**: `{len(eng.M3_PINN)}×` Ensemble Loaded  \n"
        f"• **M5 Conformal UQ**: `90%` Coverage Calibrated  \n"
        f"• **Spectre Log**: `{len(eng.SPECTRE_HISTORY_DF)}` logged rows"
    )

    st.markdown("#### Quick Spec Presets (Tab 1)")
    for pname in PRESETS:
        if st.button(pname, use_container_width=True):
            _apply_preset(pname)
            st.toast(f"Loaded preset: {pname}")


# ================= HERO HEADER =================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">SCL 180 nm Two-Stage Miller Op-Amp — AI Surrogate &amp; Inverse Sizing</div>
        <div class="hero-sub">
            Physics-Informed Device-Circuit Co-Design Pipeline:
            M1 (Device PINN) → Path A (DC Newton + MNA) → M2 (Validity Gate) → M3 (ResidualPINN) → M5 (90% Conformal) → 6-D Optimizer
        </div>
        <div class="badge-row">
            <span class="badge">Process: SCL 180 nm (ts18sl_scl)</span>
            <span class="badge">Supply: 1.8 V | TT 27°C</span>
            <span class="badge">8-Metric Surrogate (R² 0.972–0.999)</span>
            <span class="badge">0.0% False-Feasibility CQR</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ================= TABS =================
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 1. Inverse Design (Specs → W/L)",
    "🔍 2. Forward Verification (W/L → Specs)",
    "🔄 3. Cadence Closed-Loop Fine-Tune",
    "📊 4. Architecture & Benchmarks",
])


# =========================================================================
# TAB 1: INVERSE DESIGN
# =========================================================================
with tab1:
    st.markdown(
        '<div class="section-note">Target specifications enter karein — 6-D Matched-Mirror Physics-Informed Optimizer '
        '<b>W, L, Cc, IBIAS, VDD, VCM</b> recommend karega with 90% Conformal guarantees.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        t_gain = st.slider("Min DC Gain (dB)", 20.0, 100.0, key="inv_gain", step=0.5)
        t_ugf = st.slider("Min UGF (MHz)", 0.5, 150.0, key="inv_ugf", step=0.5)
        t_pm = st.slider("Min Phase Margin (deg)", 20.0, 90.0, key="inv_pm", step=0.5)
    with c2:
        t_cmrr = st.slider("Min CMRR (dB)", 30.0, 120.0, key="inv_cmrr", step=1.0)
        t_psrr = st.slider("Min PSRR+ (dB)", 20.0, 100.0, key="inv_psrr", step=0.5)
        t_sr = st.slider("Min Slew Rate (V/µs)", 1.0, 150.0, key="inv_sr", step=0.5)
    with c3:
        t_pwr = st.slider("Max Power (mW)", 0.01, 10.0, key="inv_pwr", step=0.01)
        t_cl = st.slider("Load Capacitance CL (pF)", 0.05, 20.0, key="inv_cl", step=0.05)
        opt_mode = st.radio(
            "Optimizer Mode",
            ["Fast (~10-15s)", "Thorough (~30-45s)"],
            horizontal=True,
        )

    t_active = st.multiselect(
        "Active Target Constraints (ignore karne ke liye spec remove karein)",
        options=eng.ALL_SPEC_LABELS,
        key="inv_active",
    )

    run_inv = st.button("🚀 Find Optimal W/L Sizing", type="primary", use_container_width=True)
    if run_inv:
        if not t_active:
            st.warning("Kam se kam 1 Active Target Constraint select karein.")
        else:
            with st.spinner("Running 6-D Matched-Mirror Nelder-Mead + M2/M5 Conformal Ranking..."):
                summary_md, sizing_df, spec_df = eng.optimize_sizing(
                    t_gain, t_ugf, t_pm, t_cmrr, t_psrr, t_sr, t_pwr, t_cl, opt_mode, t_active
                )
            st.session_state.inv_result = (summary_md, sizing_df, spec_df, t_cl)

    if st.session_state.inv_result is not None:
        summary_md, sizing_df, spec_df, used_cl = st.session_state.inv_result
        top1 = sizing_df.iloc[0]

        # Extract quick KPIs from spec_df
        spec_map = dict(zip(spec_df["Metric"], spec_df["Predicted (Top #1)"]))
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("DC Gain", spec_map.get("AC_GAIN_10Hz_dB", "—"))
        k2.metric("UGF", spec_map.get("AC_UGF_Hz", "—"))
        k3.metric("Phase Margin", spec_map.get("AC_PM_deg", "—"))
        k4.metric("Power", f"{top1['Power_mW']:.3f} mW")
        k5.metric("M2 P(valid)", f"{top1['M2_Pvalid']:.4f}")
        k6.metric("Min Sat Margin", f"{top1['Sat_Min_mV']:.1f} mV")

        st.markdown(summary_md)

        col_btn1, col_btn2 = st.columns([1, 1])
        with col_btn1:
            if st.button("➡️ Send Top #1 Sizing to Tab 2 (Forward Verification)", use_container_width=True):
                _send_top1_to_forward(top1, used_cl)
                st.toast("Top #1 sizing loaded into Tab 2! Switch to Tab 2 to verify.")
        with col_btn2:
            st.download_button(
                "⬇️ Download Top-5 Sizings (CSV)",
                data=sizing_df.to_csv(index=False).encode("utf-8"),
                file_name="scl180_top5_sizings.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.subheader("Top-5 Recommended Transistor Sizings (µm, pF, µA, V)")
        st.dataframe(sizing_df, use_container_width=True, hide_index=True)

        st.subheader("Predicted Specs for Top #1 Sizing (with 90% Conformal Bounds)")
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

        # 1-Click OCEAN AC_SAMPLES block for Top-5
        ocn_df = sizing_df.copy()
        ocn_df["CL_pF"] = float(used_cl)
        with st.expander("📋 1-Click Copy: Cadence OCEAN AC_SAMPLES for Top-5 Candidates"):
            st.code(eng._format_ac_samples_ocn(ocn_df), language="lisp")


# =========================================================================
# TAB 2: FORWARD VERIFICATION
# =========================================================================
with tab2:
    st.markdown(
        '<div class="section-note">Kisi bhi custom transistor sizing par instant <b>M2 Validity</b>, '
        '<b>DC Operating Point</b>, aur <b>M3_PINN + 90% Conformal Specs</b> verify karein.</div>',
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("**Stage 1 — Differential Pair & Load (µm)**")
        pm01_w = st.number_input("PM01_W_um (M0, M1)", 0.5, 95.0, key="fwd_pm01_w", step=0.5, format="%.3f")
        pm01_l = st.number_input("PM01_L_um (M0, M1)", 0.2, 8.0, key="fwd_pm01_l", step=0.05, format="%.3f")
        nm34_w = st.number_input("NM34_W_um (M3, M4)", 0.5, 95.0, key="fwd_nm34_w", step=0.5, format="%.3f")
        nm34_l = st.number_input("NM34_L_um (M3, M4)", 0.2, 8.0, key="fwd_nm34_l", step=0.05, format="%.3f")
        n5_w = st.number_input("N5_W_um (M5 Tail)", 0.5, 95.0, key="fwd_n5_w", step=0.5, format="%.3f")
        n5_l = st.number_input("N5_L_um (M5 Tail)", 0.2, 8.0, key="fwd_n5_l", step=0.05, format="%.3f")
    with f2:
        st.markdown("**Bias Mirror & Stage 2 Output (µm)**")
        n7_w = st.number_input("N7_W_um (M7 Bias)", 0.5, 95.0, key="fwd_n7_w", step=0.5, format="%.3f")
        n7_l = st.number_input("N7_L_um (M7 Bias)", 0.2, 8.0, key="fwd_n7_l", step=0.05, format="%.3f")
        n6_w = st.number_input("N6_W_um (M6 Sink)", 0.5, 95.0, key="fwd_n6_w", step=0.5, format="%.3f")
        n6_l = st.number_input("N6_L_um (M6 Sink)", 0.2, 8.0, key="fwd_n6_l", step=0.05, format="%.3f")
        p8_w = st.number_input("P8_W_um (M8 Driver)", 0.5, 95.0, key="fwd_p8_w", step=0.5, format="%.3f")
        p8_l = st.number_input("P8_L_um (M8 Driver)", 0.2, 8.0, key="fwd_p8_l", step=0.05, format="%.3f")
    with f3:
        st.markdown("**Bias, Compensation & Supply**")
        cc_pf = st.number_input("Cc_pF (Miller Cap)", 0.2, 5.0, key="fwd_cc", step=0.05, format="%.3f")
        ibias_ua = st.number_input("IBIAS_uA", 2.0, 60.0, key="fwd_ibias", step=0.5, format="%.3f")
        vdd_v = st.number_input("VDD_V", 1.62, 1.98, key="fwd_vdd", step=0.02, format="%.3f")
        vcm_v = st.number_input("VCM_V", 0.65, 1.15, key="fwd_vcm", step=0.02, format="%.3f")
        cl_pf = st.number_input("CL_pF (Load Cap)", 0.05, 20.0, key="fwd_cl", step=0.05, format="%.3f")

    if st.button("⚡ Predict Circuit Specs", type="primary", use_container_width=True):
        with st.spinner("Running M1 → Path A DC/AC → M2 Gate → M3_PINN Ensemble..."):
            fwd_md, fwd_df = eng.predict_opamp(
                pm01_w, pm01_l, nm34_w, nm34_l, n5_w, n5_l,
                n7_w, n7_l, n6_w, n6_l, p8_w, p8_l,
                cc_pf, ibias_ua, vdd_v, vcm_v, cl_pf,
            )
        st.session_state.fwd_result = (fwd_md, fwd_df)

    if st.session_state.fwd_result is not None:
        fwd_md, fwd_df = st.session_state.fwd_result
        st.markdown(fwd_md)

        fmap = dict(zip(fwd_df["Metric"], fwd_df["PE + M3_PINN"]))
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("DC Gain", fmap.get("AC_GAIN_10Hz_dB", "—"))
        m2.metric("UGF", fmap.get("AC_UGF_Hz", "—"))
        m3.metric("Phase Margin", fmap.get("AC_PM_deg", "—"))
        m4.metric("Slew Rate", fmap.get("SLEW_RATE_V_per_s", "—"))
        m5.metric("Power", fmap.get("POWER_W", "—"))

        st.dataframe(fwd_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Forward Prediction (CSV)",
            data=fwd_df.to_csv(index=False).encode("utf-8"),
            file_name="scl180_forward_prediction.csv",
            mime="text/csv",
        )


# =========================================================================
# TAB 3: CADENCE CLOSED-LOOP FINE-TUNE
# =========================================================================
with tab3:
    st.markdown(
        '<div class="section-note"><b>Exact Target ± Tolerance</b> set karein → Top-K candidates Cadence Spectre mein '
        'simulate karein → Spectre results upload ya edit karke <code>M3_PINN</code> ko live fine-tune karein.</div>',
        unsafe_allow_html=True,
    )

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    l_gain = r1c1.slider("Target DC Gain (dB)", 20.0, 100.0, 68.0, 0.5)
    l_tgain = r1c2.slider("Gain Tol (± dB)", 0.5, 10.0, 2.0, 0.5)
    l_ugf = r1c3.slider("Target UGF (MHz)", 0.5, 150.0, 20.0, 0.5)
    l_tugf = r1c4.slider("UGF Tol (± %)", 2.0, 30.0, 10.0, 1.0)

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    l_pm = r2c1.slider("Target Phase Margin (deg)", 20.0, 90.0, 60.0, 0.5)
    l_tpm = r2c2.slider("PM Tol (± deg)", 1.0, 15.0, 3.0, 0.5)
    l_sr = r2c3.slider("Target Slew Rate (V/µs)", 1.0, 150.0, 15.0, 0.5)
    l_tsr = r2c4.slider("SR Tol (± %)", 2.0, 50.0, 20.0, 1.0)

    r3c1, r3c2, r3c3, r3c4, r3c5 = st.columns(5)
    l_cmrr = r3c1.slider("Min CMRR (dB)", 30.0, 120.0, 70.0, 1.0)
    l_psrr = r3c2.slider("Min PSRR+ (dB)", 20.0, 100.0, 45.0, 0.5)
    l_pwr = r3c3.slider("Max Power (mW)", 0.01, 10.0, 0.50, 0.01)
    l_cl = r3c4.slider("Load Cap CL (pF)", 0.05, 20.0, 1.00, 0.05)
    l_k = r3c5.slider("Top-K Candidates", 1, 5, 3, 1)

    l_active = st.multiselect(
        "Active Target Specs for Candidate Generation (Fine-tuning auto-trains on ALL uploaded Spectre columns)",
        options=eng.ALL_SPEC_LABELS,
        default=["DC Gain", "UGF", "Phase Margin", "Slew Rate"],
    )

    l_file = st.file_uploader(
        "Upload Cadence Spectre Results (.csv or .txt — supports Gain, UGF, PM, SR, CMRR, PSRR+, Power)",
        type=["csv", "txt"],
    )

    b1, b2 = st.columns(2)
    gen_clicked = b1.button("1️⃣ Generate Top-K Candidates", type="primary", use_container_width=True)
    ft_clicked = b2.button("2️⃣ Verify Spectre & Fine-Tune M3_PINN", use_container_width=True)

    if gen_clicked:
        with st.spinner("Generating Top-K exact-band candidates..."):
            md, df_out, ocn = eng.loop_generate_candidates(
                l_gain, l_tgain, l_ugf, l_tugf, l_pm, l_tpm, l_sr, l_tsr,
                l_cmrr, l_psrr, l_pwr, l_active, l_cl, l_k
            )
        st.session_state.loop_md = md
        st.session_state.loop_df = df_out
        st.session_state.loop_ocn = ocn

    st.subheader("Candidate Sizings & Spectre Feedback (Editable Table)")
    edited_df = st.data_editor(
        st.session_state.loop_df,
        use_container_width=True,
        num_rows="dynamic",
        key="loop_editor",
    )

    if ft_clicked:
        with st.spinner("Verifying Spectre feedback & fine-tuning M3_PINN with Experience Replay..."):
            md, df_out, ocn = eng.loop_finetune_and_suggest(
                l_file, edited_df,
                l_gain, l_tgain, l_ugf, l_tugf, l_pm, l_tpm, l_sr, l_tsr,
                l_cmrr, l_psrr, l_pwr, l_active, l_cl, l_k
            )
        st.session_state.loop_md = md
        st.session_state.loop_df = df_out
        st.session_state.loop_ocn = ocn
        st.rerun()

    if st.session_state.loop_md:
        st.markdown(st.session_state.loop_md)

    if st.session_state.loop_ocn:
        st.subheader("1-Click Copy: AC_SAMPLES for Cadence OCEAN Runner")
        st.code(st.session_state.loop_ocn, language="lisp")


# =========================================================================
# TAB 4: ARCHITECTURE & BENCHMARKS (VIVA / EVALUATOR OVERVIEW)
# =========================================================================
with tab4:
    st.subheader("End-to-End Physics-Informed Co-Design Pipeline")
    st.markdown(
        """
        1. **M0 (Device Gate & Region Classifier)** — LightGBM (`Macro-F1: 0.9777 NMOS / 0.9622 PMOS` for OK/FAIL; `0.9909 / 0.9854` for 4-class operating region) trained on `15,000` SCL 180 nm Spectre device sweeps.
        2. **M1 (Physics-Informed Device Surrogate)** — `4×256` SiLU `DevMLP` predicting `11` DC/capacitance targets with autograd `gm/gds/gmbs` derivative consistency (`median log10 error: 0.004–0.019`).
        3. **Path A (Differentiable Physics Engine)** — Solves DC operating point (Newton-Raphson) + AC small-signal MNA to generate zero-shot analytical priors (`POWER ρ = 0.959`, `SR ρ = 0.930`, `UGF ρ = 0.929`).
        4. **M2 (Circuit Validity Gate)** — LightGBM + physics hard gate trained on `19,951` Cadence Spectre circuit runs (`ROC-AUC = 0.9977`, false-valid rate `1.4%`).
        5. **M3_PINN (5-Member Residual Ensemble) + M5 (90% Split-Conformal UQ, empirical coverage `89.9%–91.2%` across all 8 metrics)** — Learns residual corrections over Path A with GBW physics consistency; achieves **0.0% false-feasibility** and **99.8% recall** (`469/470`) on untouched decision benchmarks.
        """
    )

    st.subheader("Untouched Test Set Benchmark (n = 1,018; SR n = 909)")
    bench_df = pd.DataFrame([
        ["DC Gain (dB)", 0.9719, 0.3884, 0.9429, 0.8212],
        ["UGF (dec)", 0.9991, 0.0043, 0.9887, 0.0203],
        ["−3 dB BW (dec)", 0.9901, 0.0198, 0.9726, 0.0521],
        ["Phase Margin (deg)", 0.9937, 0.5608, 0.9628, 1.9397],
        ["CMRR (dB)", 0.9926, 0.3055, 0.9636, 0.6737],
        ["PSRR+ (dB)", 0.9961, 0.5809, 0.9978, 0.3453],
        ["Power (dec)", 0.9992, 0.0022, 0.9925, 0.0113],
        ["Slew Rate (dec)", 0.9994, 0.0047, 0.9930, 0.0177],
    ], columns=["Metric", "M3_PINN R²", "M3_PINN MAE", "M4 (LGBM) R²", "M4 (LGBM) MAE"])
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    st.info(
        "**Verified DE Optimizer Best #1 Sizing (`VDD=1.8 V, VCM=0.9 V, CL=0.5 pF`):**  \n"
        "`PM01=7/0.5`, `NM34=3/0.5`, `N5=6/0.5`, `N7=6.009/0.5`, `N6=37.5/0.5`, `P8=87/0.5`, "
        "`Cc=0.55 pF`, `IBIAS=14.523 µA` → **Gain 79.97 dB | UGF 25.85 MHz | PM 75.07° | CMRR 90.05 dB | "
        "SR 25.03 V/µs | Power 0.217 mW | M2 = 0.9986**"
    )