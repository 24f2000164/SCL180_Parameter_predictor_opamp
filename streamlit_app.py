"""
SCL180 Op-Amp Designer — Two-Stage Miller CMOS Analog Sizing & Verification Workbench
"""
import streamlit as st
import pandas as pd

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="SCL180 Op-Amp Designer",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= PROFESSIONAL EDA STYLING =================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    .block-container {
        padding-top: 3.75rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid #E2E8F0;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .topbar-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }
    .topbar-sub {
        font-size: 0.88rem;
        color: #64748B;
        margin: 0.25rem 0 0 0;
    }
    .pill-row {
        display: flex;
        gap: 0.45rem;
        flex-wrap: wrap;
    }
    .pill {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        color: #334155;
        font-size: 0.76rem;
        font-weight: 500;
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
    }
    .section-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin: 0.25rem 0 0.6rem 0;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        font-weight: 500;
        color: #64748B;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.28rem;
        font-weight: 600;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.6rem 0.2rem;
        font-weight: 500;
        font-size: 0.92rem;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        color: #0F172A !important;
        font-weight: 600 !important;
    }
    .spec-card-hdr {
        font-size: 0.9rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing design engine...")
def load_engine():
    import engine
    return engine


try:
    eng = load_engine()
except Exception as e:
    st.error(f"Design engine failed to initialize: `{e}`")
    st.stop()


# ================= PRESETS & SESSION STATE =================
PRESETS = {
    "General Purpose (70 dB / 20 MHz)": dict(
        gain=70.0, gain_mode="Min", gain_tol=2.0, en_gain=True,
        ugf=20.0, ugf_mode="Min", ugf_tol=10.0, en_ugf=True,
        pm=65.0, pm_mode="Min", pm_tol=3.0, en_pm=True,
        sr=20.0, sr_mode="Min", sr_tol=15.0, en_sr=True,
        cmrr=75.0, en_cmrr=True, psrr=45.0, en_psrr=True,
        pwr=0.50, en_pwr=True, cl=0.50,
    ),
    "Ultra-Low-Power Biomedical (68 dB / 2 MHz)": dict(
        gain=68.0, gain_mode="Min", gain_tol=2.0, en_gain=True,
        ugf=2.0, ugf_mode="Exact", ugf_tol=15.0, en_ugf=True,
        pm=68.0, pm_mode="Min", pm_tol=3.0, en_pm=True,
        sr=2.0, sr_mode="Min", sr_tol=20.0, en_sr=False,
        cmrr=70.0, en_cmrr=False, psrr=45.0, en_psrr=False,
        pwr=0.10, en_pwr=True, cl=0.10,
    ),
    "High-Speed Driver (60 dB / 35 MHz)": dict(
        gain=60.0, gain_mode="Min", gain_tol=2.0, en_gain=True,
        ugf=35.0, ugf_mode="Min", ugf_tol=10.0, en_ugf=True,
        pm=60.0, pm_mode="Min", pm_tol=3.0, en_pm=True,
        sr=30.0, sr_mode="Min", sr_tol=15.0, en_sr=True,
        cmrr=70.0, en_cmrr=False, psrr=45.0, en_psrr=False,
        pwr=1.00, en_pwr=True, cl=0.50,
    ),
}


def _init_state():
    defaults = dict(
        inv_gain=65.0, inv_gain_mode="Min", inv_gain_tol=2.0, inv_en_gain=True,
        inv_ugf=15.0, inv_ugf_mode="Min", inv_ugf_tol=10.0, inv_en_ugf=True,
        inv_pm=60.0, inv_pm_mode="Min", inv_pm_tol=3.0, inv_en_pm=True,
        inv_sr=25.0, inv_sr_mode="Min", inv_sr_tol=15.0, inv_en_sr=True,
        inv_cmrr=70.0, inv_en_cmrr=True,
        inv_psrr=45.0, inv_en_psrr=True,
        inv_pwr=0.50, inv_en_pwr=True,
        inv_cl=0.50,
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
    st.session_state.inv_gain_mode = p["gain_mode"]
    st.session_state.inv_gain_tol = p["gain_tol"]
    st.session_state.inv_en_gain = p["en_gain"]
    st.session_state.inv_ugf = p["ugf"]
    st.session_state.inv_ugf_mode = p["ugf_mode"]
    st.session_state.inv_ugf_tol = p["ugf_tol"]
    st.session_state.inv_en_ugf = p["en_ugf"]
    st.session_state.inv_pm = p["pm"]
    st.session_state.inv_pm_mode = p["pm_mode"]
    st.session_state.inv_pm_tol = p["pm_tol"]
    st.session_state.inv_en_pm = p["en_pm"]
    st.session_state.inv_sr = p["sr"]
    st.session_state.inv_sr_mode = p["sr_mode"]
    st.session_state.inv_sr_tol = p["sr_tol"]
    st.session_state.inv_en_sr = p["en_sr"]
    st.session_state.inv_cmrr = p["cmrr"]
    st.session_state.inv_en_cmrr = p["en_cmrr"]
    st.session_state.inv_psrr = p["psrr"]
    st.session_state.inv_en_psrr = p["en_psrr"]
    st.session_state.inv_pwr = p["pwr"]
    st.session_state.inv_en_pwr = p["en_pwr"]
    st.session_state.inv_cl = p["cl"]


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


# ================= MINIMALIST SIDEBAR =================
with st.sidebar:
    st.markdown('<div class="section-label">Application Presets</div>', unsafe_allow_html=True)
    for pname in PRESETS:
        if st.button(pname, use_container_width=True):
            _apply_preset(pname)
            st.toast(f"Applied preset: {pname}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Process Design Bounds</div>', unsafe_allow_html=True)
    st.caption(
        "• **Width (W):** `0.5 – 95.0 µm`  \n"
        "• **Length (L):** `0.35 – 2.0 µm`  \n"
        "• **Miller Cap (Cc):** `0.2 – 5.0 pF`  \n"
        "• **Bias Current:** `2.0 – 60.0 µA`  \n"
        "• **Supply (VDD):** `1.8 V (Nominal)`"
    )


# ================= CLEAN TOP BAR =================
st.markdown(
    """
    <div class="topbar">
        <div>
            <div class="topbar-title">SCL180 Op-Amp Designer</div>
            <div class="topbar-sub">Two-Stage Miller CMOS Analog Sizing &amp; Verification Workbench</div>
        </div>
        <div class="pill-row">
            <span class="pill">SCL 180 nm</span>
            <span class="pill">VDD 1.8 V</span>
            <span class="pill">TT · 27 °C</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ================= CLEAN 3 TABS =================
tab1, tab2, tab3 = st.tabs([
    "Inverse Sizing",
    "Forward Verification",
    "Spectre Calibration",
])


# =========================================================================
# TAB 1: INVERSE SIZING (MIN OR EXACT TARGET FOR GAIN, UGF, PM, SR)
# =========================================================================
with tab1:
    st.markdown('<div class="section-label">Primary Specifications (Choose Minimum or Exact Target)</div>', unsafe_allow_html=True)

    row1_l, row1_r = st.columns(2, gap="medium")
    with row1_l:
        with st.container(border=True):
            h1, h2 = st.columns([1.1, 1.3])
            en_gain = h1.checkbox("DC Gain (dB)", key="inv_en_gain")
            gain_mode = h2.radio(
                "DC Gain Mode", ["Min", "Exact"],
                key="inv_gain_mode", horizontal=True, label_visibility="collapsed",
                disabled=not en_gain,
            )
            if gain_mode == "Exact":
                v1, v2 = st.columns([2.2, 1.0])
                t_gain = v1.slider("Target DC Gain (dB)", 20.0, 100.0, key="inv_gain", step=0.5, disabled=not en_gain)
                t_gain_tol = v2.number_input("Tol (± dB)", 0.5, 10.0, key="inv_gain_tol", step=0.5, disabled=not en_gain)
            else:
                t_gain = st.slider("Minimum DC Gain (dB)", 20.0, 100.0, key="inv_gain", step=0.5, disabled=not en_gain)
                t_gain_tol = st.session_state.inv_gain_tol

    with row1_r:
        with st.container(border=True):
            h1, h2 = st.columns([1.1, 1.3])
            en_ugf = h1.checkbox("UGF (MHz)", key="inv_en_ugf")
            ugf_mode = h2.radio(
                "UGF Mode", ["Min", "Exact"],
                key="inv_ugf_mode", horizontal=True, label_visibility="collapsed",
                disabled=not en_ugf,
            )
            if ugf_mode == "Exact":
                v1, v2 = st.columns([2.2, 1.0])
                t_ugf = v1.slider("Target UGF (MHz)", 0.5, 150.0, key="inv_ugf", step=0.5, disabled=not en_ugf)
                t_ugf_tol = v2.number_input("Tol (± %)", 2.0, 30.0, key="inv_ugf_tol", step=1.0, disabled=not en_ugf)
            else:
                t_ugf = st.slider("Minimum UGF (MHz)", 0.5, 150.0, key="inv_ugf", step=0.5, disabled=not en_ugf)
                t_ugf_tol = st.session_state.inv_ugf_tol

    row2_l, row2_r = st.columns(2, gap="medium")
    with row2_l:
        with st.container(border=True):
            h1, h2 = st.columns([1.1, 1.3])
            en_pm = h1.checkbox("Phase Margin (deg)", key="inv_en_pm")
            pm_mode = h2.radio(
                "PM Mode", ["Min", "Exact"],
                key="inv_pm_mode", horizontal=True, label_visibility="collapsed",
                disabled=not en_pm,
            )
            if pm_mode == "Exact":
                v1, v2 = st.columns([2.2, 1.0])
                t_pm = v1.slider("Target Phase Margin (deg)", 20.0, 90.0, key="inv_pm", step=0.5, disabled=not en_pm)
                t_pm_tol = v2.number_input("Tol (± deg)", 1.0, 15.0, key="inv_pm_tol", step=0.5, disabled=not en_pm)
            else:
                t_pm = st.slider("Minimum Phase Margin (deg)", 20.0, 90.0, key="inv_pm", step=0.5, disabled=not en_pm)
                t_pm_tol = st.session_state.inv_pm_tol

    with row2_r:
        with st.container(border=True):
            h1, h2 = st.columns([1.1, 1.3])
            en_sr = h1.checkbox("Slew Rate (V/µs)", key="inv_en_sr")
            sr_mode = h2.radio(
                "SR Mode", ["Min", "Exact"],
                key="inv_sr_mode", horizontal=True, label_visibility="collapsed",
                disabled=not en_sr,
            )
            if sr_mode == "Exact":
                v1, v2 = st.columns([2.2, 1.0])
                t_sr = v1.slider("Target Slew Rate (V/µs)", 1.0, 150.0, key="inv_sr", step=0.5, disabled=not en_sr)
                t_sr_tol = v2.number_input("Tol (± %)", 2.0, 50.0, key="inv_sr_tol", step=1.0, disabled=not en_sr)
            else:
                t_sr = st.slider("Minimum Slew Rate (V/µs)", 1.0, 150.0, key="inv_sr", step=0.5, disabled=not en_sr)
                t_sr_tol = st.session_state.inv_sr_tol

    st.markdown('<div class="section-label">Secondary Constraints &amp; Operating Conditions</div>', unsafe_allow_html=True)
    with st.container(border=True):
        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            en_cmrr = st.checkbox("Min CMRR (dB)", key="inv_en_cmrr")
            t_cmrr = st.number_input("CMRR (dB)", 30.0, 120.0, key="inv_cmrr", step=1.0, label_visibility="collapsed", disabled=not en_cmrr)
        with s2:
            en_psrr = st.checkbox("Min PSRR+ (dB)", key="inv_en_psrr")
            t_psrr = st.number_input("PSRR+ (dB)", 20.0, 100.0, key="inv_psrr", step=0.5, label_visibility="collapsed", disabled=not en_psrr)
        with s3:
            en_pwr = st.checkbox("Max Power (mW)", key="inv_en_pwr")
            t_pwr = st.number_input("Power (mW)", 0.01, 10.0, key="inv_pwr", step=0.01, format="%.2f", label_visibility="collapsed", disabled=not en_pwr)
        with s4:
            st.markdown("<div style='font-size:0.875rem;margin-bottom:0.45rem;'>Load Cap CL (pF)</div>", unsafe_allow_html=True)
            t_cl = st.number_input("CL (pF)", 0.05, 20.0, key="inv_cl", step=0.05, format="%.2f", label_visibility="collapsed")
        with s5:
            st.markdown("<div style='font-size:0.875rem;margin-bottom:0.45rem;'>Search Depth</div>", unsafe_allow_html=True)
            opt_mode = st.selectbox(
                "Search Depth",
                ["Fast (~10-15s)", "Thorough (~30-45s)"],
                label_visibility="collapsed",
            )

    active_specs = []
    if en_gain: active_specs.append("DC Gain")
    if en_ugf: active_specs.append("UGF")
    if en_pm: active_specs.append("Phase Margin")
    if en_cmrr: active_specs.append("CMRR")
    if en_psrr: active_specs.append("PSRR+")
    if en_sr: active_specs.append("Slew Rate")
    if en_pwr: active_specs.append("Max Power")

    run_inv = st.button("Synthesize Optimal Sizing", type="primary", use_container_width=True)
    if run_inv:
        if not active_specs:
            st.warning("Enable at least one specification constraint before synthesizing.")
        else:
            with st.spinner("Synthesizing transistor dimensions..."):
                summary_md, sizing_df, spec_df = eng.optimize_sizing(
                    t_gain, t_ugf, t_pm, t_cmrr, t_psrr, t_sr, t_pwr, t_cl, opt_mode, active_specs,
                    gain_mode=gain_mode, gain_tol=t_gain_tol,
                    ugf_mode=ugf_mode, ugf_tol_pct=t_ugf_tol,
                    pm_mode=pm_mode, pm_tol=t_pm_tol,
                    sr_mode=sr_mode, sr_tol_pct=t_sr_tol,
                )
            st.session_state.inv_result = (summary_md, sizing_df, spec_df, t_cl)

    if st.session_state.inv_result is not None:
        summary_md, sizing_df, spec_df, used_cl = st.session_state.inv_result
        top1 = sizing_df.iloc[0]
        spec_map = dict(zip(spec_df["Specification"], spec_df["Predicted"]))

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(summary_md)

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("DC Gain", spec_map.get("DC Gain", "—"))
        k2.metric("UGF", spec_map.get("Unity-Gain Frequency (UGF)", "—"))
        k3.metric("Phase Margin", spec_map.get("Phase Margin", "—"))
        k4.metric("Slew Rate", spec_map.get("Slew Rate", "—"))
        k5.metric("DC Power", f"{top1['Power_mW']:.3f} mW")
        k6.metric("Feasibility", f"{top1['Feasibility']:.4f}")

        st.markdown("<br>", unsafe_allow_html=True)
        act1, act2 = st.columns(2)
        with act1:
            if st.button("Load Top #1 in Forward Verification", use_container_width=True):
                _send_top1_to_forward(top1, used_cl)
                st.toast("Top #1 dimensions loaded into Forward Verification.")
        with act2:
            st.download_button(
                "Export Top-5 Sizings (CSV)",
                data=sizing_df.to_csv(index=False).encode("utf-8"),
                file_name="scl180_top5_sizings.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown('<div class="section-label">Top-5 Recommended Transistor Dimensions (µm, pF, µA, V)</div>', unsafe_allow_html=True)
        st.dataframe(sizing_df, use_container_width=True, hide_index=True)

        st.markdown('<div class="section-label">Predicted Performance — Top #1 Sizing</div>', unsafe_allow_html=True)
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

        ocn_df = sizing_df.copy()
        ocn_df["CL_pF"] = float(used_cl)
        with st.expander("Cadence OCEAN Export (AC_SAMPLES)"):
            st.code(eng._format_ac_samples_ocn(ocn_df), language="lisp")


# =========================================================================
# TAB 2: FORWARD VERIFICATION
# =========================================================================
with tab2:
    st.markdown('<div class="section-label">Transistor Dimensions &amp; Bias Configuration</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        with st.container(border=True):
            st.markdown('<div class="spec-card-hdr">Stage 1 — Differential Pair &amp; Load (µm)</div>', unsafe_allow_html=True)
            pm01_w = st.number_input("PM01 Width (M0, M1)", 0.5, 95.0, key="fwd_pm01_w", step=0.5, format="%.3f")
            pm01_l = st.number_input("PM01 Length (M0, M1)", 0.2, 8.0, key="fwd_pm01_l", step=0.05, format="%.3f")
            nm34_w = st.number_input("NM34 Width (M3, M4)", 0.5, 95.0, key="fwd_nm34_w", step=0.5, format="%.3f")
            nm34_l = st.number_input("NM34 Length (M3, M4)", 0.2, 8.0, key="fwd_nm34_l", step=0.05, format="%.3f")
            n5_w = st.number_input("N5 Width (M5 Tail)", 0.5, 95.0, key="fwd_n5_w", step=0.5, format="%.3f")
            n5_l = st.number_input("N5 Length (M5 Tail)", 0.2, 8.0, key="fwd_n5_l", step=0.05, format="%.3f")
    with f2:
        with st.container(border=True):
            st.markdown('<div class="spec-card-hdr">Bias Mirror &amp; Stage 2 Output (µm)</div>', unsafe_allow_html=True)
            n7_w = st.number_input("N7 Width (M7 Bias)", 0.5, 95.0, key="fwd_n7_w", step=0.5, format="%.3f")
            n7_l = st.number_input("N7 Length (M7 Bias)", 0.2, 8.0, key="fwd_n7_l", step=0.05, format="%.3f")
            n6_w = st.number_input("N6 Width (M6 Sink)", 0.5, 95.0, key="fwd_n6_w", step=0.5, format="%.3f")
            n6_l = st.number_input("N6 Length (M6 Sink)", 0.2, 8.0, key="fwd_n6_l", step=0.05, format="%.3f")
            p8_w = st.number_input("P8 Width (M8 Driver)", 0.5, 95.0, key="fwd_p8_w", step=0.5, format="%.3f")
            p8_l = st.number_input("P8 Length (M8 Driver)", 0.2, 8.0, key="fwd_p8_l", step=0.05, format="%.3f")
    with f3:
        with st.container(border=True):
            st.markdown('<div class="spec-card-hdr">Compensation, Bias &amp; Load</div>', unsafe_allow_html=True)
            cc_pf = st.number_input("Miller Capacitance Cc (pF)", 0.2, 5.0, key="fwd_cc", step=0.05, format="%.3f")
            ibias_ua = st.number_input("Bias Current IBIAS (µA)", 2.0, 60.0, key="fwd_ibias", step=0.5, format="%.3f")
            vdd_v = st.number_input("Supply Voltage VDD (V)", 1.62, 1.98, key="fwd_vdd", step=0.02, format="%.3f")
            vcm_v = st.number_input("Common-Mode VCM (V)", 0.65, 1.15, key="fwd_vcm", step=0.02, format="%.3f")
            cl_pf = st.number_input("Load Capacitance CL (pF)", 0.05, 20.0, key="fwd_cl", step=0.05, format="%.3f")

    if st.button("Verify Specifications", type="primary", use_container_width=True):
        with st.spinner("Evaluating operating point and AC/transient specifications..."):
            fwd_md, fwd_df = eng.predict_opamp(
                pm01_w, pm01_l, nm34_w, nm34_l, n5_w, n5_l,
                n7_w, n7_l, n6_w, n6_l, p8_w, p8_l,
                cc_pf, ibias_ua, vdd_v, vcm_v, cl_pf,
            )
        st.session_state.fwd_result = (fwd_md, fwd_df)

    if st.session_state.fwd_result is not None:
        fwd_md, fwd_df = st.session_state.fwd_result
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(fwd_md)

        fmap = dict(zip(fwd_df["Specification"], fwd_df["Predicted Value"]))
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("DC Gain", fmap.get("DC Gain", "—"))
        m2.metric("UGF", fmap.get("Unity-Gain Frequency (UGF)", "—"))
        m3.metric("Phase Margin", fmap.get("Phase Margin", "—"))
        m4.metric("Slew Rate", fmap.get("Slew Rate", "—"))
        m5.metric("DC Power", fmap.get("DC Power", "—"))

        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(fwd_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Export Verification Report (CSV)",
            data=fwd_df.to_csv(index=False).encode("utf-8"),
            file_name="scl180_verification_report.csv",
            mime="text/csv",
        )


# =========================================================================
# TAB 3: SPECTRE CALIBRATION (CLOSED-LOOP)
# =========================================================================
with tab3:
    st.markdown('<div class="section-label">Target Band &amp; Spectre Calibration Loop</div>', unsafe_allow_html=True)

    with st.container(border=True):
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        l_gain = r1c1.slider("Target DC Gain (dB)", 20.0, 100.0, 68.0, 0.5)
        l_tgain = r1c2.slider("Gain Tolerance (± dB)", 0.5, 10.0, 2.0, 0.5)
        l_ugf = r1c3.slider("Target UGF (MHz)", 0.5, 150.0, 20.0, 0.5)
        l_tugf = r1c4.slider("UGF Tolerance (± %)", 2.0, 30.0, 10.0, 1.0)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        l_pm = r2c1.slider("Target Phase Margin (deg)", 20.0, 90.0, 60.0, 0.5)
        l_tpm = r2c2.slider("PM Tolerance (± deg)", 1.0, 15.0, 3.0, 0.5)
        l_sr = r2c3.slider("Target Slew Rate (V/µs)", 1.0, 150.0, 15.0, 0.5)
        l_tsr = r2c4.slider("SR Tolerance (± %)", 2.0, 50.0, 20.0, 1.0)

        r3c1, r3c2, r3c3, r3c4, r3c5 = st.columns(5)
        l_cmrr = r3c1.number_input("Min CMRR (dB)", 30.0, 120.0, 70.0, 1.0)
        l_psrr = r3c2.number_input("Min PSRR+ (dB)", 20.0, 100.0, 45.0, 0.5)
        l_pwr = r3c3.number_input("Max Power (mW)", 0.01, 10.0, 0.50, 0.01, format="%.2f")
        l_cl = r3c4.number_input("Load Cap CL (pF)", 0.05, 20.0, 1.00, 0.05, format="%.2f")
        l_k = r3c5.slider("Candidates (Top-K)", 1, 5, 3, 1)

        l_active = st.multiselect(
            "Active Target Specifications",
            options=eng.ALL_SPEC_LABELS,
            default=["DC Gain", "UGF", "Phase Margin", "Slew Rate"],
        )

    l_file = st.file_uploader(
        "Upload Cadence Spectre Simulation Results (.csv or .txt)",
        type=["csv", "txt"],
    )

    b1, b2 = st.columns(2)
    gen_clicked = b1.button("Generate Candidate Batch", type="primary", use_container_width=True)
    ft_clicked = b2.button("Calibrate with Spectre Results", use_container_width=True)

    if gen_clicked:
        with st.spinner("Generating target-band candidates..."):
            md, df_out, ocn = eng.loop_generate_candidates(
                l_gain, l_tgain, l_ugf, l_tugf, l_pm, l_tpm, l_sr, l_tsr,
                l_cmrr, l_psrr, l_pwr, l_active, l_cl, l_k
            )
        st.session_state.loop_md = md
        st.session_state.loop_df = df_out
        st.session_state.loop_ocn = ocn

    st.markdown('<div class="section-label">Candidate Sizings &amp; Spectre Measurements</div>', unsafe_allow_html=True)
    edited_df = st.data_editor(
        st.session_state.loop_df,
        use_container_width=True,
        num_rows="dynamic",
        key="loop_editor",
    )

    if ft_clicked:
        with st.spinner("Updating calibration from Spectre measurements..."):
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
        st.markdown('<div class="section-label">Cadence OCEAN Export (AC_SAMPLES)</div>', unsafe_allow_html=True)
        st.code(st.session_state.loop_ocn, language="lisp")
