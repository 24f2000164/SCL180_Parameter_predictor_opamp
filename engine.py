"""
SCL180 Two-Stage Miller Op-Amp Physics-Informed Surrogate & Inverse Sizing Optimizer
Gradio App (app.py) — Tab 1: Inverse Design (Specs -> W/L Sizing), Tab 2: Forward Verification (W/L -> Specs)
"""
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import differential_evolution, minimize, root
from scipy.stats import qmc

# ================= 1. CONFIG & MODEL DEFINITIONS =================
MODEL_DIR = Path(__file__).parent / "models"
DEVICE = torch.device("cpu")

GROUPS = ["PM01", "NM34", "N5", "N7", "N6", "P8"]
NUM_FEATURES = ["log_W", "log_L", "W_over_L", "VGS_requested", "VDS_requested", "VBS_requested", "temp_C"]
CORNER_COLS = [f"corner_{c}" for c in ["FF", "FS", "SF", "SS", "TT"]]
CORNER_ORDER = ["FF", "FS", "SF", "SS", "TT"]
TARGET_TRANSFORMS = {
    "ids": "log_abs", "gm": "log", "gds": "log", "gmbs": "log", "vth": "linear",
    "cgs": "negative_log", "cgd": "negative_log", "cgb": "negative_log",
    "cdb": "negative_log", "csb": "negative_log", "cgg": "log",
}
TARGET_NAMES = list(TARGET_TRANSFORMS.keys())
VOLTAGE_IDX = {"VGS": 3, "VDS": 4, "VBS": 5}
KB_Q = 8.617333262e-5
IABSTOL = 1e-12

TARGETS = {
    "AC_GAIN_10Hz_dB":   dict(kind="lin", unit="dB"),
    "AC_UGF_Hz":         dict(kind="log", unit="Hz"),
    "AC_BW_Hz":          dict(kind="log", unit="Hz"),
    "AC_PM_deg":         dict(kind="lin", unit="deg"),
    "CMRR_dB":           dict(kind="lin", unit="dB"),
    "PSRR_PLUS_dB":      dict(kind="lin", unit="dB"),
    "POWER_W":           dict(kind="log", unit="W"),
    "SLEW_RATE_V_per_s": dict(kind="log", unit="V/s"),
}

W_LO, W_HI = 0.5, 95.0
L_LO, L_HI = 0.35, 2.0
CC_LO, CC_HI = 0.2, 5.0
IB_LO, IB_HI = 2.0, 60.0
BOUNDS = (
    [(np.log10(W_LO), np.log10(W_HI)) for _ in GROUPS]
    + [(np.log10(L_LO), np.log10(L_HI)) for _ in GROUPS]
    + [(np.log10(CC_LO), np.log10(CC_HI)), (np.log10(IB_LO), np.log10(IB_HI))]
)


class ResidualBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.block(x))


class DevMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, layers=4):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU())
        self.blocks = nn.Sequential(*[ResidualBlock(hidden) for _ in range(layers)])
        self.output_layer = nn.Linear(hidden, out_dim)

    def forward(self, x):
        return self.output_layer(self.blocks(self.input_layer(x)))


class ResidualPINN(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=192, layers=4):
        super().__init__()
        mods = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(layers - 1):
            mods += [nn.Linear(hidden, hidden), nn.SiLU()]
        mods += [nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*mods)
        self.log_var = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        return self.net(x)


# ================= 2. LOAD SAVED ARTIFACTS =================
with open(MODEL_DIR / "run_config.json", "r") as f:
    RUN_CFG = json.load(f)

XALL_COLS = RUN_CFG["XALL_cols"]
SPEC = RUN_CFG["SPEC"]

M1, M1_scalers = {}, {}
for t in ("NMOS", "PMOS"):
    ckpt = torch.load(MODEL_DIR / f"m1_v4_{t}_final.pt", map_location=DEVICE, weights_only=False)
    p = ckpt["params"]
    m = DevMLP(len(NUM_FEATURES) + len(CORNER_COLS), len(TARGET_NAMES), p["hidden"], p["layers"]).to(DEVICE)
    m.load_state_dict(ckpt["model"])
    m.eval()
    M1[t] = m.double()
    for param in M1[t].parameters():
        param.requires_grad_(False)
    M1_scalers[t] = (ckpt["sx"], ckpt["sy"])

m2_b = joblib.load(MODEL_DIR / "m2_v4" / "m2_validity_bundle.joblib")
M2 = m2_b["M2"]
M2_THR = float(m2_b["M2_THR"])

m3_meta = joblib.load(MODEL_DIR / "m3_m4_m5_v4" / "m3_m4_meta.joblib")
M3_TARGETS = m3_meta["M3_TARGETS"]
QH_M3 = m3_meta["QH_M3"]
sx_m3 = m3_meta["sx_m3"]
col_med = m3_meta["col_med"]

m3_ckpt = torch.load(MODEL_DIR / "m3_m4_m5_v4" / "m3_pinn_ens.pt", map_location=DEVICE, weights_only=False)
R_SCALE_T = torch.tensor(m3_ckpt["r_scale"], dtype=torch.float32, device=DEVICE).view(1, -1)
M3_PINN = []
for st in m3_ckpt["states"]:
    p = m3_ckpt["params"]
    m = ResidualPINN(m3_ckpt["in_dim"], m3_ckpt["out_dim"], p["hidden"], p["layers"]).to(DEVICE)
    m.load_state_dict(st)
    m.eval()
    M3_PINN.append(m)
M3_ORIG_STATES = [copy.deepcopy(m.state_dict()) for m in M3_PINN]

# Persistent Drive folder for Fine-Tuned M3_PINN weights & Spectre_Log.csv
_DRIVE_ROOT = Path("/content/drive/MyDrive/opamp_models")
FT_SAVE_DIR = (_DRIVE_ROOT / "finetuned_live") if _DRIVE_ROOT.exists() else (MODEL_DIR / "finetuned_live")
FT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
FT_WEIGHTS_PATH = FT_SAVE_DIR / "m3_pinn_finetuned.pt"
SPECTRE_LOG_PATH = FT_SAVE_DIR / "Spectre_Log.csv"

if FT_WEIGHTS_PATH.exists():
    try:
        _ft_states = torch.load(FT_WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
        for _m, _st in zip(M3_PINN, _ft_states):
            _m.load_state_dict(_st)
            _m.eval()
        print(f"Loaded persisted fine-tuned M3_PINN weights from {FT_WEIGHTS_PATH}")
    except Exception as _e:
        print(f"Could not load persisted M3_PINN weights: {_e}")

SPECTRE_HISTORY_DF = pd.read_csv(SPECTRE_LOG_PATH) if SPECTRE_LOG_PATH.exists() else pd.DataFrame()

WARM_CAND_DF = None
_warm_path = MODEL_DIR / "optimizer_out" / "all_candidates.csv"
if _warm_path.exists():
    WARM_CAND_DF = pd.read_csv(_warm_path)


# ================= 3. M1 & PATH A PHYSICS ENGINE =================
def _bc(*arrs):
    return [np.ravel(a).astype(float) for a in np.broadcast_arrays(*arrs)]


def _to_phys(Z, dev_type):
    out = {}
    for j, name in enumerate(TARGET_NAMES):
        kind, z = TARGET_TRANSFORMS[name], Z[:, j]
        if kind == "log":
            v = 10.0 ** z
        elif kind == "log_abs":
            v = (1.0 if dev_type == "NMOS" else -1.0) * (10.0 ** z)
        elif kind == "negative_log":
            v = -(10.0 ** z)
        else:
            v = z.copy()
        out[name] = v
    return out


def m1_build_X(dev_type, W_um, L_um, vgs, vds, vbs, temp=27.0, corner="TT"):
    sx, _ = M1_scalers[dev_type]
    W, L, vgs, vds, vbs, temp = _bc(W_um, L_um, vgs, vds, vbs, temp)
    n = len(W)
    Xn = np.stack([np.log10(W), np.log10(L), W / L, vgs, vds, vbs, temp], axis=1)
    c = np.broadcast_to(np.asarray(corner, dtype=object), (n,))
    oh = np.zeros((n, len(CORNER_ORDER)))
    oh[np.arange(n), [CORNER_ORDER.index(x) for x in c]] = 1.0
    return sx.transform(np.hstack([Xn, oh]))


def m1_gm_from_model(dev_type, X):
    model = M1[dev_type]
    sx, sy = M1_scalers[dev_type]
    x = torch.tensor(np.atleast_2d(np.asarray(X, float)), dtype=torch.float64, requires_grad=True)
    ym = torch.as_tensor(sy.mean_, dtype=torch.float64)
    ys = torch.as_tensor(sy.scale_, dtype=torch.float64)
    z = model(x) * ys + ym
    i_ids = TARGET_NAMES.index("ids")
    sign = 1.0 if dev_type == "NMOS" else -1.0
    ids = sign * torch.pow(10.0, z[:, i_ids])
    g = torch.autograd.grad(z[:, i_ids].sum(), x)[0]
    xs = torch.as_tensor(sx.scale_, dtype=torch.float64)
    ln10 = float(np.log(10.0))
    d = {k: ids * ln10 * g[:, VOLTAGE_IDX[k]] / xs[VOLTAGE_IDX[k]] for k in VOLTAGE_IDX}
    return {
        "ids": ids.detach().numpy(),
        "gm": (sign * d["VGS"]).detach().numpy(),
        "gds": (sign * d["VDS"]).detach().numpy(),
        "gmbs": d["VBS"].detach().numpy(),
    }


def m1_ids_jac(dev_type, W_um, L_um, vgs, vds, vbs, temp=27.0, corner="TT"):
    X = m1_build_X(dev_type, W_um, L_um, vgs, vds, vbs, temp, corner)
    a = m1_gm_from_model(dev_type, X)
    s = 1.0 if dev_type == "NMOS" else -1.0
    return a["ids"], s * a["gm"], s * a["gds"], a["gmbs"]


def m1_eval(dev_type, W_um, L_um, vgs, vds, vbs, temp=27.0, corner="TT"):
    W, L, vgs, vds, vbs, temp = _bc(W_um, L_um, vgs, vds, vbs, temp)
    X = m1_build_X(dev_type, W, L, vgs, vds, vbs, temp, corner)
    model = M1[dev_type]
    _, sy = M1_scalers[dev_type]
    with torch.no_grad():
        p = model(torch.as_tensor(X, dtype=torch.float64)).numpy()
    o = _to_phys(sy.inverse_transform(p), dev_type)
    Vt = KB_Q * (temp + 273.15)
    vov = vgs - np.abs(o["vth"])
    o["sat_margin_proxy"] = vds - np.maximum(vov, 4 * Vt)
    valid = (vgs >= 0) & (vds >= 0) & (vgs <= 1.98) & (vds <= 1.98) & (L >= 0.165) & (W >= 0.205) & (W <= 100.2)
    o["valid"] = valid & (np.abs(o["ids"]) >= IABSTOL)
    return o


NETLIST = dict(
    devices=[
        dict(name="M0", t="PMOS", d="n3",   g="n3",   s="vdd",  b="vdd", grp="PM01"),
        dict(name="M1", t="PMOS", d="n2",   g="n3",   s="vdd",  b="vdd", grp="PM01"),
        dict(name="M3", t="NMOS", d="n3",   g="vinm", s="tail", b="gnd", grp="NM34"),
        dict(name="M4", t="NMOS", d="n2",   g="vinp", s="tail", b="gnd", grp="NM34"),
        dict(name="M5", t="NMOS", d="tail", g="bias", s="gnd",  b="gnd", grp="N5"),
        dict(name="M7", t="NMOS", d="bias", g="bias", s="gnd",  b="gnd", grp="N7"),
        dict(name="M6", t="NMOS", d="out",  g="bias", s="gnd",  b="gnd", grp="N6"),
        dict(name="M8", t="PMOS", d="out",  g="n2",   s="vdd",  b="vdd", grp="P8"),
    ],
    isrc=[dict(frm="vdd", to="bias", param="IBIAS_A")],
    dc_unknown=["bias", "tail", "n3", "n2", "out"],
    dc_init=dict(bias=0.65, tail=0.25, n3=1.15, n2=1.15, out=0.90),
    ac_in=("vinp", "vinm"),
    ac_out="out",
    comp=dict(n_a="n2", n_b="out", Cc="Cc_F"),
    CL_node="out",
    roles=dict(tail="M5", second_p="M8", second_n="M6", input="M4"),
)
DEV_NAMES = [d["name"] for d in NETLIST["devices"]]
PE_METRIC_COLS = [
    "pe_ok", "all_valid", "AC_GAIN_10Hz_dB", "AC_BW_Hz", "AC_UGF_Hz",
    "AC_PM_deg", "CMRR_dB", "PSRR_PLUS_dB", "POWER_W",
    "SLEW_RATE_V_per_s", "SAT_MARGIN_MIN", "VOUT_DC",
]


def _parse_design(d):
    out = dict(d)
    out["VDD"] = float(d.get("VDD_V", 1.8))
    out["VCM"] = float(d.get("VCM_V", out["VDD"] / 2.0))
    out["IBIAS_A"] = float(d["IBIAS_uA"]) * 1e-6
    out["Cc_F"] = float(d["Cc_pF"]) * 1e-12
    out["CL_F"] = float(d.get("CL_pF", 0.5)) * 1e-12
    out["temp_C"] = float(d.get("temp_C", 27.0))
    out["corner"] = str(d.get("corner", "TT"))
    return out


def solve_dc(net, design, gmin=1e-12):
    dsg = _parse_design(design)
    nodes = net["dc_unknown"]
    idx = {n: i for i, n in enumerate(nodes)}
    n_unk = len(nodes)
    devs = net["devices"]
    W_um = np.array([float(dsg[d["grp"] + "_W_um"]) for d in devs], dtype=float)
    L_um = np.array([float(dsg[d["grp"] + "_L_um"]) for d in devs], dtype=float)
    types = [d["t"] for d in devs]
    n_idx = [i for i, t in enumerate(types) if t == "NMOS"]
    p_idx = [i for i, t in enumerate(types) if t == "PMOS"]
    fixed = {"vdd": dsg["VDD"], "gnd": 0.0, "vinp": dsg["VCM"]}
    alias = {"vinm": "out"}

    def node_v(x, name):
        name = alias.get(name, name)
        return fixed[name] if name in fixed else x[idx[name]]

    def terms(x):
        vd = np.array([node_v(x, d["d"]) for d in devs])
        vg = np.array([node_v(x, d["g"]) for d in devs])
        vs = np.array([node_v(x, d["s"]) for d in devs])
        vb = np.array([node_v(x, d["b"]) for d in devs])
        is_n = np.array([t == "NMOS" for t in types])
        return vd, vg, vs, vb, np.where(is_n, vg - vs, vs - vg), np.where(is_n, vd - vs, vs - vd), vb - vs

    def resid_and_jac(x):
        vd, vg, vs, vb, vgs, vds, vbs = terms(x)
        vgs_c, vds_c, vbs_c = np.clip(vgs, -0.2, 2.2), np.clip(vds, -0.2, 2.2), np.clip(vbs, -0.8, 0.8)
        ids_all, gm_all, gds_all, gmb_all = np.zeros(len(devs)), np.zeros(len(devs)), np.zeros(len(devs)), np.zeros(len(devs))
        for t_name, idxs in (("NMOS", n_idx), ("PMOS", p_idx)):
            ii, d_vgs, d_vds, d_vbs = m1_ids_jac(t_name, W_um[idxs], L_um[idxs], vgs_c[idxs], vds_c[idxs], vbs_c[idxs], dsg["temp_C"], dsg["corner"])
            s = 1.0 if t_name == "NMOS" else -1.0
            ids_all[idxs], gm_all[idxs], gds_all[idxs], gmb_all[idxs] = ii, s * d_vgs, s * d_vds, d_vbs
        r, J = np.zeros(n_unk), np.zeros((n_unk, n_unk))
        for k, d in enumerate(devs):
            dn, gn, sn, bn = [alias.get(d[p], d[p]) for p in ("d", "g", "s", "b")]
            i_k = ids_all[k] + gmin * (vd[k] - vs[k])
            g_g, g_d, g_b = gm_all[k], gds_all[k] + gmin, gmb_all[k]
            g_s = -(g_g + g_d + g_b)
            if dn in idx:
                ri = idx[dn]; r[ri] += i_k
                for nm, gv in ((gn, g_g), (dn, g_d), (bn, g_b), (sn, g_s)):
                    if nm in idx: J[ri, idx[nm]] += gv
            if sn in idx:
                ri = idx[sn]; r[ri] -= i_k
                for nm, gv in ((gn, g_g), (dn, g_d), (bn, g_b), (sn, g_s)):
                    if nm in idx: J[ri, idx[nm]] -= gv
        for s_ in net["isrc"]:
            if s_["to"] in idx: r[idx[s_["to"]]] -= dsg[s_["param"]]
            if s_["frm"] in idx: r[idx[s_["frm"]]] += dsg[s_["param"]]
        return r * 1e6, J * 1e6

    VDD = dsg["VDD"]
    base = np.array([net["dc_init"][n] * (VDD / 1.8) for n in nodes], dtype=float)
    starts = [base] + [np.clip(base + np.eye(n_unk)[i] * dv, 0.05, VDD - 0.05) for i in range(n_unk) for dv in (-0.25, 0.25)]
    ok, x_sol = False, None
    for x0 in starts:
        for meth in ("hybr", "lm"):
            try:
                sol = root(resid_and_jac, x0, jac=True, method=meth, tol=1e-11)
                r_chk, _ = resid_and_jac(sol.x)
                if np.all(np.isfinite(sol.x)) and np.all(sol.x > -0.15) and np.all(sol.x < VDD + 0.15) and np.max(np.abs(r_chk)) < 1e-3:
                    ok, x_sol = True, sol.x
                    break
            except Exception:
                pass
        if ok:
            break
    if not ok:
        return dict(converged=False)

    _, _, _, _, vgs, vds, vbs = terms(x_sol)
    ops = {}
    for t_name, idxs in (("NMOS", n_idx), ("PMOS", p_idx)):
        ev = m1_eval(t_name, W_um[idxs], L_um[idxs], vgs[idxs], vds[idxs], vbs[idxs], dsg["temp_C"], dsg["corner"])
        for loc_i, k in enumerate(idxs):
            ops[devs[k]["name"]] = dict(
                ids=float(abs(ev["ids"][loc_i])), gm=float(ev["gm"][loc_i]), gds=float(ev["gds"][loc_i]),
                gmb=float(ev["gmbs"][loc_i]), cgs=float(abs(ev["cgs"][loc_i])), cgd=float(abs(ev["cgd"][loc_i])),
                cgb=float(abs(ev["cgb"][loc_i])), cdb=float(abs(ev["cdb"][loc_i])), csb=float(abs(ev["csb"][loc_i])),
                sat_margin=float(ev["sat_margin_proxy"][loc_i]), valid=bool(ev["valid"][loc_i]),
            )
    return dict(converged=True, ops=ops, v={n: float(x_sol[idx[n]]) for n in nodes})


def ac_metrics(net, design, ops, ppd=25):
    dsg = _parse_design(design)
    inp, inn = net["ac_in"]
    fixed_nodes = ["vdd", "gnd", inp, inn]
    fi = {n: i for i, n in enumerate(fixed_nodes)}
    names = {d[k] for d in net["devices"] for k in ("d", "g", "s", "b")} | {net["comp"]["n_a"], net["comp"]["n_b"], net["CL_node"]}
    unk = sorted(n for n in names if n not in fi)
    ui = {n: i for i, n in enumerate(unk)}
    n = len(unk)
    G, C, Gf, Cf = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, 4)), np.zeros((n, 4))

    def put(M, Mf, r, cc, v):
        if r in ui:
            if cc in ui: M[ui[r], ui[cc]] += v
            else: Mf[ui[r], fi[cc]] += v

    def two(M, Mf, a, b, v):
        put(M, Mf, a, a, v); put(M, Mf, b, b, v); put(M, Mf, a, b, -v); put(M, Mf, b, a, -v)

    def vccs(M, Mf, dn, sn, cp, cn, g):
        put(M, Mf, dn, cp, g); put(M, Mf, dn, cn, -g); put(M, Mf, sn, cp, -g); put(M, Mf, sn, cn, g)

    for d in net["devices"]:
        o = ops[d["name"]]
        D, Gt, S, B = d["d"], d["g"], d["s"], d["b"]
        vccs(G, Gf, D, S, Gt, S, abs(o["gm"])); two(G, Gf, D, S, abs(o["gds"])); vccs(G, Gf, D, S, B, S, abs(o["gmb"]))
        two(C, Cf, Gt, S, abs(o["cgs"])); two(C, Cf, Gt, D, abs(o["cgd"])); two(C, Cf, Gt, B, abs(o["cgb"]))
        two(C, Cf, D, B, abs(o["cdb"])); two(C, Cf, S, B, abs(o["csb"]))

    two(C, Cf, net["comp"]["n_a"], net["comp"]["n_b"], dsg[net["comp"]["Cc"]])
    two(C, Cf, net["CL_node"], "gnd", dsg["CL_F"])
    Vf = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [-0.5, 1.0, 0.0]])
    f = np.logspace(1, 10, 9 * ppd + 1)
    s = 2j * np.pi * f
    try:
        V = np.linalg.solve(G[None] + s[:, None, None] * C[None], -(Gf @ Vf)[None, :, :] - s[:, None, None] * (Cf @ Vf)[None, :, :])
    except np.linalg.LinAlgError:
        return dict(AC_GAIN_10Hz_dB=np.nan, AC_BW_Hz=np.nan, AC_UGF_Hz=np.nan, AC_PM_deg=np.nan, CMRR_dB=np.nan, PSRR_PLUS_dB=np.nan)

    oi = ui[net["ac_out"]]
    H_dm, H_cm, H_dd = V[:, oi, 0], V[:, oi, 1], V[:, oi, 2]
    gdb = 20.0 * np.log10(np.abs(H_dm) + 1e-30)
    ph = np.unwrap(np.angle(H_dm)) * 180.0 / np.pi
    lf = np.log10(f)
    res = dict(
        AC_GAIN_10Hz_dB=float(gdb[0]), AC_BW_Hz=np.nan, AC_UGF_Hz=np.nan, AC_PM_deg=np.nan,
        CMRR_dB=float(20.0 * np.log10((np.abs(H_dm[0]) + 1e-30) / (np.abs(H_cm[0]) + 1e-30))),
        PSRR_PLUS_dB=float(-20.0 * np.log10(np.abs(H_dd[0]) + 1e-30)),
    )
    k = np.where((gdb[:-1] >= 0.0) & (gdb[1:] < 0.0))[0]
    if len(k):
        k = k[0]; fr = gdb[k] / (gdb[k] - gdb[k + 1])
        res["AC_UGF_Hz"] = float(10.0 ** (lf[k] + fr * (lf[k + 1] - lf[k])))
        res["AC_PM_deg"] = float(180.0 + (ph[k] + fr * (ph[k + 1] - ph[k])) - ph[0])
    k = np.where((gdb[:-1] >= gdb[0] - 3.0) & (gdb[1:] < gdb[0] - 3.0))[0]
    if len(k):
        k = k[0]; fr = (gdb[k] - (gdb[0] - 3.0)) / (gdb[k] - gdb[k + 1])
        res["AC_BW_Hz"] = float(10.0 ** (lf[k] + fr * (lf[k + 1] - lf[k])))
    return res


def pe_run(net, design):
    dsg = _parse_design(design)
    out = {k: np.nan for k in PE_METRIC_COLS}
    out.update(pe_ok=False, all_valid=False, ops=None)
    dc = solve_dc(net, dsg)
    if not dc["converged"]:
        return out
    ops, out["VOUT_DC"] = dc["ops"], dc["v"]["out"]
    out.update(ac_metrics(net, dsg, ops))
    r = net["roles"]
    out["POWER_W"] = float(dsg["VDD"] * (dsg["IBIAS_A"] + sum(ops[d["name"]]["ids"] for d in net["devices"] if d["s"] == "vdd")))
    out["SLEW_RATE_V_per_s"] = float(min(ops[r["tail"]]["ids"] / dsg["Cc_F"], ops[r["second_n"]]["ids"] / (dsg["CL_F"] + dsg["Cc_F"])))
    out["SAT_MARGIN_MIN"] = float(min(o["sat_margin"] for o in ops.values()))
    out["all_valid"] = all(o.get("valid", True) for o in ops.values())
    out["ops"] = ops
    out["pe_ok"] = True
    return out


# ================= 4. FEATURE ENGINEERING & BATCH EVALUATOR =================
def build_xall(df, PA):
    X = {}
    for g in GROUPS:
        W, L = df[f"{g}_W_um"].astype(float), df[f"{g}_L_um"].astype(float)
        X[f"lW_{g}"], X[f"lL_{g}"], X[f"lWL_{g}"], X[f"lWL_area_{g}"] = np.log10(W), np.log10(L), np.log10(W / L), np.log10(W * L)
    X["lIBIAS"] = np.log10(df["IBIAS_uA"].astype(float) * 1e-6)
    X["lCc"] = np.log10(df["Cc_pF"].astype(float) * 1e-12)
    X["VDD"], X["VCM"] = df["VDD_V"].astype(float), df["VCM_V"].astype(float)
    X["lCL"] = np.log10(df["CL_pF"].astype(float) * 1e-12)
    X["temp"] = 27.0
    X["r_tail_mirror"] = X["lWL_N5"] - X["lWL_N7"]
    X["r_s2_mirror"] = X["lWL_N6"] - X["lWL_N7"]
    X["r_s2_to_tail"] = X["lWL_N6"] - X["lWL_N5"]
    X["r_pmos_scale"] = X["lWL_P8"] - X["lWL_PM01"]
    X["r_in_to_load"] = X["lWL_NM34"] - X["lWL_PM01"]
    X["r_sys_offset"] = X["r_pmos_scale"] - (X["r_s2_to_tail"] + np.log10(2.0))
    X["P01_W_ratio"], X["N34_W_ratio"], X["is_m2_156"] = 1.0, 1.0, 1.0

    X["pe_ok"], X["pe_all_valid"] = PA["pe_ok"].astype(float), PA["all_valid"].astype(float)
    X["pe_gain_dB"], X["pe_pm_deg"] = PA["AC_GAIN_10Hz_dB"], PA["AC_PM_deg"]
    X["pe_cmrr_dB"], X["pe_psrr_dB"] = PA["CMRR_dB"], PA["PSRR_PLUS_dB"]
    X["pe_vout_dc"], X["pe_sat_min"] = PA["VOUT_DC"], PA["SAT_MARGIN_MIN"]
    for col, nm in [("AC_UGF_Hz", "pe_lugf"), ("AC_BW_Hz", "pe_lbw"), ("POWER_W", "pe_lpower"), ("SLEW_RATE_V_per_s", "pe_lsr")]:
        X[nm] = np.log10(PA[col].clip(lower=1e-30))

    sat_pen = np.zeros(len(df), dtype=float)
    for d in DEV_NAMES:
        id_d, gm_d, gds_d, mrg_d = PA[f"{d}_id"].clip(lower=1e-30), PA[f"{d}_gm"].clip(lower=1e-30), PA[f"{d}_gds"].clip(lower=1e-30), PA[f"{d}_mrg"]
        X[f"pe_{d}_lid"], X[f"pe_{d}_lgm"], X[f"pe_{d}_lgds"] = np.log10(id_d), np.log10(gm_d), np.log10(gds_d)
        X[f"pe_{d}_gmid"], X[f"pe_{d}_mrg"] = gm_d / id_d, mrg_d
        sat_pen += np.maximum(0.0, -np.nan_to_num(mrg_d, nan=0.0))
    X["pe_sat_penalty"] = sat_pen

    Cc, CL = df["Cc_pF"].astype(float) * 1e-12, df["CL_pF"].astype(float) * 1e-12
    gm0, gm4, gm8 = PA["M0_gm"].clip(lower=1e-30), PA["M4_gm"].clip(lower=1e-30), PA["M8_gm"].clip(lower=1e-30)
    gds1, gds4, gds5 = PA["M1_gds"].clip(lower=1e-30), PA["M4_gds"].clip(lower=1e-30), PA["M5_gds"].clip(lower=1e-30)
    ugf_p, fp2, fz = gm4 / (2 * np.pi * Cc), gm8 / (2 * np.pi * CL), gm8 / (2 * np.pi * Cc)
    X["pe_lugf_phys"], X["pe_lfp2"], X["pe_lfz"] = np.log10(ugf_p), np.log10(fp2), np.log10(fz)
    X["pe_l_ugf_fp2"], X["pe_l_ugf_fz"] = np.log10(ugf_p / fp2), np.log10(ugf_p / fz)
    X["pe_pm_phys"] = 90.0 - np.degrees(np.arctan(ugf_p / fp2)) - np.degrees(np.arctan(ugf_p / fz))
    X["pe_cmrr_phys"] = 20.0 * np.log10((2.0 * gm4 * gm0 / (gds5 * (gds4 + gds1))).clip(lower=1e-30))
    i5, i6 = PA["M5_id"].clip(lower=1e-30), PA["M6_id"].clip(lower=1e-30)
    X["pe_lsr_s1"], X["pe_lsr_s2"] = np.log10(i5 / Cc), np.log10((i6 - i5).clip(lower=1e-12) / (Cc + CL))
    return pd.DataFrame(X, index=df.index).reindex(columns=XALL_COLS)


def _safe_tr(arr, kind):
    v = np.asarray(arr, dtype=float)
    if kind == "log":
        out = np.full_like(v, np.nan)
        m = np.isfinite(v) & (v > 0)
        out[m] = np.log10(v[m])
        return out
    return v


def _fmt_val(v, t):
    if not np.isfinite(v):
        return "NaN"
    if t in ("AC_UGF_Hz", "AC_BW_Hz"):
        return f"{v/1e6:.3f} MHz" if v >= 1e6 else f"{v/1e3:.2f} kHz"
    if t == "SLEW_RATE_V_per_s":
        return f"{v/1e6:.2f} V/µs"
    if t == "POWER_W":
        return f"{v*1e3:.3f} mW"
    return f"{v:.2f}"


def evaluate_designs_batch(design_dicts):
    df = pd.DataFrame(design_dicts)
    rows = []
    for d in design_dicts:
        res = pe_run(NETLIST, d)
        row = {k: res.get(k, np.nan) for k in PE_METRIC_COLS}
        for nm in DEV_NAMES:
            for k in ("id", "gm", "gds", "mrg"):
                row[f"{nm}_{k}"] = np.nan
        if res.get("ops"):
            for nm in DEV_NAMES:
                o = res["ops"][nm]
                row[f"{nm}_id"], row[f"{nm}_gm"], row[f"{nm}_gds"], row[f"{nm}_mrg"] = o["ids"], o["gm"], o["gds"], o["sat_margin"]
        rows.append(row)
    PA_df = pd.DataFrame(rows, index=df.index)
    XALL_df = build_xall(df, PA_df)

    p_m2 = M2.predict_proba(XALL_df)[:, 1]
    vo = PA_df["VOUT_DC"].to_numpy(float)
    vdd = df["VDD_V"].to_numpy(float)
    phys_ok = (
        PA_df["pe_ok"].to_numpy(dtype=bool)
        & (PA_df["AC_GAIN_10Hz_dB"].to_numpy(float) > 0.0)
        & np.isfinite(PA_df["AC_PM_deg"].to_numpy(float))
        & (vo > 0.05) & (vo < vdd - 0.05)
    )
    pvalid = np.where(phys_ok, p_m2, 0.0)

    X_arr = XALL_df.to_numpy(dtype=np.float64).copy()
    nan_loc = ~np.isfinite(X_arr)
    if nan_loc.any():
        X_arr[nan_loc] = np.take(col_med, np.where(nan_loc)[1])
    X_sc = sx_m3.transform(X_arr)
    Y_pe = np.column_stack([_safe_tr(PA_df[t].values, TARGETS[t]["kind"]) for t in M3_TARGETS])
    Xt = torch.tensor(X_sc, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        Rs = np.stack([(m(Xt) * R_SCALE_T).cpu().numpy() for m in M3_PINN], axis=0)
    Y_pt, Y_sd = Y_pe + Rs.mean(axis=0), Rs.std(axis=0)

    pred = {}
    for j, t in enumerate(M3_TARGETS):
        hw = QH_M3[t] * (Y_sd[:, j] + 1e-4)
        lo = Y_pt[:, j] - hw
        hi = Y_pt[:, j] + hw
        if t == "AC_PM_deg":
            hi = np.minimum(hi, 180.0)
        pred[t] = dict(pe=Y_pe[:, j], pt=Y_pt[:, j], lo=lo, hi=hi, std=Y_sd[:, j])
    return df, PA_df, XALL_df, pred, pvalid


# ================= 5. INVERSE DESIGN (SPECS -> W/L SIZING) =================
def _vec_to_design(v, cl_pf=0.5):
    d = {"CL_pF": float(cl_pf), "temp_C": 27.0, "corner": "TT", "VDD_V": 1.8, "VCM_V": 0.9}
    k = 0
    for g in GROUPS:
        d[f"{g}_W_um"] = float(10.0 ** v[k]); k += 1
    for g in GROUPS:
        d[f"{g}_L_um"] = float(10.0 ** v[k]); k += 1
    d["Cc_pF"] = float(10.0 ** v[k]); k += 1
    d["IBIAS_uA"] = float(10.0 ** v[k]); k += 1
    return d


def _design_to_vec(row):
    v = [np.log10(row[f"{g}_W_um"]) for g in GROUPS] + [np.log10(row[f"{g}_L_um"]) for g in GROUPS]
    v += [np.log10(row["Cc_pF"]), np.log10(row["IBIAS_uA"])]
    return np.clip(v, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])


def _physics_loss(df, PA_df, XALL_df, pred, pvalid, user_specs, conservative=True, prefer_l05=True, spec_weight=25.0):
    n = len(df)
    pen = np.zeros(n, dtype=float)
    pen += np.where(PA_df["pe_ok"].to_numpy(dtype=bool), 0.0, 100.0)
    pen += np.where(PA_df["all_valid"].to_numpy(dtype=bool), 0.0, 15.0)

    sat_pen = np.zeros(n, dtype=float)
    for nm in DEV_NAMES:
        mrg = PA_df[f"{nm}_mrg"].to_numpy(float)
        sat_pen += np.maximum(0.0, 0.15 - np.nan_to_num(mrg, nan=-1.0))
    pen += 25.0 * sat_pen

    vo = PA_df["VOUT_DC"].to_numpy(float)
    vdd = df["VDD_V"].to_numpy(float)
    pen += 15.0 * (np.maximum(0.0, 0.40 - np.nan_to_num(vo, nan=0.0)) + np.maximum(0.0, np.nan_to_num(vo, nan=vdd) - (vdd - 0.40)))
    # Path A raw gain sanity guardrail: prevent M3 from hallucinating high gain on triode/failed circuits
    pe_gain = np.nan_to_num(PA_df["AC_GAIN_10Hz_dB"].to_numpy(float), nan=-50.0)
    pen += 5.0 * np.maximum(0.0, 35.0 - pe_gain)
    # OOD ensemble disagreement penalty across the 5 M3_PINN models
    pen += 5.0 * np.maximum(0.0, pred["AC_GAIN_10Hz_dB"]["std"] - 2.0)
    pen += 5.0 * np.maximum(0.0, pred["AC_UGF_Hz"]["std"] - 0.10)
    pen += 0.5 * np.abs(XALL_df["r_sys_offset"].to_numpy(float))
    # Encourage matched channel lengths L across current mirrors for accurate Spectre BSIM3 Gain
    l_n5 = np.log10(df["N5_L_um"].to_numpy(float))
    l_n7 = np.log10(df["N7_L_um"].to_numpy(float))
    l_n6 = np.log10(df["N6_L_um"].to_numpy(float))
    l_p8 = np.log10(df["P8_L_um"].to_numpy(float))
    l_p01 = np.log10(df["PM01_L_um"].to_numpy(float))
    pen += 3.0 * (np.abs(l_n5 - l_n7) + np.abs(l_n6 - l_n7) + np.abs(l_p8 - l_p01))
    pen += 25.0 * np.maximum(0.0, max(M2_THR, 0.85) - pvalid)

    for t, op, thr in user_specs:
        if t not in pred:
            continue
        cfg = TARGETS[t]
        sc = 0.10 if cfg["kind"] == "log" else 5.0
        if op == "==":
            tgt_v, lo_v, hi_v = thr
            tgt_z = float(_safe_tr([tgt_v], cfg["kind"])[0])
            lo_z = float(_safe_tr([max(lo_v, 1e-12) if cfg["kind"] == "log" else lo_v], cfg["kind"])[0])
            hi_z = float(_safe_tr([max(hi_v, 1e-12) if cfg["kind"] == "log" else hi_v], cfg["kind"])[0])
            pt = np.where(np.isfinite(pred[t]["pt"]), pred[t]["pt"], -1e3)
            out_band = np.maximum(0.0, (lo_z - pt) / sc) + np.maximum(0.0, (pt - hi_z) / sc)
            pen += float(spec_weight) * out_band + 2.5 * np.abs(pt - tgt_z) / sc
        else:
            thz = float(_safe_tr([thr], cfg["kind"])[0])
            b = (pred[t]["lo"] if op == ">=" else pred[t]["hi"]) if conservative else pred[t]["pt"]
            b = np.where(np.isfinite(b), b, -1e3 if op == ">=" else 1e3)
            mg = (b - thz) / sc if op == ">=" else (thz - b) / sc
            pen += float(spec_weight) * np.maximum(0.0, -mg)

    pw_log = np.nan_to_num(pred["POWER_W"]["pt"], nan=0.0)
    area_um2 = sum(df[f"{g}_W_um"].to_numpy(float) * df[f"{g}_L_um"].to_numpy(float) for g in GROUPS)
    l_ref_pen = sum(np.abs(np.log10(df[f"{g}_L_um"].to_numpy(float) / 0.5)) for g in GROUPS)
    obj = pw_log + 0.05 * np.log10(np.maximum(area_um2, 1.0)) + (0.15 * l_ref_pen if prefer_l05 else 0.0)
    return pen, obj


ALL_SPEC_LABELS = ["DC Gain", "UGF", "Phase Margin", "CMRR", "PSRR+", "Slew Rate", "Max Power"]

def optimize_sizing(
    gain_min, ugf_min_mhz, pm_min, cmrr_min, psrr_min, sr_min_vus, power_max_mw, cl_pf, mode, active_specs,
    gain_mode="Min", gain_tol=2.0,
    ugf_mode="Min", ugf_tol_pct=10.0,
    pm_mode="Min", pm_tol=3.0,
    sr_mode="Min", sr_tol_pct=15.0,
):
    active_set = set(active_specs or ALL_SPEC_LABELS)

    def _mk_spec(lbl, key, val, sp_mode, tol, is_pct=False):
        if sp_mode == "Exact":
            if is_pct:
                lo_b = val * (1.0 - float(tol) / 100.0)
                hi_b = val * (1.0 + float(tol) / 100.0)
            else:
                lo_b = val - float(tol)
                hi_b = val + float(tol)
            return (lbl, key, "==", (val, lo_b, hi_b), float(tol), is_pct)
        return (lbl, key, ">=", val, 0.0, False)

    all_specs = [
        _mk_spec("DC Gain", "AC_GAIN_10Hz_dB", float(gain_min), gain_mode, gain_tol, False),
        _mk_spec("UGF", "AC_UGF_Hz", float(ugf_min_mhz) * 1e6, ugf_mode, ugf_tol_pct, True),
        _mk_spec("Phase Margin", "AC_PM_deg", float(pm_min), pm_mode, pm_tol, False),
        ("CMRR", "CMRR_dB", ">=", float(cmrr_min), 0.0, False),
        ("PSRR+", "PSRR_PLUS_dB", ">=", float(psrr_min), 0.0, False),
        _mk_spec("Slew Rate", "SLEW_RATE_V_per_s", float(sr_min_vus) * 1e6, sr_mode, sr_tol_pct, True),
        ("Max Power", "POWER_W", "<=", float(power_max_mw) * 1e-3, 0.0, False),
    ]
    user_specs = [(t, op, thr) for lbl, t, op, thr, _, _ in all_specs if lbl in active_set]

    if mode.startswith("Fast"):
        n_starts, max_fev = 2, 75
    else:
        n_starts, max_fev = 4, 110

    phys_seeds = _physics_zero_offset_seeds(ugf_min_mhz, cl_pf, pwr_max_mw=power_max_mw)
    golden_seeds = [
        dict(PM01_W_um=7.0, NM34_W_um=3.0, N5_W_um=6.0, N7_W_um=6.0, N6_W_um=37.5, P8_W_um=87.0,
             PM01_L_um=0.5, NM34_L_um=0.5, N5_L_um=0.5, N7_L_um=0.5, N6_L_um=0.5, P8_L_um=0.5, Cc_pF=0.80, IBIAS_uA=12.0),
        dict(PM01_W_um=7.0, NM34_W_um=3.0, N5_W_um=6.0, N7_W_um=6.009, N6_W_um=37.5, P8_W_um=87.0,
             PM01_L_um=0.5, NM34_L_um=0.5, N5_L_um=0.5, N7_L_um=0.5, N6_L_um=0.5, P8_L_um=0.5, Cc_pF=0.55, IBIAS_uA=14.523),
        dict(PM01_W_um=7.0, NM34_W_um=3.0, N5_W_um=6.0, N7_W_um=8.266, N6_W_um=37.5, P8_W_um=87.0,
             PM01_L_um=0.5, NM34_L_um=0.5, N5_L_um=0.5, N7_L_um=0.5, N6_L_um=0.5, P8_L_um=0.5, Cc_pF=0.55, IBIAS_uA=20.0),
    ]
    init_list = [
        np.vstack([_design_to_vec(r) for r in phys_seeds]),
        np.vstack([_design_to_vec(r) for r in golden_seeds]),
    ]
    if WARM_CAND_DF is not None and len(WARM_CAND_DF):
        top_warm = WARM_CAND_DF.sort_values("pen").head(10)
        init_list.append(np.vstack([_design_to_vec(r) for _, r in top_warm.iterrows()]))
    if SPECTRE_HISTORY_DF is not None and len(SPECTRE_HISTORY_DF):
        hist_rows = []
        for _, r in SPECTRE_HISTORY_DF.tail(8).iterrows():
            try:
                hist_rows.append(_design_to_vec(r))
            except Exception:
                pass
        if hist_rows:
            init_list.append(np.vstack(hist_rows))
    pool_v = np.vstack(init_list)

    df_s, pa_s, xa_s, pr_s, pv_s = evaluate_designs_batch([_vec_to_design(v, cl_pf) for v in pool_v])
    pen_s, obj_s = _physics_loss(df_s, pa_s, xa_s, pr_s, pv_s, user_specs, conservative=True)
    top_starts = pool_v[np.argsort(pen_s + obj_s)[:n_starts]]

    lo_b = np.array([b[0] for b in BOUNDS])
    hi_b = np.array([b[1] for b in BOUNDS])
    red_idx = [0, 1, 2, 4, 12, 13]

    def _expand_6d_tab1(u6, base_v):
        v = base_v.copy()
        for k, idx_k in enumerate(red_idx):
            v[idx_k] = u6[k]
        p8_w_log = (v[0] - v[6]) + (v[4] - v[8]) - (v[2] - v[8]) + np.log10(2.0) + v[11]
        v[5] = np.clip(p8_w_log, BOUNDS[5][0], BOUNDS[5][1])
        return np.clip(v, lo_b, hi_b)

    polished_v = []
    for x0 in top_starts:
        def local_obj6(u6, bv=x0):
            vc = _expand_6d_tab1(u6, bv)
            df_, pa_, xa_, pr_, pv_ = evaluate_designs_batch([_vec_to_design(vc, cl_pf)])
            pen_, obj_ = _physics_loss(df_, pa_, xa_, pr_, pv_, user_specs, conservative=True)
            return float(pen_[0] + obj_[0])
        u0 = np.array([x0[i] for i in red_idx])
        res_p = minimize(local_obj6, u0, method="Nelder-Mead", options={"maxfev": max_fev, "xatol": 1e-2, "fatol": 1e-2})
        polished_v.append(_expand_6d_tab1(res_p.x, x0))

    df_p, pa_p, xa_p, pr_p, pv_p = evaluate_designs_batch([_vec_to_design(v, cl_pf) for v in polished_v])
    pen_p, _ = _physics_loss(df_p, pa_p, xa_p, pr_p, pv_p, user_specs, conservative=True)

    cand_df = pd.concat([df_p, df_s], ignore_index=True)
    cand_df["pen"] = np.concatenate([pen_p, pen_s])
    cand_df["pvalid"] = np.concatenate([pv_p, pv_s])
    cand_df["sat_min_mV"] = np.concatenate([pa_p["SAT_MARGIN_MIN"].values * 1e3, pa_s["SAT_MARGIN_MIN"].values * 1e3])
    for t in M3_TARGETS:
        inv = (lambda z: 10.0 ** z) if TARGETS[t]["kind"] == "log" else (lambda z: z)
        cand_df[f"pred_{t}"] = np.concatenate([inv(pr_p[t]["pt"]), inv(pr_s[t]["pt"])])
        cand_df[f"lo90_{t}"] = np.concatenate([inv(pr_p[t]["lo"]), inv(pr_s[t]["lo"])])
        cand_df[f"hi90_{t}"] = np.concatenate([inv(pr_p[t]["hi"]), inv(pr_s[t]["hi"])])

    cand_df["_dkey"] = (
        cand_df["PM01_W_um"].round(1).astype(str) + "_"
        + cand_df["NM34_W_um"].round(1).astype(str) + "_"
        + cand_df["Cc_pF"].round(2).astype(str) + "_"
        + cand_df["IBIAS_uA"].round(1).astype(str)
    )
    cand_df = cand_df.drop_duplicates(subset=["_dkey"]).drop(columns=["_dkey"]).copy()
    valid_pool = cand_df[(cand_df["pvalid"] >= 0.85) & (cand_df["sat_min_mV"] >= 150.0)]
    feas = valid_pool[valid_pool["pen"] < 0.5].sort_values("pred_POWER_W")
    if len(feas):
        top_df = feas.head(5).reset_index(drop=True)
    elif len(valid_pool):
        top_df = valid_pool.sort_values("pen").head(5).reset_index(drop=True)
    else:
        top_df = cand_df.sort_values("pen").head(5).reset_index(drop=True)
    best = top_df.iloc[0]

    sizing_cols = [f"{g}_W_um" for g in GROUPS] + [f"{g}_L_um" for g in GROUPS] + ["Cc_pF", "IBIAS_uA", "VDD_V", "VCM_V"]
    disp_sizing = top_df[sizing_cols].round(3).copy()
    disp_sizing.insert(0, "Rank", [f"#{i+1}" for i in range(len(top_df))])
    disp_sizing["Power_mW"] = (top_df["pred_POWER_W"] * 1e3).round(3)
    disp_sizing["Feasibility"] = top_df["pvalid"].round(4)
    disp_sizing["Sat_Margin_mV"] = top_df["sat_min_mV"].round(1)

    METRIC_LABELS = {
        "AC_GAIN_10Hz_dB": "DC Gain",
        "AC_UGF_Hz": "Unity-Gain Frequency (UGF)",
        "AC_BW_Hz": "-3 dB Bandwidth",
        "AC_PM_deg": "Phase Margin",
        "CMRR_dB": "CMRR",
        "PSRR_PLUS_dB": "PSRR+",
        "POWER_W": "DC Power",
        "SLEW_RATE_V_per_s": "Slew Rate",
    }

    spec_rows = []
    passed_cnt = 0
    for lbl, t, op, thr, tol_v, is_pct in all_specs:
        pt_v = float(best[f"pred_{t}"])
        lo_v = float(best[f"lo90_{t}"])
        hi_v = float(best[f"hi90_{t}"])
        if lbl in active_set:
            if op == "==":
                tgt_val, lo_b, hi_b = thr
                ok = (lo_b <= pt_v <= hi_b)
                tol_txt = f"±{tol_v:.0f}%" if is_pct else f"±{tol_v:.1f}"
                tgt_str = f"Exact {_fmt_val(tgt_val, t)} ({tol_txt})"
            elif op == ">=":
                ok = (lo_v >= thr)
                tgt_str = f">= {_fmt_val(thr, t)}"
            else:
                ok = (hi_v <= thr)
                tgt_str = f"<= {_fmt_val(thr, t)}"
            passed_cnt += int(ok)
            st = "PASS" if ok else "CHECK"
        else:
            st = "Ignored"
            tgt_str = "—"
        spec_rows.append([
            METRIC_LABELS.get(t, t),
            tgt_str,
            _fmt_val(pt_v, t),
            f"[{_fmt_val(lo_v, t)}, {_fmt_val(hi_v, t)}]",
            st,
        ])

    feas_msg = f"{len(feas)} feasible sizings found" if len(feas) else "Closest best-effort sizing found"
    summary = (
        f"**{feas_msg}** · Specs Passed: `{passed_cnt}/{len(user_specs)}` · "
        f"Feasibility: `{best['pvalid']:.4f}` · Min Saturation Margin: `{best['sat_min_mV']:.1f} mV`"
    )
    return summary, disp_sizing, pd.DataFrame(spec_rows, columns=["Specification", "Target", "Predicted", "90% Confidence Band", "Status"])


# ================= 6. FORWARD VERIFICATION (W/L -> SPECS) =================
def predict_opamp(pm01_w, pm01_l, nm34_w, nm34_l, n5_w, n5_l, n7_w, n7_l, n6_w, n6_l, p8_w, p8_l, cc_pf, ibias_ua, vdd_v, vcm_v, cl_pf):
    d = dict(
        PM01_W_um=pm01_w, PM01_L_um=pm01_l, NM34_W_um=nm34_w, NM34_L_um=nm34_l,
        N5_W_um=n5_w, N5_L_um=n5_l, N7_W_um=n7_w, N7_L_um=n7_l,
        N6_W_um=n6_w, N6_L_um=n6_l, P8_W_um=p8_w, P8_L_um=p8_l,
        Cc_pF=cc_pf, IBIAS_uA=ibias_ua, VDD_V=vdd_v, VCM_V=vcm_v, CL_pF=cl_pf, temp_C=27.0, corner="TT",
    )
    _, PA_df, _, pred, pvalid = evaluate_designs_batch([d])
    p_valid = float(pvalid[0])
    vo = float(PA_df["VOUT_DC"].iloc[0])
    sat_mv = float(PA_df["SAT_MARGIN_MIN"].iloc[0]) * 1e3
    status = "Operating Point Valid" if p_valid >= M2_THR else "Operating Point Warning"

    METRIC_LABELS = {
        "AC_GAIN_10Hz_dB": "DC Gain",
        "AC_UGF_Hz": "Unity-Gain Frequency (UGF)",
        "AC_BW_Hz": "-3 dB Bandwidth",
        "AC_PM_deg": "Phase Margin",
        "CMRR_dB": "CMRR",
        "PSRR_PLUS_dB": "PSRR+",
        "POWER_W": "DC Power",
        "SLEW_RATE_V_per_s": "Slew Rate",
    }

    spec_bounds = {}
    for t, op, thr in SPEC:
        spec_bounds.setdefault(t, {})[op] = thr

    rows_out = []
    for t in M3_TARGETS:
        inv = (lambda z: 10.0 ** z) if TARGETS[t]["kind"] == "log" else (lambda z: z)
        pt_v = inv(float(pred[t]["pt"][0]))
        lo_v = inv(float(pred[t]["lo"][0]))
        hi_v = inv(float(pred[t]["hi"][0]))
        sb = spec_bounds.get(t, {})
        ok_s = True
        if ">=" in sb and lo_v < sb[">="]:
            ok_s = False
        if "<=" in sb and hi_v > sb["<="]:
            ok_s = False
        rows_out.append([METRIC_LABELS.get(t, t), _fmt_val(pt_v, t), f"[{_fmt_val(lo_v, t)}, {_fmt_val(hi_v, t)}]", "PASS" if ok_s else "CHECK"])

    summary_md = (
        f"**{status}** · Feasibility Score: `{p_valid:.4f}` · "
        f"DC Output (`VOUT_DC`): `{vo:.4f} V` · Min Saturation Margin: `{sat_mv:.1f} mV`"
    )
    return summary_md, pd.DataFrame(rows_out, columns=["Specification", "Predicted Value", "90% Confidence Band", "Status"])




# ================= 6B. TAB 3: CADENCE CLOSED-LOOP FINE-TUNE (3 SPECS) =================
LOOP_COLS = [
    "PM01_W_um", "NM34_W_um", "N5_W_um", "N7_W_um", "N6_W_um", "P8_W_um",
    "PM01_L_um", "NM34_L_um", "N5_L_um", "N7_L_um", "N6_L_um", "P8_L_um",
    "Cc_pF", "IBIAS_uA", "VDD_V", "VCM_V", "CL_pF",
    "Pred_Gain_dB", "Pred_UGF_MHz", "Pred_PM_deg", "Pred_SR_V_per_us", "Pred_CMRR_dB", "Pred_PSRR_dB", "Pred_Power_mW",
    "Spectre_Gain_dB", "Spectre_UGF_MHz", "Spectre_PM_deg", "Spectre_SR_V_per_us", "Spectre_CMRR_dB", "Spectre_PSRR_dB", "Spectre_Power_mW",
]


def _format_ac_samples_ocn(df_out):
    if df_out is None or len(df_out) == 0:
        return "; No candidates generated yet."
    lines = ["AC_SAMPLES = list("]
    for i, r in df_out.iterrows():
        lines.append(
            f'  list("cand_{i+1}" '
            f'{r["PM01_W_um"]:.3f} {r["PM01_L_um"]:.3f} '
            f'{r["NM34_W_um"]:.3f} {r["NM34_L_um"]:.3f} '
            f'{r["N5_W_um"]:.3f} {r["N5_L_um"]:.3f} '
            f'{r["N7_W_um"]:.3f} {r["N7_L_um"]:.3f} '
            f'{r["N6_W_um"]:.3f} {r["N6_L_um"]:.3f} '
            f'{r["P8_W_um"]:.3f} {r["P8_L_um"]:.3f} '
            f'{r["Cc_pF"]:.3f} {r["IBIAS_uA"]:.3f})'
        )
    lines.append(")")
    return "\n".join(lines)


def _physics_zero_offset_seeds(ugf_tgt_mhz, cl_pf, pwr_max_mw=0.50):
    """Generate power-aware, matched-L, zero-systematic-offset analytical seeds."""
    seeds = []
    ugf_hz = float(ugf_tgt_mhz) * 1e6
    mu_cox_n = 300e-6
    ib_list = (2.5, 4.5, 7.5) if float(pwr_max_mw) <= 0.15 else (8.0, 14.0, 22.0)
    s2_mult = 2.5 if float(pwr_max_mw) <= 0.15 else 5.0
    l_list = (0.8, 1.2, 1.6, 2.0) if float(pwr_max_mw) <= 0.15 else (0.5, 0.75, 1.0, 1.4)
    for L_val in l_list:
        for Cc_pF in (0.45, 0.80, 1.40, 2.40):
            for ibias in ib_list:
                n7_w = 6.0
                n5_w = 6.0 if ibias >= 6.0 else 8.0
                i_tail = ibias * (n5_w / n7_w) * 1e-6
                gm_req = 2.0 * np.pi * ugf_hz * (Cc_pF * 1e-12)
                wl_in = np.clip((gm_req ** 2) / max(mu_cox_n * i_tail, 1e-12), 1.5, 60.0)
                nm34_w = float(np.clip(wl_in * L_val, 1.5, 85.0))
                pm01_w = float(np.clip(7.0 * (L_val / 0.5), 3.0, 45.0))
                n6_w = float(np.clip(n5_w * s2_mult, 10.0, 80.0))
                p8_w = float(np.clip(pm01_w * 2.0 * (n6_w / n5_w), 10.0, 92.0))
                seeds.append(dict(
                    PM01_W_um=pm01_w, NM34_W_um=nm34_w, N5_W_um=n5_w, N7_W_um=n7_w, N6_W_um=n6_w, P8_W_um=p8_w,
                    PM01_L_um=L_val, NM34_L_um=L_val, N5_L_um=L_val, N7_L_um=L_val, N6_L_um=L_val, P8_L_um=L_val,
                    Cc_pF=Cc_pF, IBIAS_uA=ibias,
                ))
    idx = np.linspace(0, len(seeds) - 1, 24, dtype=int)
    return [seeds[i] for i in idx]


def _run_3spec_opt(gain_tgt, tol_gain, ugf_tgt_mhz, tol_ugf_pct, pm_tgt, tol_pm, sr_tgt_vus, tol_sr_pct, cmrr_min, psrr_min, pwr_max_mw, active_loop_specs, cl_pf, top_k=3):
    aset = set(active_loop_specs or ["DC Gain", "UGF", "Phase Margin", "Slew Rate"])
    ugf_hz = float(ugf_tgt_mhz) * 1e6
    ugf_lo = ugf_hz * max(0.05, 1.0 - float(tol_ugf_pct) / 100.0)
    ugf_hi = ugf_hz * (1.0 + float(tol_ugf_pct) / 100.0)
    user_specs = []
    if "DC Gain" in aset:
        user_specs += [("AC_GAIN_10Hz_dB", ">=", float(gain_tgt) - float(tol_gain)), ("AC_GAIN_10Hz_dB", "<=", float(gain_tgt) + float(tol_gain))]
    if "UGF" in aset:
        user_specs += [("AC_UGF_Hz", ">=", ugf_lo), ("AC_UGF_Hz", "<=", ugf_hi)]
    if "Phase Margin" in aset:
        user_specs += [("AC_PM_deg", ">=", float(pm_tgt) - float(tol_pm)), ("AC_PM_deg", "<=", float(pm_tgt) + float(tol_pm))]
    if "Slew Rate" in aset:
        sr_vs = float(sr_tgt_vus) * 1e6
        user_specs += [("SLEW_RATE_V_per_s", ">=", sr_vs * max(0.05, 1.0 - float(tol_sr_pct) / 100.0))]
    if "CMRR" in aset:
        user_specs.append(("CMRR_dB", ">=", float(cmrr_min)))
    if "PSRR+" in aset:
        user_specs.append(("PSRR_PLUS_dB", ">=", float(psrr_min)))
    if "Max Power" in aset:
        user_specs.append(("POWER_W", "<=", float(pwr_max_mw) * 1e-3))

    phys_seeds = _physics_zero_offset_seeds(ugf_tgt_mhz, cl_pf, pwr_max_mw=pwr_max_mw)
    golden_seeds = [
        dict(PM01_W_um=7.00, NM34_W_um=3.00, N5_W_um=6.00, N7_W_um=6.00, N6_W_um=37.50, P8_W_um=87.00,
             PM01_L_um=0.50, NM34_L_um=0.50, N5_L_um=0.50, N7_L_um=0.50, N6_L_um=0.38, P8_L_um=0.50, Cc_pF=0.800, IBIAS_uA=20.00),
        dict(PM01_W_um=5.88, NM34_W_um=0.50, N5_W_um=5.17, N7_W_um=7.40, N6_W_um=21.56, P8_W_um=20.68,
             PM01_L_um=1.04, NM34_L_um=0.70, N5_L_um=1.00, N7_L_um=1.00, N6_L_um=1.00, P8_L_um=0.44, Cc_pF=0.532, IBIAS_uA=26.93),
        dict(PM01_W_um=8.46, NM34_W_um=10.09, N5_W_um=13.62, N7_W_um=3.23, N6_W_um=68.12, P8_W_um=39.39,
             PM01_L_um=1.20, NM34_L_um=2.00, N5_L_um=1.80, N7_L_um=1.80, N6_L_um=1.80, P8_L_um=0.70, Cc_pF=3.794, IBIAS_uA=8.84),
        dict(PM01_W_um=7.00, NM34_W_um=6.31, N5_W_um=6.00, N7_W_um=6.00, N6_W_um=37.50, P8_W_um=87.00,
             PM01_L_um=0.50, NM34_L_um=0.50, N5_L_um=0.50, N7_L_um=0.50, N6_L_um=0.50, P8_L_um=0.50, Cc_pF=0.800, IBIAS_uA=20.00),
    ]
    init_list = [
        np.vstack([_design_to_vec(r) for r in phys_seeds]),
        np.vstack([_design_to_vec(r) for r in golden_seeds]),
    ]
    if SPECTRE_HISTORY_DF is not None and len(SPECTRE_HISTORY_DF) > 0:
        hist_rows = []
        for _, r in SPECTRE_HISTORY_DF.tail(10).iterrows():
            try:
                hist_rows.append(_design_to_vec(r))
            except Exception:
                pass
        if hist_rows:
            init_list.append(np.vstack(hist_rows))
    pool_v = np.vstack(init_list)

    df_s, pa_s, xa_s, pr_s, pv_s = evaluate_designs_batch([_vec_to_design(v, cl_pf) for v in pool_v])
    pen_s, obj_s = _physics_loss(df_s, pa_s, xa_s, pr_s, pv_s, user_specs, conservative=False, prefer_l05=False, spec_weight=60.0)

    # 6-D Reduced Matched-Mirror Polish (PM01_W, NM34_W, N5_W, N6_W, Cc, IBIAS) across diverse L starts
    top_starts = pool_v[np.argsort(pen_s + obj_s)[:4]]
    lo_b = np.array([b[0] for b in BOUNDS])
    hi_b = np.array([b[1] for b in BOUNDS])
    # Indices in 14-D vector: 0:PM01_W, 1:NM34_W, 2:N5_W, 3:N7_W, 4:N6_W, 5:P8_W, 6..11:L, 12:Cc, 13:IBIAS
    red_idx = [0, 1, 2, 4, 12, 13]
    red_bounds = [BOUNDS[i] for i in red_idx]

    def _expand_6d(u6, base_v):
        v = base_v.copy()
        for k, idx_k in enumerate(red_idx):
            v[idx_k] = u6[k]
        # Enforce zero systematic offset on P8_W: (W/L)_P8 = 2 * (W/L)_PM01 * (W/L)_N6 / (W/L)_N5
        p8_w_log = (v[0] - v[6]) + (v[4] - v[8]) - (v[2] - v[8]) + np.log10(2.0) + v[11]
        v[5] = np.clip(p8_w_log, BOUNDS[5][0], BOUNDS[5][1])
        return np.clip(v, lo_b, hi_b)

    polished_v = []
    for x0 in top_starts:
        def local_obj6(u6, bv=x0):
            vc = _expand_6d(u6, bv)
            df_, pa_, xa_, pr_, pv_ = evaluate_designs_batch([_vec_to_design(vc, cl_pf)])
            pen_, obj_ = _physics_loss(df_, pa_, xa_, pr_, pv_, user_specs, conservative=False, prefer_l05=False, spec_weight=60.0)
            return float(pen_[0] + obj_[0])
        u0 = np.array([x0[i] for i in red_idx])
        res_p = minimize(local_obj6, u0, method="Nelder-Mead", options={"maxfev": 85, "xatol": 1e-2, "fatol": 1e-2})
        polished_v.append(_expand_6d(res_p.x, x0))

    df_p, pa_p, xa_p, pr_p, pv_p = evaluate_designs_batch([_vec_to_design(v, cl_pf) for v in polished_v])
    pen_p, _ = _physics_loss(df_p, pa_p, xa_p, pr_p, pv_p, user_specs, conservative=False, prefer_l05=False, spec_weight=60.0)

    cand_df = pd.concat([df_p, df_s], ignore_index=True)
    cand_df["pen"] = np.concatenate([pen_p, pen_s])
    cand_df["Pred_Gain_dB"] = np.concatenate([pr_p["AC_GAIN_10Hz_dB"]["pt"], pr_s["AC_GAIN_10Hz_dB"]["pt"]])
    cand_df["Pred_UGF_MHz"] = np.concatenate([(10.0 ** pr_p["AC_UGF_Hz"]["pt"]) / 1e6, (10.0 ** pr_s["AC_UGF_Hz"]["pt"]) / 1e6])
    cand_df["Pred_PM_deg"] = np.concatenate([pr_p["AC_PM_deg"]["pt"], pr_s["AC_PM_deg"]["pt"]])
    cand_df["Pred_SR_V_per_us"] = np.concatenate([(10.0 ** pr_p["SLEW_RATE_V_per_s"]["pt"]) / 1e6, (10.0 ** pr_s["SLEW_RATE_V_per_s"]["pt"]) / 1e6])
    cand_df["Pred_CMRR_dB"] = np.concatenate([pr_p["CMRR_dB"]["pt"], pr_s["CMRR_dB"]["pt"]])
    cand_df["Pred_PSRR_dB"] = np.concatenate([pr_p["PSRR_PLUS_dB"]["pt"], pr_s["PSRR_PLUS_dB"]["pt"]])
    cand_df["Pred_Power_mW"] = np.concatenate([(10.0 ** pr_p["POWER_W"]["pt"]) * 1e3, (10.0 ** pr_s["POWER_W"]["pt"]) * 1e3])

    cand_df["tgt_err"] = 0.0
    if "DC Gain" in aset:
        cand_df["tgt_err"] += np.abs(cand_df["Pred_Gain_dB"] - float(gain_tgt)) / max(float(tol_gain), 0.1)
    if "UGF" in aset:
        cand_df["tgt_err"] += np.abs(cand_df["Pred_UGF_MHz"] - float(ugf_tgt_mhz)) / max(float(ugf_tgt_mhz) * float(tol_ugf_pct) / 100.0, 0.1)
    if "Phase Margin" in aset:
        cand_df["tgt_err"] += np.abs(cand_df["Pred_PM_deg"] - float(pm_tgt)) / max(float(tol_pm), 0.1)
    if "Slew Rate" in aset:
        sr_floor = float(sr_tgt_vus) * (1.0 - float(tol_sr_pct) / 100.0)
        cand_df["tgt_err"] += np.maximum(0.0, sr_floor - cand_df["Pred_SR_V_per_us"]) / max(sr_floor, 0.1)
    cand_df["_dkey"] = cand_df["PM01_W_um"].round(1).astype(str) + "_" + cand_df["NM34_W_um"].round(1).astype(str) + "_" + cand_df["Cc_pF"].round(2).astype(str) + "_" + cand_df["IBIAS_uA"].round(1).astype(str)
    cand_df = cand_df.drop_duplicates(subset=["_dkey"]).drop(columns=["_dkey"]).copy()
    feas = cand_df[cand_df["pen"] < 0.5].sort_values("tgt_err")
    top_df = (feas if len(feas) else cand_df.sort_values(["tgt_err", "pen"])).head(int(top_k)).reset_index(drop=True)
    for c in ["PM01_W_um", "NM34_W_um", "N5_W_um", "N7_W_um", "N6_W_um", "P8_W_um",
              "PM01_L_um", "NM34_L_um", "N5_L_um", "N7_L_um", "N6_L_um", "P8_L_um", "Cc_pF", "IBIAS_uA"]:
        top_df[c] = top_df[c].round(3)
    for c in ["Pred_Gain_dB", "Pred_UGF_MHz", "Pred_PM_deg", "Pred_SR_V_per_us", "Pred_CMRR_dB", "Pred_PSRR_dB"]:
        top_df[c] = top_df[c].round(2)
    top_df["Pred_Power_mW"] = top_df["Pred_Power_mW"].round(3)
    for c in ["Spectre_Gain_dB", "Spectre_UGF_MHz", "Spectre_PM_deg", "Spectre_SR_V_per_us", "Spectre_CMRR_dB", "Spectre_PSRR_dB", "Spectre_Power_mW"]:
        top_df[c] = np.nan
    return top_df[LOOP_COLS], len(feas)


def loop_generate_candidates(gain_tgt, tol_gain, ugf_tgt_mhz, tol_ugf_pct, pm_tgt, tol_pm, sr_tgt_vus, tol_sr_pct, cmrr_min, psrr_min, pwr_max_mw, active_loop_specs, cl_pf, top_k):
    try:
        df_out, n_feas = _run_3spec_opt(gain_tgt, tol_gain, ugf_tgt_mhz, tol_ugf_pct, pm_tgt, tol_pm, sr_tgt_vus, tol_sr_pct, cmrr_min, psrr_min, pwr_max_mw, active_loop_specs, cl_pf, top_k=top_k)
        ocn_str = _format_ac_samples_ocn(df_out)
        msg = (
            f"### Step 1 Complete — {len(df_out)} Candidate(s) Generated (`{n_feas}` inside target band | Zero-Offset Physics + Fast Powell)\n"
            f"- Active Specs: `{', '.join(active_loop_specs or [])}` (`CL = {cl_pf:.2f} pF`)\n"
            f"- Niche `AC_SAMPLES` box se 1-click copy karke Cadence Spectre run karein aur `.csv` upload karein."
        )
        return msg, df_out, ocn_str
    except Exception as e:
        return f"### Error in Step 1: `{type(e).__name__}: {e}`", pd.DataFrame(columns=LOOP_COLS), ""


def loop_finetune_and_suggest(file_obj, feedback_df, gain_tgt, tol_gain, ugf_tgt_mhz, tol_ugf_pct, pm_tgt, tol_pm, sr_tgt_vus, tol_sr_pct, cmrr_min, psrr_min, pwr_max_mw, active_loop_specs, cl_pf, top_k):
    global SPECTRE_HISTORY_DF
    if file_obj is not None:
        if hasattr(file_obj, "read"):
            file_obj.seek(0)
            df_fb = pd.read_csv(file_obj, sep=None, engine="python")
        else:
            fpath = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
            df_fb = pd.read_csv(fpath, sep=None, engine="python")
        df_fb.columns = [str(c).strip() for c in df_fb.columns]
        if "VDD_V" not in df_fb.columns:
            df_fb["VDD_V"] = 1.8
        if "VCM_V" not in df_fb.columns:
            df_fb["VCM_V"] = 0.9
        if "CL_pF" not in df_fb.columns:
            df_fb["CL_pF"] = float(cl_pf)
    elif feedback_df is not None and len(feedback_df) > 0:
        df_fb = feedback_df.copy()
    else:
        return "### Please upload a `.csv`/`.txt` Spectre results file or fill the table first.", feedback_df, ""

    for c in ["Spectre_Gain_dB", "Spectre_UGF_MHz", "Spectre_PM_deg", "Spectre_SR_V_per_us", "Spectre_CMRR_dB", "Spectre_PSRR_dB", "Spectre_Power_mW"]:
        if c not in df_fb.columns:
            df_fb[c] = np.nan
        df_fb[c] = pd.to_numeric(df_fb[c], errors="coerce")

    valid_fb = df_fb.dropna(subset=["Spectre_Gain_dB", "Spectre_UGF_MHz", "Spectre_PM_deg"]).reset_index(drop=True)
    if len(valid_fb) == 0:
        return "### Koi valid Spectre row nahi mili — kam se kam 1 row mein `Spectre_Gain_dB`, `Spectre_UGF_MHz`, aur `Spectre_PM_deg` fill karein.", df_fb, ""

    # Auto-save Spectre feedback to Google Drive Spectre_Log.csv & update SPECTRE_HISTORY_DF
    save_cols = [c for c in LOOP_COLS if c in valid_fb.columns]
    if len(SPECTRE_HISTORY_DF) > 0:
        SPECTRE_HISTORY_DF = pd.concat([SPECTRE_HISTORY_DF, valid_fb[save_cols]], ignore_index=True)
    else:
        SPECTRE_HISTORY_DF = valid_fb[save_cols].copy()
    SPECTRE_HISTORY_DF.to_csv(SPECTRE_LOG_PATH, index=False)

    aset = set(active_loop_specs or ["DC Gain", "UGF", "Phase Margin", "Slew Rate"])
    ugf_lo_m = float(ugf_tgt_mhz) * (1.0 - float(tol_ugf_pct) / 100.0)
    ugf_hi_m = float(ugf_tgt_mhz) * (1.0 + float(tol_ugf_pct) / 100.0)
    sr_lo_v = float(sr_tgt_vus) * (1.0 - float(tol_sr_pct) / 100.0)
    sr_hi_v = float(sr_tgt_vus) * (1.0 + float(tol_sr_pct) / 100.0)
    cond = pd.Series(True, index=valid_fb.index)
    if "DC Gain" in aset:
        cond &= (np.abs(valid_fb["Spectre_Gain_dB"] - float(gain_tgt)) <= float(tol_gain))
    if "UGF" in aset:
        cond &= (valid_fb["Spectre_UGF_MHz"] >= ugf_lo_m) & (valid_fb["Spectre_UGF_MHz"] <= ugf_hi_m)
    if "Phase Margin" in aset:
        cond &= (np.abs(valid_fb["Spectre_PM_deg"] - float(pm_tgt)) <= float(tol_pm))
    if "Slew Rate" in aset and valid_fb["Spectre_SR_V_per_us"].notna().any():
        cond &= (valid_fb["Spectre_SR_V_per_us"] >= sr_lo_v)
    if "CMRR" in aset and valid_fb["Spectre_CMRR_dB"].notna().any():
        cond &= (valid_fb["Spectre_CMRR_dB"] >= float(cmrr_min))
    if "PSRR+" in aset and valid_fb["Spectre_PSRR_dB"].notna().any():
        cond &= (valid_fb["Spectre_PSRR_dB"] >= float(psrr_min))
    if "Max Power" in aset and valid_fb["Spectre_Power_mW"].notna().any():
        cond &= (valid_fb["Spectre_Power_mW"] <= float(pwr_max_mw))
    passed = valid_fb[cond]
    if len(passed) > 0:
        win = passed.iloc[0]
        win_msg = (
            f"### TARGET SATISFIED IN CADENCE SPECTRE! ({len(passed)} passing design(s) | Logged to Drive)\n"
            f"- **Spectre Measured:** `Gain = {win['Spectre_Gain_dB']:.2f} dB`, `UGF = {win['Spectre_UGF_MHz']:.2f} MHz`, `PM = {win['Spectre_PM_deg']:.2f}°`\n"
            f"- **Winning W/L (µm):** `PM01={win['PM01_W_um']}/{win['PM01_L_um']}`, `NM34={win['NM34_W_um']}/{win['NM34_L_um']}`, "
            f"`N5={win['N5_W_um']}/{win['N5_L_um']}`, `N7={win['N7_W_um']}/{win['N7_L_um']}`, `N6={win['N6_W_um']}/{win['N6_L_um']}`, `P8={win['P8_W_um']}/{win['P8_L_um']}`\n"
            f"- **Bias & Cap:** `Cc={win['Cc_pF']} pF`, `IBIAS={win['IBIAS_uA']} µA`, `VDD={win['VDD_V']} V`, `VCM={win['VCM_V']} V`"
        )
        return win_msg, df_fb, _format_ac_samples_ocn(passed)

    # Experience Replay: mix latest Spectre rows (3x) with up to 64 historical rows from Spectre_Log.csv
    replay_parts = [valid_fb] * 3
    if len(SPECTRE_HISTORY_DF) > len(valid_fb):
        hist_sub = SPECTRE_HISTORY_DF.dropna(subset=["Spectre_Gain_dB", "Spectre_UGF_MHz", "Spectre_PM_deg"])
        if len(hist_sub) > 0:
            replay_parts.append(hist_sub.sample(n=min(64, len(hist_sub)), random_state=42))
    train_fb = pd.concat(replay_parts, ignore_index=True)
    for c_d, def_v in [("VDD_V", 1.8), ("VCM_V", 0.9), ("CL_pF", float(cl_pf))]:
        if c_d not in train_fb.columns:
            train_fb[c_d] = def_v
        train_fb[c_d] = pd.to_numeric(train_fb[c_d], errors="coerce").fillna(def_v)

    design_dicts = []
    for _, r in train_fb.iterrows():
        design_dicts.append(dict(
            PM01_W_um=float(r["PM01_W_um"]), NM34_W_um=float(r["NM34_W_um"]), N5_W_um=float(r["N5_W_um"]),
            N7_W_um=float(r["N7_W_um"]), N6_W_um=float(r["N6_W_um"]), P8_W_um=float(r["P8_W_um"]),
            PM01_L_um=float(r["PM01_L_um"]), NM34_L_um=float(r["NM34_L_um"]), N5_L_um=float(r["N5_L_um"]),
            N7_L_um=float(r["N7_L_um"]), N6_L_um=float(r["N6_L_um"]), P8_L_um=float(r["P8_L_um"]),
            Cc_pF=float(r["Cc_pF"]), IBIAS_uA=float(r["IBIAS_uA"]),
            VDD_V=float(r["VDD_V"]), VCM_V=float(r["VCM_V"]), CL_pF=float(r["CL_pF"]), temp_C=27.0, corner="TT",
        ))
    _, PA_fb, XALL_fb, pr_before, _ = evaluate_designs_batch(design_dicts)

    # Filter only rows where Path A converged cleanly so NaNs never corrupt Adam gradients
    pe_g_np = PA_fb["AC_GAIN_10Hz_dB"].to_numpy(float)
    pe_u_np = np.log10(PA_fb["AC_UGF_Hz"].clip(lower=1.0).to_numpy(float))
    pe_p_np = PA_fb["AC_PM_deg"].to_numpy(float)
    ok_mask = np.isfinite(pe_g_np) & np.isfinite(pe_u_np) & np.isfinite(pe_p_np)

    loss_before_list, loss_after_list = [], []
    cal_str = "Path A did not converge on uploaded rows (skipped gradient step, logged to Spectre_Log.csv)"
    if ok_mask.any():
        ok_idx = np.where(ok_mask)[0]
        X_arr = XALL_fb.iloc[ok_idx].to_numpy(dtype=np.float64).copy()
        nan_loc = ~np.isfinite(X_arr)
        if nan_loc.any():
            X_arr[nan_loc] = np.take(col_med, np.where(nan_loc)[1])
        Xt = torch.tensor(sx_m3.transform(X_arr), dtype=torch.float32, device=DEVICE)

        idx_g = M3_TARGETS.index("AC_GAIN_10Hz_dB")
        # Build all available (col_idx, row_tensor_idx, r_target_tensor) terms across all 7 specs
        ft_specs = [
            ("AC_GAIN_10Hz_dB", "Spectre_Gain_dB", "lin", 1.0),
            ("AC_UGF_Hz", "Spectre_UGF_MHz", "log", 1e6),
            ("AC_PM_deg", "Spectre_PM_deg", "lin", 1.0),
            ("SLEW_RATE_V_per_s", "Spectre_SR_V_per_us", "log", 1e6),
            ("CMRR_dB", "Spectre_CMRR_dB", "lin", 1.0),
            ("PSRR_PLUS_dB", "Spectre_PSRR_dB", "lin", 1.0),
            ("POWER_W", "Spectre_Power_mW", "log", 1e-3),
        ]
        ft_terms = []
        for m3_col, sp_col, kind, scale_mult in ft_specs:
            if m3_col not in M3_TARGETS or sp_col not in train_fb.columns:
                continue
            sp_arr = train_fb[sp_col].to_numpy(float)[ok_idx] * scale_mult
            pe_raw = PA_fb[m3_col].to_numpy(float)[ok_idx]
            if kind == "log":
                m_ok = np.isfinite(sp_arr) & (sp_arr > 0) & np.isfinite(pe_raw) & (pe_raw > 0)
                if not m_ok.any():
                    continue
                y_sp_t = torch.tensor(np.log10(sp_arr[m_ok]), dtype=torch.float32, device=DEVICE)
                y_pe_t = torch.tensor(np.log10(pe_raw[m_ok]), dtype=torch.float32, device=DEVICE)
            else:
                m_ok = np.isfinite(sp_arr) & np.isfinite(pe_raw)
                if not m_ok.any():
                    continue
                y_sp_t = torch.tensor(sp_arr[m_ok], dtype=torch.float32, device=DEVICE)
                y_pe_t = torch.tensor(pe_raw[m_ok], dtype=torch.float32, device=DEVICE)
            c_idx = M3_TARGETS.index(m3_col)
            r_idx = torch.tensor(np.where(m_ok)[0], dtype=torch.long, device=DEVICE)
            r_tgt = (y_sp_t - y_pe_t) / R_SCALE_T[0, c_idx]
            ft_terms.append((c_idx, r_idx, r_tgt))

        r0 = ok_idx[0]
        bef_vals = {}
        for m3_col, sp_col, kind, scale_mult in ft_specs:
            v_b = float(pr_before[m3_col]["pt"][r0])
            bef_vals[m3_col] = ((10.0 ** v_b) / scale_mult) if kind == "log" else v_b
        for m_idx, m in enumerate(M3_PINN):
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
            orig_st = M3_ORIG_STATES[m_idx]
            opt = torch.optim.Adam(m.parameters(), lr=5e-4)
            for step_i in range(40):
                opt.zero_grad()
                out = m(Xt)
                loss_data = sum(torch.nn.functional.smooth_l1_loss(out[ri, ci], rt) for ci, ri, rt in ft_terms)
                if step_i == 0:
                    loss_before_list.append(float(loss_data.item()))
                loss_anchor = sum(((p - orig_st[n].to(DEVICE)) ** 2).mean() for n, p in m.named_parameters() if n in orig_st)
                (loss_data + 1e-2 * loss_anchor).backward()
                opt.step()
            with torch.no_grad():
                out_a = m(Xt)
                loss_a = sum(torch.nn.functional.smooth_l1_loss(out_a[ri, ci], rt) for ci, ri, rt in ft_terms)
                loss_after_list.append(float(loss_a.item()))
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)

        # Auto-save updated M3_PINN weights to Google Drive
        torch.save([m.state_dict() for m in M3_PINN], FT_WEIGHTS_PATH)
        with torch.no_grad():
            rs_after = np.stack([(m(Xt[:1]) * R_SCALE_T).cpu().numpy() for m in M3_PINN], axis=0).mean(axis=0)
            parts = []
            for m3_col, sp_col, kind, scale_mult in ft_specs:
                if sp_col not in train_fb.columns:
                    continue
                sp_v = float(train_fb[sp_col].iloc[r0])
                if not np.isfinite(sp_v):
                    continue
                c_i = M3_TARGETS.index(m3_col)
                pe_v = float(PA_fb[m3_col].iloc[r0])
                if kind == "log":
                    aft_v = (10.0 ** (np.log10(max(pe_v, 1e-30)) + float(rs_after[0, c_i]))) / scale_mult
                else:
                    aft_v = pe_v + float(rs_after[0, c_i])
                short_nm = sp_col.replace("Spectre_", "")
                parts.append(f"`{short_nm}`: Act=`{sp_v:.2f}` | `{bef_vals[m3_col]:.2f}`->**`{aft_v:.2f}`**")
        cal_str = (
            f"Residual Loss ({len(ft_terms)} specs): `{np.mean(loss_before_list):.4f}` -> **`{np.mean(loss_after_list):.4f}`**\n"
            f"  - **Row #1 Calibration:** " + " ; ".join(parts)
        )

    next_df, n_feas = _run_3spec_opt(gain_tgt, tol_gain, ugf_tgt_mhz, tol_ugf_pct, pm_tgt, tol_pm, sr_tgt_vus, tol_sr_pct, cmrr_min, psrr_min, pwr_max_mw, active_loop_specs, cl_pf, top_k=top_k)
    ocn_str = _format_ac_samples_ocn(next_df)
    msg = (
        f"### Fine-Tune Saved to Drive! (`{len(SPECTRE_HISTORY_DF)}` total Spectre rows logged) -> Next {len(next_df)} Candidate(s) Ready (`{n_feas}` in band)\n"
        f"- **Calibration Proof:** {cal_str}\n"
        f"- **Saved:** `{FT_WEIGHTS_PATH.name}` & `{SPECTRE_LOG_PATH.name}`\n"
        f"- Niche `AC_SAMPLES` box se 1-click copy karke next Cadence Spectre round run karein."
    )
    return msg, next_df, ocn_str