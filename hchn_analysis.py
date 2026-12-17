#!/usr/bin/env python3
"""
HCHN in the JKN scheme — complete analysis pipeline (Python).

High-cost, high-need (HCHN) adults in the 2024 BPJS Kesehatan Regular Sample:
cost concentration, HCHN definition, 30-day readmission, k-prototypes
segmentation (final 15-variable model), internal validation (Calinski-Harabasz,
silhouette, bootstrap Jaccard), and all supplementary tables and Figure 3.

Run stage by stage (each stage caches its results in WORK):
    python3 hchn_analysis.py build      # read .dta files, person-level table
    python3 hchn_analysis.py population # audit, concentration, HCHN, S1/S2/S9/S11, CIs, readmission
    python3 hchn_analysis.py cluster    # k-prototypes fits, candidate k, sensitivity models, profiles
    python3 hchn_analysis.py boot 3     # bootstrap stability, k = 3 (B = 500)
    python3 hchn_analysis.py boot 5     # bootstrap stability, k = 5 (B = 500)
    python3 hchn_analysis.py tables     # Tables S3-S8, S4, S6, dialysis check, Figures 1 and 3, workbook

Inputs : five BPJS .dta files in DATA (2015202401_kepesertaan, 202402_fktpkapitasi,
         202403_fkrtl, 202404_nonkapitasi, 202405_diagnosissekunder).
Outputs: aggregate tables only (OUT); individual-level intermediates stay in WORK.
Requirements: Python 3.10, pandas, numpy, matplotlib, openpyxl.
Costs are nominal 2024 Rupiah (no inflation adjustment).
"""
import os, sys, time, pickle, platform
import numpy as np
import pandas as pd

DATA = os.environ.get("HCHN_DATA", os.path.expanduser("~/Downloads/2025 3/Data Sampel Reguler Edisi 2025/data"))
OUT  = os.environ.get("HCHN_OUT",  os.path.expanduser("~/Downloads/2025 3/output_hchn_python"))
WORK = os.environ.get("HCHN_WORK", "/tmp/hchn_work")
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)

SEED = 12345
LAMBDA = 0.5                 # k-prototypes weight for binary mismatches (prespecified)
NSTART = {3: 100, 5: 200}    # random starts for the final fits
NSTART_SCREEN = 20           # random starts for candidate-k screening
B_BOOT = 500                 # bootstrap resamples
BOOT_NSTART = 3              # random starts per bootstrap fit
SIL_N = 6000                 # silhouette subsample
YEAR_END = pd.Timestamp("2024-12-31"); WINDOW = 30
CONT = ["age", "n_chronic", "n_enc", "n_inpatient", "cost_total"]
CONDS = ["dm", "htn", "ihd", "hf", "stroke", "ckd", "copd", "cancer", "tb", "liver"]
COND_CODES = {"dm": ["E10","E11","E12","E13","E14"], "htn": ["I10","I11","I12","I13","I15"],
              "ihd": ["I20","I21","I22","I23","I24","I25"], "hf": ["I50"],
              "stroke": ["I60","I61","I62","I63","I64","I67","I69"], "ckd": ["N18","N19","Z49","Z99"],
              "copd": ["J40","J41","J42","J43","J44"], "tb": ["A15","A16","A17","A18","A19"],
              "liver": ["K70","K74","K76"]}            # cancer = any C00-C97 code
K5_NAMES = {"dial": "Dialysis-enriched", "acute": "Catastrophic-acute", "canc": "Younger, cancer-enriched",
            "card": "Cardiometabolic multimorbid", "eld": "Elderly lower-complexity"}

# ----------------------------------------------------------------------------- helpers
class Tee:
    def __init__(self, path): self.f = open(path, "a", encoding="utf-8"); self.o = sys.stdout
    def write(self, s): self.o.write(s); self.f.write(s); self.f.flush()
    def flush(self): self.o.flush(); self.f.flush()

def cached(name, fn):
    """checkpoint: compute once, reuse on rerun (lets long stages be resumed)"""
    f = os.path.join(WORK, "ck_" + name + ".pkl")
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    v = fn(); pickle.dump(v, open(f, "wb")); return v
def save(obj, name): pickle.dump(obj, open(os.path.join(WORK, name + ".pkl"), "wb"))
def load(name): return pickle.load(open(os.path.join(WORK, name + ".pkl"), "rb"))
def table(df, name):
    """store an aggregate table for the workbook (and CSV)"""
    tabs = load("tables") if os.path.exists(os.path.join(WORK, "tables.pkl")) else {}
    tabs[name] = df.reset_index(drop=True) if isinstance(df, pd.DataFrame) else df
    save(tabs, "tables"); df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
def nN(k, n): return f"{int(k):,}/{int(n):,} ({100*k/n:.1f}%)" if n else "—"
def norm(s): return s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True).replace({"NAN": "", "NONE": ""})
def labmap(series, labels): return series.map({int(k): v for k, v in labels.items()})

def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float(np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / (n * x.sum()))
def wgini(x, w):
    o = np.argsort(x, kind="stable"); x = np.asarray(x, float)[o]; w = np.asarray(w, float)[o]
    F = np.cumsum(w) / w.sum(); L = np.cumsum(w * x) / np.sum(w * x)
    return float(1 - np.sum((F - np.r_[0, F[:-1]]) * (L + np.r_[0, L[:-1]])))
def top_share(x, w, p):
    """share of total held by the costliest fraction p (the boundary person is split)"""
    x = np.asarray(x, float); w = np.ones_like(x) if w is None else np.asarray(w, float)
    o = np.argsort(-x, kind="stable"); x = x[o]; w = w[o]
    cw = np.cumsum(w) / w.sum(); pw = np.r_[0, cw[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(cw > pw, np.clip((p - pw) / (cw - pw), 0, 1), (pw < p).astype(float))
    return float(np.sum(x * w * frac) / np.sum(x * w))
def w_threshold(x, w, p=0.05):
    x = np.asarray(x, float); w = np.asarray(w, float); o = np.argsort(-x, kind="stable")
    cw = np.cumsum(w[o]) / w.sum(); return float(x[o][np.argmax(cw >= p)])

# --- k-prototypes (Huang 1998), batch updates as in R clustMixType::kproto ---
def kproto(Zc, B, k, lam=LAMBDA, nstart=8, seed=SEED, iter_max=100, rng=None):
    """Random distinct observations as initial prototypes; distance = squared Euclidean
    (standardised continuous) + lam x number of binary mismatches. Returns best of nstart."""
    rng = np.random.default_rng(seed) if rng is None else rng
    n = Zc.shape[0]; best = None
    for _ in range(nstart):
        idx = rng.choice(n, k, replace=False)
        P, Q = Zc[idx].copy(), B[idx].copy(); cl = None
        for _ in range(iter_max):
            d = ((Zc[:, None, :] - P[None, :, :]) ** 2).sum(2) + lam * (B[:, None, :] != Q[None, :, :]).sum(2)
            new = d.argmin(1)
            if cl is not None and np.array_equal(new, cl): break
            cl = new
            for j in range(k):
                m = cl == j
                if m.any(): P[j] = Zc[m].mean(0); Q[j] = (B[m].mean(0) >= 0.5).astype(B.dtype)
        cost = d[np.arange(n), cl].sum()
        if len(np.unique(cl)) == k and (best is None or cost < best[0]): best = (cost, cl.copy())
    return best[1], best[0]
def build_X(h, bins):
    Z = h[CONT].values.astype(float); Zc = (Z - Z.mean(0)) / Z.std(0, ddof=1)
    return Zc, h[bins].values.astype(np.int8)
def ari(a, b):
    a = pd.factorize(np.asarray(a))[0]; b = pd.factorize(np.asarray(b))[0]
    ct = pd.crosstab(a, b).values; c2 = lambda x: x * (x - 1) / 2
    s = c2(ct).sum(); sa = c2(ct.sum(1)).sum(); sb = c2(ct.sum(0)).sum(); n = c2(ct.sum())
    e = sa * sb / n; return float((s - e) / ((sa + sb) / 2 - e))
def ch_index(X, cl):
    g = X.mean(0); u = np.unique(cl); k = len(u); n = len(X)
    Bv = sum((cl == j).sum() * ((X[cl == j].mean(0) - g) ** 2).sum() for j in u)
    Wv = sum(((X[cl == j] - X[cl == j].mean(0)) ** 2).sum() for j in u)
    return float((Bv / (k - 1)) / (Wv / (n - k)))
def silhouette(X, cl, n=SIL_N, seed=SEED):
    r = np.random.default_rng(seed); s = r.choice(len(X), n, replace=False); Xs = X[s]; c = cl[s]
    sq = (Xs ** 2).sum(1); D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * Xs @ Xs.T, 0))
    u = np.unique(c); M = np.stack([D[:, c == j].sum(1) for j in u], 1); cnt = np.array([(c == j).sum() for j in u])
    own = np.searchsorted(u, c); a = M[np.arange(n), own] / np.maximum(cnt[own] - 1, 1)
    mb = M / cnt; mb[np.arange(n), own] = np.inf; b = mb.min(1)
    return float(np.mean((b - a) / np.maximum(a, b)))
def kmeans(X, k, seed=SEED, nstart=10):
    rng = np.random.default_rng(seed); best = None
    for _ in range(nstart):
        C = X[rng.choice(len(X), k, replace=False)]
        for _ in range(100):
            cl = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
            Cn = np.array([X[cl == j].mean(0) if (cl == j).any() else C[j] for j in range(k)])
            if np.allclose(Cn, C): break
            C = Cn
        sse = ((X - C[cl]) ** 2).sum()
        if best is None or sse < best[0]: best = (sse, cl)
    return best[1]
def label_k3(h, cl):
    s = pd.DataFrame({"cl": cl, "cost": h.cost_total.values, "chr": h.n_chronic.values}).groupby("cl").mean()
    cat = s.cost.idxmax(); car = s.drop(cat).chr.idxmax()
    return np.where(cl == cat, "Catastrophic", np.where(cl == car, "Cardiometabolic", "Lower-complexity"))
def label_k5(h, cl):
    s = pd.DataFrame({"cl": cl, "cost": h.cost_total.values, "enc": h.n_enc.values, "chr": h.n_chronic.values,
                      "can": h.cancer.values}).groupby("cl").mean().sort_values("cost", ascending=False)
    top2 = s.iloc[:2]; dial = top2.enc.idxmax(); acute = [c for c in top2.index if c != dial][0]
    rest = s.iloc[2:]; canc = rest.can.idxmax(); card = rest.drop(canc).chr.idxmax()
    eld = [c for c in rest.index if c not in (canc, card)][0]
    m = {dial: K5_NAMES["dial"], acute: K5_NAMES["acute"], canc: K5_NAMES["canc"], card: K5_NAMES["card"], eld: K5_NAMES["eld"]}
    return np.array([m[c] for c in cl])

# ============================================================================ build
def read_lean(fname, cols, ids=(), cats=(), chunksize=100000):
    """Chunked .dta reader that keeps memory low: claim-ID strings are replaced by 64-bit hashes
    (used only for linkage) and code strings are stored as categoricals."""
    from pandas.api.types import union_categoricals
    parts = []
    with pd.io.stata.StataReader(os.path.join(DATA, fname), convert_categoricals=False, chunksize=chunksize) as r:
        labels = r.value_labels()
        for ch in r:
            ch = ch[cols].copy()
            for c in ids: ch[c] = pd.util.hash_array(ch[c].astype(str).values).astype(np.int64)
            for c in cats: ch[c] = ch[c].astype(str).str.strip().astype("category")
            parts.append(ch)
    for c in cats:
        u = union_categoricals([p[c] for p in parts])
        for p in parts: p[c] = pd.Categorical(p[c].astype(str), categories=u.categories)
    df = pd.concat(parts, ignore_index=True); del parts
    return df, labels

def cat_norm(s):
    """normalise a categorical code column (upper case, alphanumerics only), computed on categories"""
    s = s.astype("category"); lut = np.append(norm(pd.Series(s.cat.categories.astype(str))).values, "").astype(object)
    return pd.Series(lut[s.cat.codes.values], index=s.index)          # code -1 (missing) -> ""

def stage_build():
    t = time.time()
    with pd.io.stata.StataReader(os.path.join(DATA, "2015202401_kepesertaan.dta"), convert_categoricals=False) as r:
        kep = r.read(columns=["PSTV01","PSTV03","PSTV05","PSTV08","PSTV09_NEW","PSTV15","PSTV16","PSTV17","PSTV18"])
        lab_kep = r.value_labels()
    cols = ["PSTV01","FKL02","FKL03","FKL04","FKL05_NEW","FKL07","FKL09","FKL10","FKL13","FKL14",
            "FKL16","FKL17A","FKL18","FKL19","FKL23","FKL48"]
    fk, lab_fk = read_lean("202403_fkrtl.dta", cols, ids=["FKL02"], cats=["FKL16","FKL17A","FKL18","FKL19"])
    nk, _ = read_lean("202404_nonkapitasi.dta", ["PSTV01","PNK02","PNK03","PNK13A","PNK14","PNK18"], ids=["PNK02"], cats=["PNK13A","PNK14"])
    sec, _ = read_lean("202405_diagnosissekunder.dta", ["FKL02","FKL24","FKL24A"], ids=["FKL02"], cats=["FKL24","FKL24A"])
    kap = set()
    with pd.io.stata.StataReader(os.path.join(DATA, "202402_fktpkapitasi.dta"), convert_categoricals=False, chunksize=500000) as r:
        for ch in r: kap.update(ch["PSTV01"].unique().tolist())
    # --- FKRTL per person; rev3 readmission kept only for comparison ---
    fk["los"] = (fk.FKL04 - fk.FKL03).dt.days
    fk["inpatient"] = ((fk.los >= 1) & fk.los.notna()).astype("int8")
    fk["ritl"] = (fk.FKL10 == 2).astype("int8")
    map_ = fk.drop_duplicates("FKL02")[["FKL02","PSTV01"]]
    fk = fk.sort_values(["PSTV01","FKL03"], kind="stable")
    fk["gap_any"] = (fk.FKL03 - fk.groupby("PSTV01")["FKL04"].shift()).dt.days
    fk["readmit30_rev3"] = ((fk.inpatient == 1) & fk.gap_any.between(1, 30)).astype("int8")
    fk["FKL48"] = fk.FKL48.fillna(0)
    fkp = fk.groupby("PSTV01").agg(cost_fkrtl=("FKL48","sum"), n_enc=("FKL02","size"), n_inpatient=("inpatient","sum"),
                                   n_ritl=("ritl","sum"), readmit30_rev3=("readmit30_rev3","max"))
    nk["PNK18"] = nk.PNK18.fillna(0)
    nkp = nk.groupby("PSTV01").agg(cost_nonkap=("PNK18","sum"), n_nonkap=("PNK02","size"))
    # --- comorbidities (3-character ICD-10, any 2024 claim) ---
    sec2 = sec.merge(map_, on="FKL02", how="inner")
    dx = pd.concat([fk[["PSTV01"]].assign(icd3=fk.FKL17A.astype(str)),
                    sec2[["PSTV01"]].assign(icd3=sec2.FKL24A.astype(str)),
                    nk[["PSTV01"]].assign(icd3=nk.PNK13A.astype(str))], ignore_index=True)
    dx = dx[(dx.icd3 != "") & (dx.icd3 != "nan")]
    for k, v in COND_CODES.items(): dx[k] = dx.icd3.isin(v).astype("int8")
    dx["cancer"] = dx.icd3.str[0].eq("C").astype("int8")
    com = dx.groupby("PSTV01")[CONDS].max(); com["n_chronic"] = com[CONDS].sum(axis=1)
    # --- dialysis codes and INA-CBG N-3-15-0 ---
    fk["g18"] = cat_norm(fk.FKL18); sec2["g24"] = cat_norm(sec2.FKL24)
    dial_fk = fk.loc[(fk.FKL17A.astype(str) == "Z49") | fk.g18.str.startswith("Z49") | fk.g18.str.startswith("Z992"), ["PSTV01","FKL02"]]
    dial_sec = sec2.loc[sec2.g24.str.startswith("Z49") | sec2.g24.str.startswith("Z992"), ["PSTV01","FKL02"]]
    dial = pd.concat([dial_fk, dial_sec]).drop_duplicates().groupby("PSTV01").size().rename("n_dialysis_claims")
    hd = fk[fk.FKL19.astype(str) == "N-3-15-0"].groupby("PSTV01").size().rename("n_hd_cbg")
    z992 = set(fk.loc[fk.g18.str.startswith("Z992"), "PSTV01"]) | set(sec2.loc[sec2.g24.str.startswith("Z992"), "PSTV01"])
    ckdcore = set(dx.loc[dx.icd3.isin(["N18","N19","Z49"]), "PSTV01"])
    # --- adult cohort (all adult records in the membership file) ---
    kep["age"] = np.floor((pd.Timestamp("2024-12-31") - kep.PSTV03).dt.days / 365.25)
    dt = kep[kep.age.notna() & (kep.age >= 18)].copy()
    dt["death2024"] = (dt.PSTV18 == 2024).astype("int8")
    dt = (dt.merge(fkp, on="PSTV01", how="left").merge(nkp, on="PSTV01", how="left")
            .merge(com, on="PSTV01", how="left").merge(dial, on="PSTV01", how="left").merge(hd, on="PSTV01", how="left"))
    num = ["cost_fkrtl","cost_nonkap","n_enc","n_inpatient","n_ritl","readmit30_rev3","n_nonkap",
           "n_dialysis_claims","n_hd_cbg"] + CONDS + ["n_chronic"]
    dt[num] = dt[num].fillna(0)
    dt["cost_total"] = dt.cost_fkrtl + dt.cost_nonkap
    dt["ckd_strict"] = dt.PSTV01.isin(ckdcore | z992).astype("int8")
    dt["kap_user"] = dt.PSTV01.isin(kap).astype("int8")
    dt["female"] = (dt.PSTV05 == 2).astype("int8")
    dt["w"] = dt.PSTV15.astype(float)
    dt["status"] = labmap(dt.PSTV17, lab_kep["pstv17"]).fillna("MISSING").astype("category")
    dt["ins"] = labmap(dt.PSTV08, lab_kep["pstv08"]).fillna("MISSING").astype("category")
    for c in ["n_enc","n_inpatient","n_ritl","n_nonkap","n_dialysis_claims","n_hd_cbg","n_chronic"]: dt[c] = dt[c].astype(np.int32)
    for c in ["readmit30_rev3"] + CONDS: dt[c] = dt[c].astype(np.int8)
    dt = dt.drop(columns=["PSTV03","PSTV09_NEW","PSTV15"])
    dt = dt.sort_values("PSTV01", kind="stable").reset_index(drop=True)
    aud = {"membership rows": len(kep), "unique PSTV01": kep.PSTV01.nunique(), "adults": len(dt),
           "adult weight sum": float(dt.w.sum()), "FKRTL rows": len(fk), "FKRTL unique claim IDs": fk.FKL02.nunique(),
           "claim IDs linked to >1 person": int((fk.groupby("FKL02").PSTV01.nunique() > 1).sum()),
           "FKRTL persons not in membership file": int((~pd.Series(fk.PSTV01.unique()).isin(kep.PSTV01)).sum()),
           "FKRTL rows admitted outside 2024": int(((fk.FKL03 < "2024-01-01") | (fk.FKL03 > "2024-12-31")).sum()),
           "secondary-diagnosis claim IDs found in FKRTL, %": round(100 * pd.Series(sec.FKL02.unique()).isin(fk.FKL02).mean(), 2),
           "FKRTL cost of cohort minus source, Rp": float(dt.cost_fkrtl.sum() - fk.loc[fk.PSTV01.isin(dt.PSTV01), "FKL48"].sum()),
           "non-capitation cost of cohort minus source, Rp": float(dt.cost_nonkap.sum() - nk.loc[nk.PSTV01.isin(dt.PSTV01), "PNK18"].sum())}
    keepfk = ["PSTV01","FKL02","FKL03","FKL04","FKL05_NEW","FKL07","FKL09","FKL10","FKL13","FKL14",
              "FKL16","FKL17A","FKL18","FKL19","FKL48","inpatient","ritl","g18"]
    save(dt, "dt"); save(fk[keepfk], "fk"); save(nk, "nk"); save(sec2[["FKL02","PSTV01","g24"]], "sec2")
    save({"kep": lab_kep, "fk": lab_fk}, "labels"); save(aud, "aud_build")
    print(f"build: {len(dt):,} adults; {time.time()-t:.0f}s")

# ============================================================================ readmission
def episodes(st):
    st = st.dropna(subset=["adm","dis"]).sort_values(["PSTV01","adm","dis"], kind="stable").copy()
    st["disn"] = st.dis.values.astype("datetime64[D]").astype(np.int64)
    st["admn"] = st.adm.values.astype("datetime64[D]").astype(np.int64)
    st["prev_max"] = st.groupby("PSTV01").disn.cummax().groupby(st.PSTV01).shift()
    st["prev_rujuk"] = st.groupby("PSTV01").rujuk.shift().fillna(0)
    cont = st.prev_max.notna() & ((st.admn <= st.prev_max) | ((st.prev_rujuk == 1) & (st.admn <= st.prev_max + 1)))
    st["ep"] = (~cont).astype(int).groupby(st.PSTV01).cumsum()
    ep = st.groupby(["PSTV01","ep"], sort=False).agg(adm=("adm","min"), dis=("dis","max"), dx3=("dx3","first"),
                                                    died=("died","max")).reset_index()
    ep = ep.sort_values(["PSTV01","adm"], kind="stable")
    ep["next_adm"] = ep.groupby("PSTV01").adm.shift(-1); ep["next_dx3"] = ep.groupby("PSTV01").dx3.shift(-1)
    ep["gap"] = (ep.next_adm - ep.dis).dt.days
    ep["readmitted"] = ep.gap.between(1, WINDOW).astype(int)
    ep["readm_unpl"] = ((ep.readmitted == 1) & ~ep.next_dx3.isin(["Z49","Z51"])).astype(int)
    ep["eligible"] = ((ep.dis <= YEAR_END - pd.Timedelta(days=WINDOW)) & (ep.died == 0)).astype(int)
    return ep

# ============================================================================ population
def stage_population():
    dt = load("dt"); fk = load("fk"); fk = fk[(fk.inpatient == 1) | (fk.ritl == 1) | (fk.FKL10 == 2)].copy()
    ft = load("fk")[["FKL10","inpatient"]]; ft_tab = pd.crosstab(ft.FKL10.map({1:"RJTL",2:"RITL"}), ft.inpatient.map({0:"LOS 0",1:"LOS>=1"})).reset_index(); del ft
    # readmission (corrected definition)
    base = lambda m: fk.loc[m, ["PSTV01","FKL03","FKL04","FKL17A","FKL14"]].rename(columns={"FKL03":"adm","FKL04":"dis"}).assign(
        dx3=lambda x: x.FKL17A.astype(str), rujuk=lambda x: (x.FKL14 == 2).astype(int), died=lambda x: (x.FKL14 == 3).astype(int))
    ep = episodes(base(fk.inpatient == 1)); ep_r = episodes(base(fk.ritl == 1))
    def pp(e, tag):
        e = e[e.eligible == 1].groupby("PSTV01").agg(idx=("readmitted","size"), rd=("readmitted","sum"), rdu=("readm_unpl","sum"))
        e["any"] = (e.rd > 0).astype(int); e["anyu"] = (e.rdu > 0).astype(int); return e.add_suffix("_" + tag)
    rp = pp(ep, "los").join(pp(ep_r, "ritl"), how="outer").fillna(0)
    dt = dt.merge(rp, left_on="PSTV01", right_index=True, how="left")
    for c in rp.columns: dt[c] = dt[c].fillna(0)
    dt["readmit30_fix"] = dt.any_los.astype(int)
    table(ft_tab, "audit_inpatient_definition"); del fk
    # cohort A (published): unweighted rank rule, ties broken by ascending ID
    d = dt.sort_values("PSTV01", kind="stable").sort_values("cost_total", ascending=False, kind="stable"); del dt
    d = d.reset_index(drop=True); dt = d
    N = len(d); K = int(np.ceil(N * 0.05)); d["rk"] = np.arange(1, N + 1)
    d["highcost"] = d.rk <= K
    d["highneed"] = (d.n_chronic >= 2) | (d.cancer == 1) | (d.ckd == 1)
    d["hchn"] = d.highcost & d.highneed
    thr_u = float(d.loc[d.highcost, "cost_total"].min()); thr_w = w_threshold(d.cost_total.values, d.w.values)
    d["hchn_w"] = (d.cost_total >= thr_w) & d.highneed
    tied = int((d.cost_total == thr_u).sum()); tied_in = int(((d.cost_total == thr_u) & d.highcost).sum())
    c = d.cost_total.values; w = d.w.values; h = d.hchn.values; hw = d.hchn_w.values
    print(f"N={N:,}; high-cost={K:,}; threshold Rp {thr_u:,.0f} ({tied} tied, {tied_in} included); HCHN={h.sum():,}; weighted-threshold HCHN={hw.sum():,}")
    # concentration
    rows = []
    for pop, m in (("all adults", np.ones(N, bool)), ("utilizers", c > 0)):
        for wt in (False, True):
            ww = w[m] if wt else None
            rows.append({"population": pop, "weighted": wt, "n": int(m.sum()),
                         "top1_pct": round(100 * top_share(c[m], ww, .01), 1), "top5_pct": round(100 * top_share(c[m], ww, .05), 1),
                         "top10_pct": round(100 * top_share(c[m], ww, .10), 1),
                         "gini": round(wgini(c[m], w[m]) if wt else gini(c[m]), 3)})
    conc = pd.DataFrame(rows); table(conc, "concentration"); print(conc.to_string(index=False))
    # HCHN definitions + CIs (Taylor linearisation, weights only)
    def ci_prop(y):
        p = np.sum(w * y) / w.sum(); se = np.sqrt(np.sum(w ** 2 * (y - p) ** 2)) / w.sum(); return p, se
    def ci_ratio(y, x):
        R = np.sum(w * y) / np.sum(w * x); se = np.sqrt(np.sum(w ** 2 * (y - R * x) ** 2)) / np.sum(w * x); return R, se
    cis = []
    for lab_, (e, se) in {"HCHN prevalence, published threshold, %": ci_prop(h.astype(float)),
                          "HCHN prevalence, weighted threshold, %": ci_prop(hw.astype(float)),
                          "HCHN share of measured spend, published threshold, %": ci_ratio(c * h, c),
                          "HCHN share of measured spend, weighted threshold, %": ci_ratio(c * hw, c)}.items():
        cis.append({"estimate": lab_, "value": round(100 * e, 2), "lcl": round(100 * (e - 1.96 * se), 2), "ucl": round(100 * (e + 1.96 * se), 2)})
    table(pd.DataFrame(cis), "survey_CIs")
    defs = pd.DataFrame([{"definition": "Unweighted sample top 5% (main)", "threshold_Rp": thr_u, "n_hchn": int(h.sum()),
                          "tied_at_threshold": tied, "tied_included": tied_in},
                         {"definition": "Survey-weighted top 5%", "threshold_Rp": thr_w, "n_hchn": int(hw.sum()),
                          "tied_at_threshold": int((d.cost_total == thr_w).sum()), "tied_included": int((d.cost_total == thr_w).sum())}])
    table(defs, "hchn_definitions")
    # S1, S2
    table(pd.crosstab(d.highcost, d.highneed, margins=True).reset_index(), "S1_2x2")
    hh = d[d.hchn]; ch = hh.n_chronic >= 2; ca = hh.cancer == 1; ck = hh.ckd == 1
    table(pd.DataFrame({"cell": ["chronic only","cancer only","CKD only","chronic+cancer","chronic+CKD","cancer+CKD","all three"],
                        "n": [int(x.sum()) for x in (ch&~ca&~ck, ~ch&ca&~ck, ~ch&~ca&ck, ch&ca&~ck, ch&~ca&ck, ~ch&ca&ck, ch&ca&ck)]}), "S2_need_cells")
    # zero-cost breakdown
    ut = np.where(c > 0, "positive cost", np.where(d.n_enc + d.n_nonkap > 0, "claims, zero payment",
                  np.where(d.kap_user == 1, "capitation-only primary care", "no recorded use")))
    grp = np.where(d.PSTV18 < 2024, "died before 2024", np.where(d.status == "AKTIF", "AKTIF", np.where(d.PSTV18 == 2024, "died 2024", "non-active/other")))
    table(pd.DataFrame({"use": ut, "status": grp, "w": w}).groupby(["use","status"]).agg(n=("w","size"), weight_M=("w", lambda s: round(s.sum()/1e6, 2))).reset_index(), "audit_zero_cost")
    # S9
    TU, TW, WS = c.sum(), (c * w).sum(), w.sum()
    d["grp"] = np.where(d.hchn, "HCHN", np.where(d.highcost, "High-cost, no recorded high-need", "Outside top 5%"))
    s9 = []
    for g, x in d.groupby("grp", sort=False):
        s9.append({"group": g, "n": len(x), "population_weighted_pct": round(100 * x.w.sum() / WS, 2),
                   "spend_unweighted_pct": round(100 * x.cost_total.sum() / TU, 1), "spend_weighted_pct": round(100 * (x.cost_total * x.w).sum() / TW, 1),
                   "cost_mean_RpM": round(x.cost_total.mean() / 1e6, 2), "cost_median_RpM": round(x.cost_total.median() / 1e6, 2),
                   "age_mean": round(x.age.mean(), 1), "female_pct": round(100 * x.female.mean(), 1),
                   "readmit_corrected": nN(x.any_los.sum(), (x.idx_los > 0).sum()), "died_2024": nN(x.death2024.sum(), len(x))})
    table(pd.DataFrame(s9), "S9_highcost_groups")
    # age comparator (unweighted means; comparator = non-HCHN with positive cost)
    d["age_grp"] = pd.cut(d.age, [17, 44, 54, 64, 74, 84, np.inf], labels=["18-44","45-54","55-64","65-74","75-84","85+"])
    ag = []
    for a, x in d.groupby("age_grp", observed=True):
        H = x[x.hchn]; O = x[~x.hchn & (x.cost_total > 0)]
        ag.append({"age": a, "n_hchn": len(H), "hchn_mean_RpM": round(H.cost_total.mean() / 1e6, 1), "nonhchn_pos_mean_RpM": round(O.cost_total.mean() / 1e6, 1)})
    table(pd.DataFrame(ag), "age_group_comparison")
    # readmission audit, HCHN
    H = d[d.hchn]; el = H[H.idx_los > 0]
    table(pd.DataFrame([{"patients_rev3_definition": nN(H.readmit30_rev3.sum(), len(H)),
                         "patients_corrected": nN(H.any_los.sum(), (H.idx_los > 0).sum()),
                         "patients_corrected_excl_planned": nN(H.anyu_los.sum(), (H.idx_los > 0).sum()),
                         "patients_corrected_RITL": nN(H.any_ritl.sum(), (H.idx_ritl > 0).sum()),
                         "discharges_corrected": nN(ep[ep.PSTV01.isin(H.PSTV01) & (ep.eligible == 1)].readmitted.sum(), len(ep[ep.PSTV01.isin(H.PSTV01) & (ep.eligible == 1)])),
                         "not_assessable": int((H.idx_los == 0).sum()),
                         "cost_mean_readmitted_RpM": round(el.loc[el.any_los == 1, "cost_total"].mean() / 1e6, 2),
                         "cost_mean_eligible_not_readmitted_RpM": round(el.loc[el.any_los == 0, "cost_total"].mean() / 1e6, 2),
                         "died_2024": nN(H.death2024.sum(), len(H)),
                         "died_share_of_HCHN_spend_pct": round(100 * H.loc[H.death2024 == 1, "cost_total"].sum() / H.cost_total.sum(), 1),
                         "cost_mean_died_RpM": round(H.loc[H.death2024 == 1, "cost_total"].mean() / 1e6, 1),
                         "cost_mean_survivors_RpM": round(H.loc[H.death2024 == 0, "cost_total"].mean() / 1e6, 1)}]), "readmission_HCHN")
    # S11 population sensitivity (threshold recomputed in each cohort)
    used = (dt.n_enc + dt.n_nonkap > 0) | (dt.kap_user == 1)
    pre = dt.PSTV18 < 2024; dup = dt.status == "NON AKTIF KARNA DATA GANDA"
    coh = {"A. All adult records (main)": dt, "B. Excl. died before 2024": dt[~pre], "C. B, excl. duplicate records": dt[~pre & ~dup],
           "D. 2024 members": dt[~pre & ~dup & ((dt.status == "AKTIF") | (dt.PSTV18 == 2024) | used)]}
    s11 = []
    for k, x in coh.items():
        x = x.sort_values("PSTV01", kind="stable").sort_values("cost_total", ascending=False, kind="stable")
        n = len(x); hc = np.arange(n) < int(np.ceil(n * .05)); hn = ((x.n_chronic >= 2) | (x.cancer == 1) | (x.ckd == 1)).values
        y = hc & hn; cc = x.cost_total.values; ww = x.w.values
        s11.append({"cohort": k, "N": n, "weight_sum_M": round(ww.sum() / 1e6, 1), "zero_cost_uw": round(100 * (cc == 0).mean(), 1),
                    "zero_cost_w": round(100 * ww[cc == 0].sum() / ww.sum(), 1), "top5_uw": round(100 * top_share(cc, None, .05), 1),
                    "top5_w": round(100 * top_share(cc, ww, .05), 1), "gini_w": round(wgini(cc, ww), 3), "threshold_Rp": float(cc[hc].min()),
                    "HCHN": int(y.sum()), "HCHN_prev_w": round(100 * ww[y].sum() / ww.sum(), 2),
                    "HCHN_share_uw": round(100 * cc[y].sum() / cc.sum(), 1), "HCHN_share_w": round(100 * (cc * ww)[y].sum() / (cc * ww).sum(), 1)})
    table(pd.DataFrame(s11), "S11_population_sensitivity")
    a = load("aud_build"); table(pd.DataFrame({"item": list(a), "value": [float(v) for v in a.values()]}), "audit_reconciliation")
    save(d, "d"); save(ep, "ep")
    print(pd.DataFrame(cis).to_string(index=False)); print(pd.DataFrame(s11).to_string(index=False))

# ============================================================================ cluster
def stage_cluster():
    d = load("d"); h = d[d.hchn].copy()                    # cost-descending order
    bins = {"M15": CONDS, "M17": CONDS + ["readmit30_rev3","death2024"], "M17fix": CONDS + ["readmit30_fix","death2024"]}
    Zc, B = build_X(h, bins["M15"])
    def final_fit(k):                                      # final model: best of many single random starts
        rng = np.random.default_rng(2025); sols = [kproto(Zc, B, k, nstart=1, rng=rng) for _ in range(NSTART[k])]
        obj = np.array([o for _, o in sols]); cl = sols[int(obj.argmin())][0]
        hits = int((np.abs(obj - obj.min()) < 1e-6 * obj.min()).sum())
        print(f"M15 k={k}: objective {obj.min():.1f}, reached by {hits}/{NSTART[k]} starts")
        return {"cl": cl, "obj": float(obj.min()), "hits": hits}
    res = {k: cached(f"final_k{k}", lambda k=k: final_fit(k)) for k in (3, 5)}
    h["k3"] = label_k3(h, res[3]["cl"]); h["k5"] = label_k5(h, res[5]["cl"])
    Xkp = np.c_[Zc, np.sqrt(LAMBDA) * B]; Xe = np.c_[Zc, B]
    for k in (3, 5):
        res[k].update({"CH": round(ch_index(Xkp, res[k]["cl"]), 1), "sil": round(silhouette(Xkp, res[k]["cl"]), 3),
                       "ARI_kmeans": round(ari(res[k]["cl"], kmeans(Xe, k)), 3)})
    # candidate k
    kc = []
    for m in ("M17", "M15"):
        Zm, Bm = build_X(h, bins[m]); Xk = np.c_[Zm, np.sqrt(LAMBDA) * Bm]; Xm = np.c_[Zm, Bm]
        for k in range(2, 9):
            def one(Zm=Zm, Bm=Bm, Xk=Xk, Xm=Xm, k=k, m=m):
                cl, o = kproto(Zm, Bm, k, nstart=NSTART_SCREEN, seed=7)
                return {"model": m, "k": k, "objective": round(o, 1), "CH_kproto": round(ch_index(Xk, cl), 1), "CH_euclid": round(ch_index(Xm, cl), 1),
                        "sil_kproto": round(silhouette(Xk, cl), 3), "sil_euclid": round(silhouette(Xm, cl), 3), "smallest": int(np.bincount(cl).min())}
            kc.append(cached(f"kcand_{m}_{k}", one))
    table(pd.DataFrame(kc), "S10_k_candidates")
    # sensitivity models
    labs = {"M15_k3": h.k3.values, "M15_k5": h.k5.values}
    for m in ("M17", "M17fix"):
        Zm, Bm = build_X(h, bins[m])
        for k, ns in ((3, 40), (5, 80)):
            cl = cached(f"sens_{m}_k{k}", lambda Zm=Zm, Bm=Bm, k=k, ns=ns: kproto(Zm, Bm, k, nstart=ns, seed=2024)[0])
            labs[f"{m}_k{k}"] = label_k3(h, cl) if k == 3 else label_k5(h, cl)
    ar = pd.DataFrame([{"comparison": f"{a} vs {b}", "ARI": round(ari(labs[a], labs[b]), 3)} for a, b in
                       [("M17_k3","M15_k3"), ("M17_k5","M15_k5"), ("M17fix_k3","M15_k3"), ("M17fix_k5","M15_k5")]])
    table(ar, "ARI_models")
    xt = pd.crosstab(pd.Series(labs["M15_k3"], name="M15_k3"), pd.Series(labs["M17_k3"], name="M17_k3"))
    table(xt.map(lambda v: "<5" if 0 < v < 5 else v).reset_index(), "S13_crosstab_M15_M17_k3")   # small-cell masking
    # profiles
    def prof(seg):
        out = []
        for s, g in h.groupby(seg, sort=False):
            out.append({"segment": s, "n": len(g), "pct": round(100 * len(g) / len(h), 1), "age_mean": round(g.age.mean(), 1),
                        "n_chronic": round(g.n_chronic.mean(), 1), "enc_mean": round(g.n_enc.mean(), 1), "inpat_mean": round(g.n_inpatient.mean(), 1),
                        "cost_mean_RpM": round(g.cost_total.mean() / 1e6, 1), "cost_median_RpM": round(g.cost_total.median() / 1e6, 1),
                        "readmit": nN(g.any_los.sum(), (g.idx_los > 0).sum()), "died_2024": nN(g.death2024.sum(), len(g)),
                        "htn": round(100 * g.htn.mean()), "dm": round(100 * g.dm.mean()), "hf": round(100 * g.hf.mean()),
                        "ckd": round(100 * g.ckd.mean(), 1), "cancer": round(100 * g.cancer.mean(), 1),
                        "any_N3150_pct": round(100 * (g.n_hd_cbg > 0).mean(), 1)})
        return pd.DataFrame(out).sort_values("cost_mean_RpM").reset_index(drop=True)
    p3, p5 = prof("k3"), prof("k5"); table(p3, "profile_k3"); table(p5, "profile_k5")
    print(p3.to_string(index=False)); print(p5.to_string(index=False))
    # spending shares of the catastrophic segment
    c = d.cost_total.values; w = d.w.values; ids = set(h.PSTV01[h.k3 == "Catastrophic"])
    cat = d.PSTV01.isin(ids).values; ckc = cat & (d.ckd == 1).values
    sh = {"cat_pct_adults_uw": round(100 * cat.mean(), 3), "cat_pct_adults_w": round(100 * w[cat].sum() / w.sum(), 3),
          "cat_share_w": round(100 * (c * w)[cat].sum() / (c * w).sum(), 1), "cat_share_uw": round(100 * c[cat].sum() / c.sum(), 1),
          "ckd_pct_adults_uw": round(100 * ckc.mean(), 3), "ckd_spend_w_T": round((c * w)[ckc].sum() / 1e12, 2),
          "ckd_share_w": round(100 * (c * w)[ckc].sum() / (c * w).sum(), 1), "ckd_share_uw": round(100 * c[ckc].sum() / c.sum(), 1),
          "ckd_enc_mean": round(d.loc[ckc, "n_enc"].mean(), 1)}
    table(pd.DataFrame([sh]), "catastrophic_spend_shares"); print(sh)
    save(res, "fits"); save(h, "h")
    print({k: {a: b for a, b in v.items() if a != "cl"} for k, v in res.items()})

# ============================================================================ bootstrap
def stage_boot(k):
    h = load("h"); res = load("fits"); Zc, B = build_X(h, CONDS)
    base = res[k]["cl"]; groups = np.unique(base); n = len(h)
    f = os.path.join(WORK, f"boot_k{k}.pkl")
    st = pickle.load(open(f, "rb")) if os.path.exists(f) else {"H": [], "rng": np.random.default_rng(SEED)}
    rng = st["rng"]; t = time.time()
    while len(st["H"]) < B_BOOT and time.time() - t < 500:
        idx = rng.integers(0, n, n)
        cl, _ = kproto(Zc[idx], B[idx], k, nstart=BOOT_NSTART, rng=rng)
        u, first = np.unique(idx, return_index=True)
        ct = pd.crosstab(base[u], cl[first]).reindex(index=groups, fill_value=0).values.astype(float)
        st["H"].append((ct / (ct.sum(1, keepdims=True) + ct.sum(0, keepdims=True) - ct)).max(1))
        if len(st["H"]) % 25 == 0: pickle.dump(st, open(f, "wb"))
    pickle.dump(st, open(f, "wb"))
    print(f"bootstrap k={k}: {len(st['H'])}/{B_BOOT}")
    if len(st["H"]) == B_BOOT:
        Hm = np.array(st["H"]); lab = h["k3" if k == 3 else "k5"].values
        per = pd.DataFrame([{"k": k, "segment": lab[base == g][0], "n": int((base == g).sum()), "mean_jaccard": round(Hm[:, j].mean(), 3),
                             "median_jaccard": round(np.median(Hm[:, j]), 3), "dissolved_lt_0.5": int((Hm[:, j] < .5).sum()),
                             "recovered_ge_0.75": int((Hm[:, j] >= .75).sum())} for j, g in enumerate(groups)]).sort_values("n", ascending=False)
        table(per, f"S12_stability_k{k}"); print(per.to_string(index=False), "\nmean Jaccard", round(Hm.mean(0).mean(), 3))

# ============================================================================ tables + figures
def stage_tables():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    d = load("d"); h = load("h"); fk = load("fk"); nk = load("nk"); sec2 = load("sec2"); ep = load("ep"); L = load("labels")
    INS = {"PBPU": "PBPU (self-paying)", "PPU": "PPU (salaried)", "PBI APBN": "PBI-APBN (subsidised)", "BUKAN PEKERJA": "non-worker", "PBI APBD": "PBI-APBD"}
    def seg_table(g):
        e = ep[ep.PSTV01.isin(g.PSTV01) & (ep.eligible == 1)]
        q = lambda x: f"{x.median():.0f} ({x.quantile(.25):.0f}–{x.quantile(.75):.0f})"
        rows = [("Patients, n", f"{len(g):,}"), ("Age, mean ± SD (years)", f"{g.age.mean():.1f} ± {g.age.std():.1f}"), ("Age, median (IQR)", q(g.age)),
                ("Female, n/N (%)", nN(g.female.sum(), len(g)))]
        rows += [(f"Insurance — {INS.get(k, k)}", f"{100*v/len(g):.1f}%") for k, v in g.ins.value_counts().items()]
        rows += [("FKRTL encounters/yr, median (IQR)", q(g.n_enc)), ("Inpatient stays/yr, median (IQR)", q(g.n_inpatient)),
                 ("Patients with ≥1 all-cause readmission within 30 days of an inpatient discharge, n/N (%)", nN(g.any_los.sum(), (g.idx_los > 0).sum())),
                 ("Eligible discharges followed by readmission within 30 days, n/N (%)", nN(e.readmitted.sum(), len(e))),
                 ("Died in 2024, n/N (%)", nN(g.death2024.sum(), len(g))),
                 ("Annual cost, median / mean (Rp M)", f"{g.cost_total.median()/1e6:.1f} / {g.cost_total.mean()/1e6:.1f}")]
        return pd.DataFrame(rows, columns=["Characteristic", "Value"])
    cat = h[h.k3 == "Catastrophic"]; acu = h[h.k5 == "Catastrophic-acute"]
    table(seg_table(cat), "S3_catastrophic_k3"); table(seg_table(acu), "S7_catastrophic_acute_k5")
    # S4 facilities
    f = fk[fk.PSTV01.isin(cat.PSTV01)]; Lf = L["fk"]
    for col, key, nm in (("FKL10","fkl10","S4_service_level"), ("FKL07","fkl07","S4_ownership"), ("FKL09","fkl09","S4_hospital_type"),
                         ("FKL13","fkl13","S4_care_class"), ("FKL05_NEW","fkl05_new","S4_province")):
        s = labmap(f[col], Lf[key]).fillna("Missing")
        table((100 * s.value_counts(normalize=True)).round(1).rename("pct").reset_index().rename(columns={col: nm.split("_", 1)[1]}), nm)
    cc = pd.crosstab(labmap(f.FKL10, Lf["fkl10"]), labmap(f.FKL13, Lf["fkl13"]).fillna("Missing"), normalize="index").round(3) * 100
    table(cc.reset_index(), "S4_careclass_by_level")
    # S5 / S8 diagnosis tables
    enc = pd.concat([fk[["PSTV01"]].assign(dx3=fk.FKL17A.astype(str), g=fk.g18, cost=fk.FKL48.fillna(0)),
                     nk[["PSTV01"]].assign(dx3=nk.PNK13A.astype(str), g=cat_norm(nk.PNK14), cost=nk.PNK18.fillna(0))], ignore_index=True)
    enc = enc[enc.PSTV01.isin(h.PSTV01)]
    def dx_table(g, agg_cancer=False):
        e = enc[enc.PSTV01.isin(g.PSTV01)].copy()
        if agg_cancer: e.loc[e.dx3.str[0] == "C", "dx3"] = "C00–C97"
        seg = g.cost_total.sum(); e = e[(e.dx3 != "") & (e.dx3 != "nan")]
        by = e.groupby("dx3").agg(spend=("cost","sum"), n_pat=("PSTV01","nunique"))
        pc = g.set_index("PSTV01").cost_total
        by["med"] = e[["PSTV01","dx3"]].drop_duplicates().assign(c=lambda x: x.PSTV01.map(pc)).groupby("dx3").c.median()
        by = by.sort_values("spend", ascending=False); top = by.head(10)
        out = pd.DataFrame({"ICD-10": top.index, "% segment spend": (100 * top.spend / seg).round(1).values,
                            "% patients": (100 * top.n_pat / len(g)).round(1).values, "Median annual cost/pt (Rp M)": (top.med / 1e6).round(1).values})
        out.loc[len(out)] = [f"Others ({len(by)-10} codes)", round(100 * (seg - top.spend.sum()) / seg, 1), np.nan, np.nan]
        return out, seg
    s5, seg5 = dx_table(cat); s8, seg8 = dx_table(acu, True); table(s5, "S5_top10_dx_catastrophic"); table(s8, "S8_top10_dx_catastrophic_acute")
    def sub(g, seg):
        e = enc[enc.PSTV01.isin(g.PSTV01) & enc.dx3.isin(["Z49","Z51","Z99"])].copy()
        e["sub4"] = np.where(e.g.str.len() >= 4, e.g.str[:4], e.dx3 + " (3-char only)")
        return e.groupby(["dx3","sub4"]).agg(share=("cost", lambda s: round(100 * s.sum() / seg, 2)), patients=("PSTV01","nunique")).reset_index()
    table(sub(cat, seg5).assign(segment="Catastrophic k=3"), "Z49_Z51_Z99_catastrophic")
    table(sub(acu, seg8).assign(segment="Catastrophic-acute k=5"), "Z49_Z51_Z99_acute")
    raw = enc[enc.PSTV01.isin(acu.PSTV01) & (enc.dx3.str[0] == "C")]
    table((100 * raw.groupby("dx3").cost.sum() / seg8).round(1).sort_values(ascending=False).head(8).rename("pct").reset_index(), "S8_cancer_sites")
    # S6 infections by k = 3 segment (chi-square, 2 df: p = exp(-chi2/2))
    infx = {"Sepsis / septic shock (A40–A41, R57.2)": ["A40","A41","R572","B377"], "Pneumonia / LRTI (J12–J18, J69)": ["J12","J13","J14","J15","J16","J17","J18","J69"],
            "UTI / pyelonephritis (N39.0, N10, N30)": ["N390","N10","N12","N151","N136","N30","N34"], "Skin / soft-tissue (L02–L03, A46)": ["L02","L03","L08","A46","A480"],
            "Intra-abdominal / GI (A00–A09, K65)": ["A00","A01","A02","A03","A04","A05","A06","A07","A08","A09","K65"], "CNS infection (G00–G04, A39)": ["G00","G01","G02","G03","G04","A39","A87"],
            "Device / procedure-related (T80.2, T82.7, T83.5–6, T85.7)": ["T802","T814","T826","T827","T835","T836","T845","T846","T847","T857"],
            "Infective endocarditis (I33, I38)": ["I33","I38"], "Osteomyelitis (M86)": ["M86"], "Other infection (A49, B34, B37, B99)": ["A49","B34","B99","B37","A48"]}
    codes = pd.concat([fk.loc[fk.PSTV01.isin(h.PSTV01), ["PSTV01"]].assign(code=fk.g18), fk.loc[fk.PSTV01.isin(h.PSTV01), ["PSTV01"]].assign(code=cat_norm(fk.FKL16)),
                       sec2.loc[sec2.PSTV01.isin(h.PSTV01), ["PSTV01"]].assign(code=sec2.g24)])
    codes = codes[codes.code != ""]; inf = pd.DataFrame(index=h.index)
    for k, v in infx.items(): inf[k] = h.PSTV01.isin(set(codes.loc[codes.code.str.match("^(" + "|".join(v) + ")"), "PSTV01"])).astype(int)
    inf["Serious infection (sepsis/pneumonia/device)"] = ((inf[list(infx)[0]] + inf[list(infx)[1]] + inf[list(infx)[6]]) > 0).astype(int)
    inf["Any acute infection"] = (inf[list(infx)].sum(1) > 0).astype(int)
    order = ["Lower-complexity", "Cardiometabolic", "Catastrophic"]; rows = []
    for r in inf.columns:
        ct = pd.crosstab(h.k3, inf[r]).reindex(order); o = ct.values.astype(float)
        ex = o.sum(1, keepdims=True) * o.sum(0, keepdims=True) / o.sum(); p = np.exp(-((o - ex) ** 2 / ex).sum() / 2)
        row = {"Acute infection (ICD-10)": r}
        for s in order: row[f"{s} (n={int(ct.loc[s].sum()):,})"] = f"{100*ct.loc[s,1]/ct.loc[s].sum():.1f}%"
        row["p"] = "<0.001" if p < 0.001 else f"{p:.3f}"; rows.append(row)
    table(pd.DataFrame(rows), "S6_infection_by_segment")
    # dialysis verification per k = 5 cluster
    table(h.groupby("k5").apply(lambda g: pd.Series({"n": len(g), "any_N3150_pct": round(100 * (g.n_hd_cbg > 0).mean(), 1),
          "median_N3150_claims": g.n_hd_cbg.median(), "ge52_pct": round(100 * (g.n_hd_cbg >= 52).mean(), 1)}), include_groups=False).reset_index(), "dialysis_check_k5")
    # ---------------- Figure 1: Lorenz curves ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, (title, m) in zip(axes, (("A. All adults", np.ones(len(d), bool)), ("B. Utilizers only", d.cost_total.values > 0))):
        x = d.cost_total.values[m]; ww = d.w.values[m]
        for wt, col, lab_ in ((False, "#1F77B4", "Unweighted"), (True, "#D2691E", "Survey-weighted")):
            wv = ww if wt else np.ones_like(x); o = np.argsort(x, kind="stable")
            F = np.r_[0, np.cumsum(wv[o]) / wv.sum()]; Lc = np.r_[0, np.cumsum(wv[o] * x[o]) / np.sum(wv * x)]
            g = np.linspace(0, 1, 2001); ax.plot(g, np.interp(g, F, Lc), color=col, lw=1.6,
                                                 label=f"{lab_} (Gini {(wgini(x, ww) if wt else gini(x)):.3f})")
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1); ax.set_title(title); ax.set_aspect("equal")
        ax.set_xlabel("Cumulative share of adults"); ax.set_ylabel("Cumulative share of spend"); ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure1_Lorenz.png"), dpi=300); plt.close(fig)
    # ---------------- Figure 3: cluster heatmap ----------------
    contv = [("age","Age (yr)"), ("n_chronic","Chronic conditions"), ("n_enc","Encounters / yr"), ("n_inpatient","Inpatient stays / yr"), ("cost_total","Total cost (Rp M)")]
    binv = [("dm","Diabetes (DM)"), ("htn","Hypertension"), ("ihd","IHD (CAD)"), ("hf","Heart failure"), ("stroke","Stroke"), ("ckd","CKD"),
            ("copd","COPD"), ("cancer","Cancer"), ("tb","Tuberculosis"), ("liver","Liver disease")]
    elig = h.idx_los > 0; NL = chr(10)
    def wrap(s): return (s.replace(", ", "," + NL).replace(" multimorbid", NL + "multimorbid").replace("-complexity", "-" + NL + "complexity")
                          .replace("Dialysis-enriched", "Dialysis-" + NL + "enriched"))
    def panel(seg):
        order = h.groupby(seg).cost_total.mean().sort_values().index.tolist(); Z = []; T = []
        for v, _ in contv:
            mu, sd = h[v].mean(), h[v].std(); sc = 1e6 if v == "cost_total" else 1
            Z.append([(h.loc[h[seg] == s, v].mean() - mu) / sd for s in order])
            T.append([f"{h.loc[h[seg]==s, v].mean()/sc:.1f}{NL}({h.loc[h[seg]==s, v].median()/sc:.1f})" for s in order])
        for v, _ in binv:
            p0 = h[v].mean(); sd = np.sqrt(p0 * (1 - p0))
            Z.append([(h.loc[h[seg] == s, v].mean() - p0) / sd for s in order]); T.append([f"{100*h.loc[h[seg]==s, v].mean():.0f}%" for s in order])
        p0 = h.loc[elig, "any_los"].mean(); sd = np.sqrt(p0 * (1 - p0))
        Z.append([(h.loc[(h[seg] == s) & elig, "any_los"].mean() - p0) / sd for s in order]); T.append([f"{100*h.loc[(h[seg]==s)&elig,'any_los'].mean():.0f}%" for s in order])
        p0 = h.death2024.mean(); sd = np.sqrt(p0 * (1 - p0))
        Z.append([(h.loc[h[seg] == s, "death2024"].mean() - p0) / sd for s in order]); T.append([f"{100*h.loc[h[seg]==s,'death2024'].mean():.0f}%" for s in order])
        hdr = [wrap(s) + NL + "n={:,} ({:.1f}%)".format(int((h[seg] == s).sum()), 100 * (h[seg] == s).mean()) for s in order]
        return np.array(Z), T, hdr
    rows = [l for _, l in contv] + [l for _, l in binv] + ["30-day readmission †", "In-year mortality †"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 9.5), gridspec_kw={"width_ratios": [3, 5]})
    nrm = TwoSlopeNorm(vmin=-2.5, vcenter=0, vmax=2.5)
    for ax, (seg, title) in zip(axes, (("k3", "A.  k = 3  (primary)"), ("k5", "B.  k = 5  (exploratory)"))):
        Z, T, hdr = panel(seg); im = ax.imshow(np.clip(Z, -2.5, 2.5), cmap="coolwarm", norm=nrm, aspect="auto")
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]): ax.text(j, i, T[i][j], ha="center", va="center", fontsize=7.2 if i < 5 else 8, fontweight="bold" if i < 5 else "normal")
        ax.set_xticks(range(len(hdr))); ax.set_xticklabels(hdr, fontsize=8); ax.xaxis.tick_top()
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows if seg == "k3" else [""] * len(rows), fontsize=9)
        for y in (4.5, 14.5): ax.axhline(y, color="white", lw=4)
        ax.set_xticks(np.arange(-.5, len(hdr)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
        ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="both", length=0)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=62)
        for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01); cb.set_label("z-score (cluster value vs HCHN average)", fontsize=9)
    fig.suptitle("HCHN cluster profiles — 15 clustering variables (k-prototypes); readmission and mortality described after clustering (†)", fontsize=12, fontweight="bold", y=1.045)
    fig.text(0.5, 0.012, "Continuous: mean (median); cost in Rp millions. Binary: prevalence. † Not a clustering input; readmission = patients with ≥1 readmission among those with an eligible inpatient discharge. n = 28,606.", ha="center", fontsize=8.5)
    fig.savefig(os.path.join(OUT, "Figure3_cluster_profiles.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
    # ---------------- workbook, versions ----------------
    tabs = load("tables")
    vers = pd.DataFrame({"software": ["Python", "pandas", "numpy", "matplotlib", "platform"],
                         "version": [platform.python_version(), pd.__version__, np.__version__, matplotlib.__version__, platform.platform()]})
    tabs["software_versions"] = vers
    with pd.ExcelWriter(os.path.join(OUT, "HCHN_python_results.xlsx"), engine="openpyxl") as xw:
        for name, df in tabs.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    print("tables + figures written to", OUT)

if __name__ == "__main__":
    sys.stdout = Tee(os.path.join(OUT, "run_log.txt"))
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    print(f"\n===== {stage} {' '.join(sys.argv[2:])} — {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    {"build": stage_build, "population": stage_population, "cluster": stage_cluster, "tables": stage_tables}.get(
        stage, lambda: stage_boot(int(sys.argv[2])) if stage == "boot" else print(__doc__))()
