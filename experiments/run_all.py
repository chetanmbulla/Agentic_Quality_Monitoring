"""Reproduce every table and figure of the chapter.

    python experiments/run_all.py --data_dir data --out results --seeds 3

Experiments
    E1  defect-prediction benchmark (chronological + stratified 5-fold CV)
    E2  ablation of the agentic components
    E3  cost-aware decision policies + cost-ratio sensitivity
    E4  autonomous monitoring and drift adaptation on data streams
    E5  explainability: global importance, stability, fidelity, sparsity
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from agentic_qm import (AQMConfig, AQMOrchestrator, CostModel, DecisionAgent,
                        DiagnosticAgent, MonitoringAgent, Preprocessor,
                        chrono_split, load_dataset)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": 110,
                     "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"AQM": "#1f4e79", "XGB": "#c55a11", "RF": "#548235", "LR": "#7f6000",
       "SVM": "#7030a0", "IForest": "#808080", "PCA-SPC": "#bf9000"}
DS_LABEL = {"secom": "SECOM", "ai4i": "AI4I 2020"}


# ==========================================================================
# helpers
# ==========================================================================
def gmean_threshold(scores, y):
    fpr, tpr, thr = roc_curve(y, scores)
    g = np.sqrt(tpr * (1 - fpr))
    return thr[np.argmax(g)]


def metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
    rec = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    return {"ROC-AUC": roc_auc_score(y, s), "PR-AUC": average_precision_score(y, s),
            "Recall": rec, "Specificity": spec, "G-mean": np.sqrt(rec * spec),
            "F1": 2 * prec * rec / max(1e-12, prec + rec),
            "MCC": matthews_corrcoef(y, pred)}


class SkModel:
    """Preprocessor + scikit-learn estimator; threshold from 3-fold OOF."""

    def __init__(self, make, seed):
        self.make, self.seed = make, seed

    def _fit1(self, X, y):
        pp = Preprocessor().fit(X)
        est = self.make(self.seed).fit(pp.transform(X), y)
        return pp, est

    @staticmethod
    def _score1(m, X):
        pp, est = m
        Z = pp.transform(X)
        if hasattr(est, "predict_proba"):
            return est.predict_proba(Z)[:, 1]
        return est.decision_function(Z)

    def fit(self, X, y):
        oof = np.zeros(len(y))
        for tr, va in StratifiedKFold(3, shuffle=True, random_state=self.seed).split(X, y):
            oof[va] = self._score1(self._fit1(X.iloc[tr], y[tr]), X.iloc[va])
        self.thr = gmean_threshold(oof, y)
        self.m = self._fit1(X, y)
        return self

    def score(self, X):
        return self._score1(self.m, X)


class XGBSingle(SkModel):
    def __init__(self, seed):
        super().__init__(None, seed)

    def _fit1(self, X, y):
        pp = Preprocessor().fit(X)
        return pp, DiagnosticAgent(1, seed=self.seed).fit(pp.transform(X), y)

    @staticmethod
    def _score1(m, X):
        return m[1].predict(m[0].transform(X))[0]


class Unsupervised(SkModel):
    """Classical SPC (PCA T^2 / SPE) or Isolation Forest, fit on good lots."""

    def __init__(self, kind, seed):
        super().__init__(None, seed); self.kind = kind

    def _fit1(self, X, y):
        pp = Preprocessor().fit(X)
        return pp, MonitoringAgent(seed=self.seed).fit(pp.transform(X), y), self.kind

    @staticmethod
    def _score1(m, X):
        pp, mon, kind = m
        a = mon.assess(pp.transform(X))
        if kind == "iso":
            return a["iso_ratio"].values
        return np.maximum(a["t2_ratio"], a["spe_ratio"]).values


class AQMModel:
    def __init__(self, seed, **cfg):
        self.cfg = AQMConfig(seed=seed, **cfg)

    def fit(self, X, y):
        self.o = AQMOrchestrator(self.cfg).fit(X, y)
        self.thr = gmean_threshold(self.o.oof["p"], y)
        return self

    def score(self, X):
        self.out = self.o.process(X)
        return self.out["risk"].values


def model_zoo(seed):
    return {
        "LR": lambda: SkModel(lambda s: LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=3000), seed),
        "SVM": lambda: SkModel(lambda s: SVC(C=1.0, gamma="scale",
                                             class_weight="balanced"), seed),
        "RF": lambda: SkModel(lambda s: RandomForestClassifier(
            500, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=s), seed),
        "XGB": lambda: XGBSingle(seed),
        "PCA-SPC": lambda: Unsupervised("spc", seed),
        "IForest": lambda: Unsupervised("iso", seed),
        "AQM": lambda: AQMModel(seed),
    }


def mean_std(df, keys):
    g = df.groupby(keys)
    m, s = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    out = m.copy().astype(object)
    for c in m.columns:
        out[c] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(m[c], s[c])]
    return out.reset_index(), m.reset_index()


# ==========================================================================
# E1 benchmark
# ==========================================================================
def run_e1(datasets, seeds, out, data):
    rows, curves = [], {}
    for ds in datasets:
        X, y, _ = data[ds]
        splits = {"chrono": [chrono_split(len(y), 0.7)]}
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        splits["cv5"] = list(skf.split(X, y))
        for proto, folds in splits.items():
            for seed in seeds:
                for name, mk in model_zoo(seed).items():
                    if name in ("LR", "SVM") and seed != seeds[0]:
                        continue      # deterministic models: one run suffices
                    S, Y, M = [], [], []
                    for tr, te in folds:
                        m = mk().fit(X.iloc[tr], y[tr])
                        s = m.score(X.iloc[te])
                        M.append(metrics(y[te], s, m.thr)); S += list(s); Y += list(y[te])
                    r = pd.DataFrame(M).mean().to_dict()
                    rows.append({"dataset": ds, "protocol": proto, "model": name,
                                 "seed": seed, **r})
                    if proto == "chrono" and seed == seeds[0]:
                        curves[(ds, name)] = (np.array(Y), np.array(S))
                    print(f"[E1] {ds} {proto} seed={seed} {name}: "
                          f"AUC={r['ROC-AUC']:.3f} PR={r['PR-AUC']:.3f} "
                          f"G={r['G-mean']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/e1_raw.csv", index=False)
    tab, _ = mean_std(df.drop(columns="seed"), ["dataset", "protocol", "model"])
    tab.to_csv(f"{out}/table_e1_benchmark.csv", index=False)

    # Figure: ROC and PR curves (chronological protocol)
    fig, ax = plt.subplots(len(datasets), 2, figsize=(6.3, 2.6 * len(datasets)))
    ax = np.atleast_2d(ax)
    for i, ds in enumerate(datasets):
        for name in ["AQM", "XGB", "RF", "LR", "SVM", "PCA-SPC", "IForest"]:
            Y, S = curves[(ds, name)]
            f, t, _ = roc_curve(Y, S); p, r, _ = precision_recall_curve(Y, S)
            lw = 2 if name == "AQM" else 1
            ax[i, 0].plot(f, t, color=COL[name], lw=lw,
                          label=f"{name} ({roc_auc_score(Y, S):.2f})")
            ax[i, 1].plot(r, p, color=COL[name], lw=lw,
                          label=f"{name} ({average_precision_score(Y, S):.2f})")
        ax[i, 0].plot([0, 1], [0, 1], "k:", lw=0.7)
        ax[i, 0].set(xlabel="False positive rate", ylabel="True positive rate",
                     title=f"({'ac'[i]}) ROC – {DS_LABEL[ds]}")
        ax[i, 1].set(xlabel="Recall", ylabel="Precision",
                     title=f"({'bd'[i]}) Precision–recall – {DS_LABEL[ds]}")
        ax[i, 0].legend(fontsize=6, frameon=False); ax[i, 1].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig3_roc_pr.png"); plt.close(fig)
    return df


# ==========================================================================
# E2 ablation + E3 decision policies + E5 explainability (share AQM fits)
# ==========================================================================
ABLATIONS = {
    "AQM (full)": {},
    "w/o monitoring fusion": {"use_monitor_features": False},
    "w/o bagged ensemble": {"n_members": 1, "use_escalation": False},
    "w/o escalation (HITL)": {"use_escalation": False},
    "w/o cost calibration (tau=0.5)": {"fixed_tau": 0.5},
    "w/o anomaly trigger": {"use_anomaly_trigger": False},
}


def run_e2_e3_e5(datasets, seeds, out, data):
    abl_rows, pol_rows, sens_rows, imp, local_ex = [], [], [], {}, {}
    cost_curves = {}
    for ds in datasets:
        X, y, _ = data[ds]
        tr, te = chrono_split(len(y), 0.7)
        yte = y[te]
        for seed in seeds:
            full = None
            for name, kw in ABLATIONS.items():
                o = AQMOrchestrator(AQMConfig(seed=seed, **kw)).fit(X.iloc[tr], y[tr])
                res = o.process(X.iloc[te])
                ev = o.decision.evaluate(res["action"].values, yte)
                abl_rows.append({"dataset": ds, "variant": name, "seed": seed,
                                 "ROC-AUC": roc_auc_score(yte, res["risk"]),
                                 "PR-AUC": average_precision_score(yte, res["risk"]),
                                 "Cost/100 lots": ev["cost_per_100"],
                                 "Recall": ev["recall"],
                                 "Inspection rate": ev["inspect_rate"],
                                 "Escalation rate": ev["escalate_rate"]})
                print(f"[E2] {ds} seed={seed} {name}: AUC={abl_rows[-1]['ROC-AUC']:.3f}"
                      f" cost/100={ev['cost_per_100']:.1f}", flush=True)
                if name == "AQM (full)":
                    full, full_res = o, res
            o, res = full, full_res
            # ---- E3: decision policies on the same test stream -------------
            d = o.decision
            n = len(yte)
            p, s, al = res["risk"].values, res["uncertainty"].values, res["alarm"].values
            pol = {
                "Release all (no inspection)": np.full(n, "RELEASE", object),
                "Inspect all (100% inspection)": np.full(n, "INSPECT", object),
                "SPC alarm rule (T2/SPE/IF)": np.where(al == 1, "INSPECT", "RELEASE").astype(object),
                "Risk threshold 0.5": np.where(p >= 0.5, "INSPECT", "RELEASE").astype(object),
                "Cost-optimal threshold": np.where(p >= d.tau, "INSPECT", "RELEASE").astype(object),
                "AQM agentic policy": res["action"].values,
            }
            for pname, act in pol.items():
                pol_rows.append({"dataset": ds, "policy": pname, "seed": seed,
                                 **d.evaluate(act, yte)})
            # cost-vs-threshold curve (seed 0)
            if seed == seeds[0]:
                grid = np.linspace(0, 1, 101)
                cost_curves[ds] = (grid, [d.evaluate(np.where(p >= t, "INSPECT", "RELEASE")
                                                     .astype(object), yte)["cost_per_100"]
                                          for t in grid], d.tau)
            # sensitivity to the escape-cost ratio (re-calibrate decision agent only)
            for ce in [5, 10, 20, 50, 100]:
                cm = CostModel(c_inspect=1.0, c_escape=ce, c_escalate=2.0)
                da = DecisionAgent(cm).calibrate(o.oof["p"], o.oof["std"], o.oof["alarm"], o.oof["y"])
                a = da.decide(p, s, al)
                ev = da.evaluate(a, yte)
                base = min(da.evaluate(np.full(n, "RELEASE", object), yte)["cost"],
                           da.evaluate(np.full(n, "INSPECT", object), yte)["cost"])
                sens_rows.append({"dataset": ds, "seed": seed, "c_escape": ce,
                                  "AQM cost/100": ev["cost_per_100"],
                                  "Best trivial policy cost/100": 100 * base / n,
                                  "Saving %": 100 * (1 - ev["cost"] / base),
                                  "Recall": ev["recall"]})
            # ---- E5: explainability ---------------------------------------
            ex = o.explainer
            Z = o._last_Z
            sv = ex.shap_values(Z)
            gi = pd.Series(np.abs(sv).mean(0), index=o.feature_names)
            imp[(ds, seed)] = gi.sort_values(ascending=False)
            if seed == seeds[0]:
                spars = ex.mass_sparsity(sv, 0.8)
                cand = np.where((yte == 1) & (res["action"].values != "RELEASE"))[0]
                i = cand[np.argmax(p[cand])] if len(cand) else int(np.argmax(p))
                local = ex.explain_lot(Z[i], p[i], s[i], res["action"].values[i],
                                       lot_id=int(te[i]))
                local_ex[ds] = {"local": local,
                                "sparsity_mean": float(spars.mean()),
                                "sparsity_median": float(np.median(spars)),
                                "n_features": int(Z.shape[1]),
                                "tau": float(d.tau),
                                "anomaly_trigger": bool(d.anomaly_on),
                                "pcs": int(o.core[1].pca.n_components_),
                                "audit_records": len(o.bb.records)}
                o.bb.dump(f"{out}/audit_trail_{ds}.jsonl")
                res.to_csv(f"{out}/decisions_{ds}.csv")

    abl = pd.DataFrame(abl_rows); abl.to_csv(f"{out}/e2_raw.csv", index=False)
    t, _ = mean_std(abl.drop(columns="seed"), ["dataset", "variant"])
    t.to_csv(f"{out}/table_e2_ablation.csv", index=False)
    pol = pd.DataFrame(pol_rows); pol.to_csv(f"{out}/e3_raw.csv", index=False)
    t, _ = mean_std(pol.drop(columns="seed"), ["dataset", "policy"])
    t.to_csv(f"{out}/table_e3_policies.csv", index=False)
    sens = pd.DataFrame(sens_rows)
    t, _ = mean_std(sens.drop(columns="seed"), ["dataset", "c_escape"])
    t.to_csv(f"{out}/table_e3_sensitivity.csv", index=False)

    # Figure: cost vs threshold
    fig, ax = plt.subplots(1, len(datasets), figsize=(6.3, 2.3))
    for a, ds in zip(np.atleast_1d(ax), datasets):
        g, c, tau = cost_curves[ds]
        a.plot(g, c, color=COL["AQM"])
        a.axvline(tau, color="#c00000", ls="--", lw=1, label=f"agent τ = {tau:.2f}")
        a.axvline(0.5, color="grey", ls=":", lw=1, label="τ = 0.5")
        a.set(xlabel="Risk threshold τ", ylabel="Cost per 100 lots",
              title=DS_LABEL[ds]); a.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig4_cost_threshold.png"); plt.close(fig)

    # ---- E5 summary: stability + fidelity -------------------------------
    e5 = []
    for ds in datasets:
        tops = [set(imp[(ds, s)].index[:10]) for s in seeds]
        jac = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
        fid = fidelity_test(ds, data[ds], imp[(ds, seeds[0])])
        e5.append({"dataset": ds, "top10_jaccard_mean": float(np.mean(jac)) if jac else 1.0,
                   **fid, **{k: v for k, v in local_ex[ds].items() if k != "local"}})
    pd.DataFrame(e5).to_csv(f"{out}/table_e5_explainability.csv", index=False)
    with open(f"{out}/e5_local_explanations.json", "w") as f:
        json.dump(local_ex, f, indent=2, default=str)
    save_shap_outputs({ds: imp[(ds, seeds[0])] for ds in datasets}, out)
    return abl, pol, sens


def save_shap_outputs(imp_by_ds, out):
    """Top-15 SHAP feature table and Figure 6 (global importance)."""
    pd.concat({ds: pd.Series(list(v.index[:15])) for ds, v in imp_by_ds.items()},
              axis=1).to_csv(f"{out}/e5_top15_features.csv", index=False)
    fig, ax = plt.subplots(1, len(imp_by_ds), figsize=(6.3, 2.6))
    for a, (ds, v) in zip(np.atleast_1d(ax), imp_by_ds.items()):
        top = v.head(10)[::-1]
        cols = ["#c00000" if n.startswith("MON_") else COL["AQM"] for n in top.index]
        a.barh(top.index, top.values, color=cols)
        a.set(xlabel="mean |SHAP| (log-odds)", title=DS_LABEL[ds])
    fig.tight_layout(); fig.savefig(f"{out}/fig6_shap_global.png"); plt.close(fig)


def run_shap_only(datasets, out, data, seed=0):
    """Regenerate Figure 6 alone (same seed-0 AQM model as in E2/E5)."""
    imp = {}
    for ds in datasets:
        X, y, _ = data[ds]
        tr, te = chrono_split(len(y), 0.7)
        o = AQMOrchestrator(AQMConfig(seed=seed)).fit(X.iloc[tr], y[tr])
        o.process(X.iloc[te])
        sv = o.explainer.shap_values(o._last_Z)
        imp[ds] = pd.Series(np.abs(sv).mean(0), index=o.feature_names).sort_values(ascending=False)
    save_shap_outputs(imp, out)


def fidelity_test(ds, d, importance, reps=5):
    """Remove-and-retrain: CV ROC-AUC after deleting the top-k SHAP features
    versus deleting k random features (same k)."""
    X, y, _ = d
    k = 10 if ds == "secom" else 3
    feats = [f for f in importance.index if not f.startswith("MON_")]
    top = feats[:k]
    rng = np.random.default_rng(0)

    def cv_auc(Xd):
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xd, y):
            pp = Preprocessor().fit(Xd.iloc[tr])
            m = DiagnosticAgent(1).fit(pp.transform(Xd.iloc[tr]), y[tr])
            s[te] = m.predict(pp.transform(Xd.iloc[te]))[0]
        return roc_auc_score(y, s)

    base = cv_auc(X)
    drop_top = cv_auc(X.drop(columns=top))
    pool = [c for c in feats if c not in top]
    rand = [cv_auc(X.drop(columns=list(rng.choice(pool, k, replace=False))))
            for _ in range(reps)]
    return {"fid_k": k, "fid_auc_all": base, "fid_auc_drop_topk": drop_top,
            "fid_auc_drop_randk": float(np.mean(rand)),
            "fid_auc_drop_randk_std": float(np.std(rand))}


# ==========================================================================
# E4 streaming: autonomous monitoring + adaptation
# ==========================================================================
def inject_sensor_drift(X, start, ramp=1000, torque_shift=1.5, temp_bias=-1.0):
    """Semi-synthetic sensor degradation: a gradual Torque-sensor offset
    (in std units) plus a Process-temperature calibration bias after `start`.
    Labels are unchanged: they depend on the true (un-drifted) physics."""
    X = X.copy()
    n = len(X)
    w = np.clip((np.arange(n) - start) / ramp, 0, 1)
    X["Torque"] = X["Torque"] + w * torque_shift * X["Torque"].std()
    X["ProcTemp"] = X["ProcTemp"] + (np.arange(n) >= start) * temp_bias
    X["Power"] = X["Torque"] * X["RotSpeed"] * 2 * np.pi / 60.0
    X["TempGap"] = X["ProcTemp"] - X["AirTemp"]
    return X


def run_stream(X, y, init_frac, batch, strategy, seed=0, period=1):
    n = len(y)
    start = int(init_frac * n)
    W = start                                   # sliding training window
    cfg = AQMConfig(seed=seed, n_members=3, n_oof_folds=3)
    o = AQMOrchestrator(cfg).fit(X.iloc[:start], y[:start])
    P, A, ACT, retrains, drifts, logt2 = [], [], [], [], [], []
    b_id = 0
    for b in range(start, n, batch):
        idx = np.arange(b, min(n, b + batch))
        res = o.process(X.iloc[idx])
        P += list(res["risk"]); ACT += list(res["action"]); logt2 += list(np.log(res["t2_ratio"]))
        # labels of this batch become available after the batch is shipped
        yb = y[idx]
        eps = 1e-6
        loss = -(yb * np.log(res["risk"] + eps) + (1 - yb) * np.log(1 - res["risk"] + eps))
        fired = o.adaptation.observe(np.log(res["t2_ratio"].values), loss.values)
        b_id += 1
        do = (strategy == "periodic" and b_id % period == 0) or \
             (strategy == "agentic" and len(fired) > 0)
        if fired:
            drifts.append((int(idx[-1]), "+".join(fired)))
        if do and idx[-1] + 1 < n:
            lo = max(0, idx[-1] + 1 - W)
            o = AQMOrchestrator(replace(cfg, seed=seed + b_id)).fit(
                X.iloc[lo:idx[-1] + 1], y[lo:idx[-1] + 1])
            retrains.append(int(idx[-1]))
    ys = y[start:]
    d = DecisionAgent(CostModel())
    ev = d.evaluate(np.array(ACT, object), ys)
    ycost = np.where(np.array(ACT) == "RELEASE", 20.0 * ys,
                     np.where(np.array(ACT) == "ESCALATE", 2.0, 1.0))
    return {"ROC-AUC": roc_auc_score(ys, P), "PR-AUC": average_precision_score(ys, P),
            "Cost/100 lots": ev["cost_per_100"], "Recall": ev["recall"],
            "Retrains": len(retrains), "Drift signals": len(drifts)}, \
        np.cumsum(ycost), retrains, drifts, np.array(logt2), start


def run_e4(out, data, seeds):
    rows, plots = [], {}
    streams = {}
    if "secom" in data:
        X, y, _ = data["secom"]
        streams["SECOM (natural drift)"] = (X, y, 0.4, 100, 4)
    if "ai4i" in data:
        X, y, _ = data["ai4i"]
        Xd = inject_sensor_drift(X, start=int(0.6 * len(y)))
        streams["AI4I (injected sensor drift)"] = (Xd, y, 0.4, 500, 2)
        streams["AI4I (no drift)"] = (X, y, 0.4, 500, 2)
    for sname, (X, y, f, b, per) in streams.items():
        for seed in seeds:
            for strat in ["static", "periodic", "agentic"]:
                r, cum, rt, dr, lt2, start = run_stream(X, y, f, b, strat, seed, per)
                rows.append({"stream": sname, "strategy": strat, "seed": seed, **r})
                print(f"[E4] {sname} seed={seed} {strat}: {r}", flush=True)
                if seed == seeds[0]:
                    plots[(sname, strat)] = (cum, rt, dr, lt2, start)
    df = pd.DataFrame(rows); df.to_csv(f"{out}/e4_raw.csv", index=False)
    t, _ = mean_std(df.drop(columns="seed"), ["stream", "strategy"])
    t.to_csv(f"{out}/table_e4_stream.csv", index=False)

    names = [s for s in streams if "no drift" not in s]
    fig, ax = plt.subplots(2, len(names), figsize=(6.3, 4.4), squeeze=False)
    for j, sname in enumerate(names):
        cum_s, _, _, lt2, start = plots[(sname, "static")]
        x = np.arange(start, start + len(cum_s))
        a = ax[0, j]
        a.plot(x, lt2, ".", ms=1.5, color="#808080")
        a.axhline(0, color="#c00000", lw=0.8, ls="--", label="99% control limit")
        sm = pd.Series(lt2).ewm(alpha=0.05).mean()
        a.plot(x, sm, color=COL["AQM"], lw=1.2, label="EWMA")
        for d, _ in plots[(sname, "agentic")][2]:
            a.axvline(d, color="#c55a11", lw=0.6, alpha=0.7)
        a.set(title=sname, ylabel="log(T² / limit)", xlabel="Lot index")
        a.legend(fontsize=6, frameon=False)
        a = ax[1, j]
        for strat, c in [("static", "#808080"), ("periodic", COL["RF"]), ("agentic", COL["AQM"])]:
            cum = plots[(sname, strat)][0]
            a.plot(x, cum, color=c, label=strat)
        for r in plots[(sname, "agentic")][1]:
            a.axvline(r, color=COL["AQM"], lw=0.5, ls=":")
        a.set(xlabel="Lot index", ylabel="Cumulative quality cost")
        a.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig5_stream_adaptation.png"); plt.close(fig)
    return df


# ==========================================================================
# Control chart figure (autonomous monitoring view of SECOM)
# ==========================================================================
def fig_control_chart(out, data):
    if "secom" not in data:
        return
    X, y, ts = data["secom"]
    tr, te = chrono_split(len(y), 0.7)
    pp = Preprocessor().fit(X.iloc[tr])
    mon = MonitoringAgent().fit(pp.transform(X.iloc[tr]), y[tr])
    a = mon.assess(pp.transform(X))
    fig, ax = plt.subplots(2, 1, figsize=(6.3, 3.4), sharex=True)
    for k, (col, lab) in enumerate([("t2_ratio", "Hotelling T² / limit"),
                                    ("spe_ratio", "SPE (Q) / limit")]):
        v = np.log10(a[col].values)
        ax[k].plot(ts, v, ".", ms=1.6, color="#808080", label="good lot")
        ax[k].plot(ts[y == 1], v[y == 1], "x", ms=3, color="#c00000", label="failed lot")
        ax[k].axhline(0, color="#c00000", ls="--", lw=0.8)
        ax[k].axvline(ts.iloc[te[0]], color="k", lw=0.8)
        ax[k].set_ylabel("log10 " + lab, fontsize=7)
    ax[0].legend(fontsize=6, frameon=False, loc="upper left")
    ax[0].text(ts.iloc[te[0]], ax[0].get_ylim()[1], "  test period →", va="top", fontsize=7)
    ax[1].set_xlabel("Production time (2008)")
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(f"{out}/fig2_control_chart.png"); plt.close(fig)
    with open(f"{out}/monitoring_alarm_rates.json", "w") as f:
        json.dump({"train_alarm_rate_good": float(a["alarm"].values[tr][y[tr] == 0].mean()),
                   "test_alarm_rate_good": float(a["alarm"].values[te][y[te] == 0].mean()),
                   "test_alarm_rate_fail": float(a["alarm"].values[te][y[te] == 1].mean()),
                   "pcs": int(mon.pca.n_components_),
                   "n_sensors_used": len(pp.cols)}, f, indent=2)


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", default="secom,ai4i")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", default="e1,e2,e4,chart",
                    help="subset of: e1,e2 (=E2+E3+E5),e4,chart,shap")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    datasets = a.datasets.split(",")
    seeds = list(range(a.seeds))
    data = {ds: load_dataset(ds, a.data_dir) for ds in datasets}
    summary = {ds: {"n": int(len(d[1])), "features": int(d[0].shape[1]),
                    "failures": int(d[1].sum()),
                    "failure_rate": float(d[1].mean())} for ds, d in data.items()}
    with open(f"{a.out}/dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)
    t0 = time.time()
    todo = a.only.split(",")
    if "chart" in todo: fig_control_chart(a.out, data)
    if "e1" in todo: run_e1(datasets, seeds, a.out, data)
    if "e2" in todo: run_e2_e3_e5(datasets, seeds, a.out, data)
    if "shap" in todo: run_shap_only(datasets, a.out, data)
    if "e4" in todo: run_e4(a.out, data, seeds)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}/")


if __name__ == "__main__":
    main()
