"""Agentic Quality Management (AQM) framework.

Five cooperating agents share a blackboard (audit log) and are coordinated by
an orchestrator:

    MonitoringAgent      - autonomous multivariate process monitoring
                           (PCA Hotelling T^2, SPE/Q statistic, Isolation Forest)
    DiagnosticAgent      - defect-risk prediction with a bagged gradient-boosting
                           ensemble that also returns epistemic uncertainty
    ExplainabilityAgent  - SHAP attributions + natural-language rationales
    DecisionAgent        - cost-aware, uncertainty-aware action selection
                           (RELEASE / INSPECT / HOLD / ESCALATE-to-human)
    AdaptationAgent      - Page-Hinkley drift detection and self-retraining
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ACTIONS = ("RELEASE", "INSPECT", "HOLD", "ESCALATE")


# --------------------------------------------------------------------------
# Shared blackboard / audit trail
# --------------------------------------------------------------------------
class Blackboard:
    """Append-only shared memory used by all agents (also the audit trail)."""

    def __init__(self):
        self.records: list[dict] = []

    def post(self, agent: str, event: str, **payload):
        self.records.append({"t": time.time(), "agent": agent,
                             "event": event, **payload})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def dump(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, default=str) + "\n")


# --------------------------------------------------------------------------
# Pre-processing (sensing layer of the monitoring agent)
# --------------------------------------------------------------------------
class Preprocessor:
    """Drop sparse/constant sensors, median-impute, standardise, clip."""

    def __init__(self, max_missing=0.5, clip=8.0):
        self.max_missing, self.clip = max_missing, clip

    def fit(self, X: pd.DataFrame):
        miss = X.isna().mean()
        keep = miss[miss <= self.max_missing].index
        med = X[keep].median()
        Xi = X[keep].fillna(med)
        sd = Xi.std(ddof=0)
        keep = sd[sd > 1e-8].index
        self.cols, self.med = list(keep), med[keep]
        self.mu, self.sd = Xi[keep].mean(), sd[keep]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xi = X[self.cols].fillna(self.med)
        Z = ((Xi - self.mu) / self.sd).values
        return np.clip(Z, -self.clip, self.clip)


# --------------------------------------------------------------------------
# Agent 1: autonomous monitoring
# --------------------------------------------------------------------------
class MonitoringAgent:
    name = "monitoring"

    def __init__(self, var_explained=0.90, alpha=0.99, seed=0):
        self.var_explained, self.alpha, self.seed = var_explained, alpha, seed

    def fit(self, X: np.ndarray, y=None):
        Xn = X if y is None else X[np.asarray(y) == 0]   # in-control reference
        self.pca = PCA(n_components=self.var_explained, svd_solver="full",
                       random_state=self.seed).fit(Xn)
        self.lam = self.pca.explained_variance_
        self.iso = IsolationForest(n_estimators=200, random_state=self.seed,
                                   n_jobs=-1).fit(Xn)
        ref = self._raw(Xn)
        self.limits = {k: np.quantile(v, self.alpha) for k, v in ref.items()}
        self.ref_sorted = {k: np.sort(v) for k, v in ref.items()}
        return self

    def _raw(self, X):
        S = self.pca.transform(X)
        t2 = np.sum(S ** 2 / self.lam, axis=1)
        resid = X - self.pca.inverse_transform(S)
        spe = np.sum(resid ** 2, axis=1)
        iso = -self.iso.score_samples(X)
        return {"t2": t2, "spe": spe, "iso": iso}

    def assess(self, X: np.ndarray) -> pd.DataFrame:
        raw = self._raw(X)
        out = {}
        for k, v in raw.items():
            out[k] = v
            out[k + "_ratio"] = v / self.limits[k]
            out[k + "_ecdf"] = (np.searchsorted(self.ref_sorted[k], v, "right")
                                / len(self.ref_sorted[k]))
        df = pd.DataFrame(out)
        df["anomaly_score"] = df[["t2_ecdf", "spe_ecdf", "iso_ecdf"]].max(1)
        df["alarm"] = ((df["t2_ratio"] > 1) | (df["spe_ratio"] > 1)
                       | (df["iso_ratio"] > 1)).astype(int)
        return df

    def monitor_features(self, X: np.ndarray) -> np.ndarray:
        a = self.assess(X)
        return np.column_stack([np.log1p(a["t2_ratio"]),
                                np.log1p(a["spe_ratio"]),
                                a["iso_ratio"]])

    def spe_contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-variable contribution to the SPE statistic (root-cause hint)."""
        x = x.reshape(1, -1)
        r = x - self.pca.inverse_transform(self.pca.transform(x))
        return (r ** 2).ravel()


MONITOR_FEATURES = ["MON_T2", "MON_SPE", "MON_ISO"]


# --------------------------------------------------------------------------
# Agent 2: diagnostic / defect-risk prediction with uncertainty
# --------------------------------------------------------------------------
class DiagnosticAgent:
    name = "diagnostic"

    def __init__(self, n_members=5, seed=0, **xgb_kw):
        self.n_members, self.seed = n_members, seed
        self.xgb_kw = dict(n_estimators=300, max_depth=3, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.3,
                           min_child_weight=1.0, reg_lambda=1.0,
                           tree_method="hist", eval_metric="logloss",
                           n_jobs=-1, verbosity=0)
        self.xgb_kw.update(xgb_kw)

    def fit(self, Z: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        self.members = []
        for m in range(self.n_members):
            if self.n_members > 1:   # stratified bootstrap -> epistemic spread
                idx = np.concatenate([rng.choice(pos, len(pos), True),
                                      rng.choice(neg, len(neg), True)])
            else:
                idx = np.arange(len(y))
            spw = (y[idx] == 0).sum() / max(1, (y[idx] == 1).sum())
            clf = XGBClassifier(scale_pos_weight=spw, random_state=self.seed + m,
                                **self.xgb_kw)
            clf.fit(Z[idx], y[idx])
            self.members.append(clf)
        return self

    def predict(self, Z: np.ndarray):
        P = np.column_stack([c.predict_proba(Z)[:, 1] for c in self.members])
        return P.mean(1), P.std(1)


# --------------------------------------------------------------------------
# Agent 3: explainability
# --------------------------------------------------------------------------
class ExplainabilityAgent:
    name = "explainability"

    def __init__(self, diagnostic: DiagnosticAgent, feature_names):
        import shap  # imported lazily (optional dependency for other agents)
        self.names = list(feature_names)
        self.explainers = [shap.TreeExplainer(m) for m in diagnostic.members]

    def shap_values(self, Z: np.ndarray) -> np.ndarray:
        vals = [np.asarray(e.shap_values(Z)) for e in self.explainers]
        return np.mean(vals, axis=0)          # log-odds contributions

    def global_importance(self, Z: np.ndarray) -> pd.Series:
        sv = self.shap_values(Z)
        return pd.Series(np.abs(sv).mean(0), index=self.names).sort_values(
            ascending=False)

    def explain_lot(self, z, p, std, action, lot_id=None, top_k=5,
                    raw_values=None):
        sv = self.shap_values(z.reshape(1, -1)).ravel()
        order = np.argsort(-np.abs(sv))[:top_k]
        drivers = []
        for j in order:
            direction = "raises" if sv[j] > 0 else "lowers"
            level = "high" if z[j] > 0 else "low"
            drivers.append({"feature": self.names[j], "shap": float(sv[j]),
                            "z": float(z[j]), "effect": direction,
                            "level": level})
        txt = (f"Lot {lot_id}: action {action}. Estimated defect risk "
               f"{p:.2f} (+/- {std:.2f}). Main drivers: " +
               "; ".join(f"{d['feature']} is {d['level']} (z={d['z']:+.1f}) "
                         f"and {d['effect']} risk ({d['shap']:+.2f} log-odds)"
                         for d in drivers) + ".")
        return {"lot": lot_id, "action": action, "risk": float(p),
                "uncertainty": float(std), "drivers": drivers, "text": txt}

    @staticmethod
    def mass_sparsity(sv: np.ndarray, mass=0.8) -> np.ndarray:
        """#features needed to cover `mass` of each lot's total |SHAP|."""
        a = np.sort(np.abs(sv), axis=1)[:, ::-1]
        c = np.cumsum(a, 1) / np.maximum(a.sum(1, keepdims=True), 1e-12)
        return (c < mass).sum(1) + 1


# --------------------------------------------------------------------------
# Agent 4: cost- and uncertainty-aware decisions
# --------------------------------------------------------------------------
@dataclass
class CostModel:
    c_inspect: float = 1.0     # inspecting / quarantining one lot
    c_escape: float = 20.0     # a defective lot released to the customer
    c_escalate: float = 2.0    # expert (human-in-the-loop) review


class DecisionAgent:
    name = "decision"

    def __init__(self, cost: CostModel = None, k_unc=1.0, use_escalation=True,
                 use_anomaly_trigger="auto", fixed_tau=None):
        self.cost = cost or CostModel()
        self.k_unc, self.use_escalation = k_unc, use_escalation
        self.use_anomaly_trigger = use_anomaly_trigger
        self.fixed_tau = fixed_tau
        self.tau = 0.5 if fixed_tau is None else fixed_tau

    def decide(self, p, std, alarm, tau=None, anomaly=None):
        tau = self.tau if tau is None else tau
        anomaly = self.anomaly_on if anomaly is None else anomaly
        p, std, alarm = map(np.asarray, (p, std, alarm))
        act = np.full(len(p), "RELEASE", dtype=object)
        flag = p >= tau
        act[flag] = "INSPECT"
        act[flag & (alarm == 1)] = "HOLD"          # risky AND out of control
        if anomaly:
            act[(~flag) & (alarm == 1)] = "INSPECT"
        if self.use_escalation:
            unsure = (p - self.k_unc * std < tau) & (p + self.k_unc * std >= tau)
            act[unsure & (act == "RELEASE")] = "ESCALATE"
        return act

    def evaluate(self, act, y):
        y = np.asarray(y)
        released = act == "RELEASE"
        n_inspect = np.isin(act, ["INSPECT", "HOLD"]).sum()
        n_escal = (act == "ESCALATE").sum()
        escaped = int((released & (y == 1)).sum())
        total = (self.cost.c_inspect * n_inspect + self.cost.c_escalate * n_escal
                 + self.cost.c_escape * escaped)
        caught = int(((~released) & (y == 1)).sum())
        return {"cost": float(total), "cost_per_100": 100 * total / len(y),
                "escaped": escaped, "caught": caught,
                "recall": caught / max(1, (y == 1).sum()),
                "inspect_rate": n_inspect / len(y),
                "escalate_rate": n_escal / len(y)}

    def calibrate(self, p, std, alarm, y):
        """Choose tau (and whether to use the anomaly trigger) by minimising
        expected cost on out-of-fold predictions."""
        if self.fixed_tau is not None:
            self.anomaly_on = bool(self.use_anomaly_trigger is True)
            return self
        grid = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 201)))
        options = ([False, True] if self.use_anomaly_trigger == "auto"
                   else [bool(self.use_anomaly_trigger)])
        best = (np.inf, 0.5, False)
        for an in options:
            for t in grid:
                c = self.evaluate(self.decide(p, std, alarm, t, an), y)["cost"]
                if c < best[0]:
                    best = (c, t, an)
        _, self.tau, self.anomaly_on = best
        return self


# --------------------------------------------------------------------------
# Agent 5: adaptation (drift detection + self-retraining)
# --------------------------------------------------------------------------
class PageHinkley:
    """Page-Hinkley test for an upward shift of a standardised stream."""

    def __init__(self, delta=0.25, lam=30.0):
        self.delta, self.lam = delta, lam
        self.reset()

    def reset(self):
        self.cum, self.min_cum, self.n = 0.0, 0.0, 0

    def update(self, x: float) -> bool:
        self.n += 1
        self.cum += x - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        return (self.cum - self.min_cum) > self.lam


class AdaptationAgent:
    name = "adaptation"

    def __init__(self, delta=0.5, lam=100.0, sup_delta=0.5, sup_lam=100.0):
        self.ph_unsup = PageHinkley(delta, lam)     # label-free: T2 level
        self.ph_sup = PageHinkley(sup_delta, sup_lam)  # delayed labels: loss
        self.ref = None

    def set_reference(self, log_t2_ref, loss_ref):
        self.ref = (np.mean(log_t2_ref), np.std(log_t2_ref) + 1e-9,
                    np.mean(loss_ref), np.std(loss_ref) + 1e-9)
        self.ph_unsup.reset(); self.ph_sup.reset()

    def observe(self, log_t2=(), loss=()):
        m1, s1, m2, s2 = self.ref
        fired = []
        for v in log_t2:
            if self.ph_unsup.update((v - m1) / s1):
                fired.append("process-drift"); self.ph_unsup.reset(); break
        for v in loss:
            if self.ph_sup.update((v - m2) / s2):
                fired.append("concept-drift"); self.ph_sup.reset(); break
        return fired


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
@dataclass
class AQMConfig:
    n_members: int = 5
    use_monitor_features: bool = True
    use_escalation: bool = True
    use_anomaly_trigger: object = "auto"
    fixed_tau: float | None = None
    cost: CostModel = field(default_factory=CostModel)
    n_oof_folds: int = 5
    seed: int = 0


class AQMOrchestrator:
    """Coordinates the five agents (perceive -> reason -> explain -> act ->
    learn) and records every step on the blackboard."""

    def __init__(self, cfg: AQMConfig = None):
        self.cfg = cfg or AQMConfig()
        self.bb = Blackboard()

    # ---- core model building (used for final fit and for OOF folds) ----
    def _fit_core(self, X: pd.DataFrame, y: np.ndarray, seed: int):
        prep = Preprocessor().fit(X)
        Xs = prep.transform(X)
        mon = MonitoringAgent(seed=seed).fit(Xs, y)
        Z = self._augment(Xs, mon)
        diag = DiagnosticAgent(self.cfg.n_members, seed=seed).fit(Z, y)
        return prep, mon, diag

    def _augment(self, Xs, mon):
        if not self.cfg.use_monitor_features:
            return Xs
        return np.column_stack([Xs, mon.monitor_features(Xs)])

    def _score_core(self, core, X: pd.DataFrame):
        prep, mon, diag = core
        Xs = prep.transform(X)
        a = mon.assess(Xs)
        Z = self._augment(Xs, mon)
        p, s = diag.predict(Z)
        return p, s, a, Z

    # ---- public API ----
    def fit(self, X: pd.DataFrame, y: np.ndarray):
        y = np.asarray(y)
        c = self.cfg
        # 1) out-of-fold risk estimates for decision calibration
        oof_p, oof_s = np.zeros(len(y)), np.zeros(len(y))
        oof_alarm, oof_logt2 = np.zeros(len(y), int), np.zeros(len(y))
        skf = StratifiedKFold(c.n_oof_folds, shuffle=True, random_state=c.seed)
        for k, (tr, va) in enumerate(skf.split(X, y)):
            core = self._fit_core(X.iloc[tr], y[tr], c.seed + 100 * k)
            p, s, a, _ = self._score_core(core, X.iloc[va])
            oof_p[va], oof_s[va] = p, s
            oof_alarm[va], oof_logt2[va] = a["alarm"].values, np.log(a["t2_ratio"].values)
        self.oof = dict(p=oof_p, std=oof_s, alarm=oof_alarm, y=y)
        # 2) final agents
        self.core = self._fit_core(X, y, c.seed)
        prep, mon, diag = self.core
        self.feature_names = list(prep.cols) + (
            MONITOR_FEATURES if c.use_monitor_features else [])
        self.decision = DecisionAgent(c.cost, use_escalation=c.use_escalation,
                                      use_anomaly_trigger=c.use_anomaly_trigger,
                                      fixed_tau=c.fixed_tau)
        self.decision.calibrate(oof_p, oof_s, oof_alarm, y)
        eps = 1e-6
        loss = -(y * np.log(oof_p + eps) + (1 - y) * np.log(1 - oof_p + eps))
        self.adaptation = AdaptationAgent()
        self.adaptation.set_reference(oof_logt2, loss)
        self._explainer = None
        self.bb.post("orchestrator", "fit", n=len(y), positives=int(y.sum()),
                     tau=float(self.decision.tau),
                     anomaly_trigger=bool(self.decision.anomaly_on),
                     pcs=int(mon.pca.n_components_))
        return self

    @property
    def explainer(self) -> ExplainabilityAgent:
        if self._explainer is None:
            self._explainer = ExplainabilityAgent(self.core[2], self.feature_names)
        return self._explainer

    def process(self, X: pd.DataFrame, lot_ids=None) -> pd.DataFrame:
        p, s, a, Z = self._score_core(self.core, X)
        act = self.decision.decide(p, s, a["alarm"].values)
        out = a.copy()
        out["risk"], out["uncertainty"], out["action"] = p, s, act
        out.index = lot_ids if lot_ids is not None else X.index
        self._last_Z = Z
        for lid, row in out.iterrows():
            if row["action"] != "RELEASE":
                self.bb.post("decision", row["action"], lot=lid,
                             risk=round(row["risk"], 4),
                             unc=round(row["uncertainty"], 4),
                             alarm=int(row["alarm"]))
        return out
