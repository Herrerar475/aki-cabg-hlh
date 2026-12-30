"""Métricas de discriminación, calibración, utilidad e inferencia (SAP §10-§14).

Nombres:
- auc: área bajo la curva ROC. auprc: área bajo la curva precisión-recall
  (precisión promedio).
- brier: error cuadrático medio de la probabilidad; brier_esc: Brier escalado
  (1 − Brier/Brier del modelo nulo con la prevalencia observada).
- citl: calibración en el total (intercepto con offset logit(p)).
- pendiente: pendiente de calibración (regresión logística de y sobre logit(p)).
- ici: Integrated Calibration Index (Austin & Steyerberg, 2019), con suavizado lowess.
- delong: comparación pareada de AUC (DeLong et al., 1988; algoritmo rápido
  de Sun & Xu, 2014).
- beneficio_neto: análisis de curva de decisión (Vickers & Elkin, 2006).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibracion(y, p):
    """Devuelve (citl, pendiente, ici)."""
    y, lp = np.asarray(y, float), _logit(p)
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    pend = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    suav = lowess(y, np.asarray(p, float), frac=2 / 3, it=0, return_sorted=False)
    ici = float(np.mean(np.abs(np.asarray(p, float) - suav)))
    return float(citl), float(pend), ici


def en_umbral(y, p, umbral):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= umbral).astype(int)
    vp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    vn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = vp / (vp + fn) if vp + fn else np.nan
    esp = vn / (vn + fp) if vn + fp else np.nan
    vpp = vp / (vp + fp) if vp + fp else np.nan
    vpn = vn / (vn + fn) if vn + fn else np.nan
    f1 = 2 * vpp * sens / (vpp + sens) if (vpp + sens) else np.nan
    return {"VP": vp, "FP": fp, "VN": vn, "FN": fn, "sensibilidad": sens,
            "especificidad": esp, "VPP": vpp, "VPN": vpn, "F1": f1,
            "exactitud": (vp + vn) / len(y)}


def resumen(y, p, umbral=None) -> dict:
    """Todas las métricas para un vector de probabilidades."""
    y = np.asarray(y).astype(int)
    prev = y.mean()
    brier = brier_score_loss(y, p)
    citl, pend, ici = calibracion(y, p)
    out = {"n": len(y), "eventos": int(y.sum()), "AUC": roc_auc_score(y, p),
           "AUPRC": average_precision_score(y, p), "Brier": brier,
           "Brier_esc": 1 - brier / (prev * (1 - prev)),
           "CITL": citl, "pendiente": pend, "ICI": ici, "p_media": float(np.mean(p))}
    if umbral is not None:
        out["umbral"] = umbral
        out.update(en_umbral(y, p, umbral))
    return out


# --------------------------------------------------------------- DeLong rápido
def _rangos_medios(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def _delong_cov(preds_ordenadas, m):
    n = preds_ordenadas.shape[1] - m
    pos, neg = preds_ordenadas[:, :m], preds_ordenadas[:, m:]
    k = preds_ordenadas.shape[0]
    tx = np.array([_rangos_medios(pos[r]) for r in range(k)])
    ty = np.array([_rangos_medios(neg[r]) for r in range(k)])
    tz = np.array([_rangos_medios(preds_ordenadas[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong(y, p_a, p_b):
    """Prueba de DeLong pareada. Devuelve AUC_a, AUC_b, Δ (a − b), EE y z."""
    y = np.asarray(y).astype(int)
    orden = np.argsort(-y, kind="mergesort")
    m = int(y.sum())
    preds = np.vstack([np.asarray(p_a)[orden], np.asarray(p_b)[orden]])
    aucs, cov = _delong_cov(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    ee = float(np.sqrt(var))
    z = (aucs[0] - aucs[1]) / ee
    return {"AUC_a": aucs[0], "AUC_b": aucs[1], "delta": aucs[0] - aucs[1], "EE": ee, "z": z,
            "p_unilateral": float(1 - norm.cdf(z)), "p_bilateral": float(2 * (1 - norm.cdf(abs(z))))}


def holm(pvalores: dict) -> dict:
    """Ajuste de Holm-Bonferroni; devuelve p ajustados."""
    items = sorted(pvalores.items(), key=lambda kv: kv[1])
    m, ajust, previo = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        previo = max(previo, min(1.0, (m - i) * p))
        ajust[k] = previo
    return ajust


# ------------------------------------------------------------------ bootstrap
def bootstrap(y, probs: dict, n=2000, semilla=2026, umbrales: dict | None = None):
    """Bootstrap estratificado pareado. Devuelve réplicas de métricas por modelo."""
    rng = np.random.default_rng(semilla)
    y = np.asarray(y).astype(int)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    filas = []
    for b in range(n):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        for nombre, p in probs.items():
            p = np.asarray(p)
            yb, pb = y[idx], p[idx]
            brier = brier_score_loss(yb, pb)
            fila = {"rep": b, "modelo": nombre, "AUC": roc_auc_score(yb, pb),
                    "AUPRC": average_precision_score(yb, pb), "Brier": brier,
                    "Brier_esc": 1 - brier / (yb.mean() * (1 - yb.mean()))}
            if umbrales and nombre in umbrales:
                u = en_umbral(yb, pb, umbrales[nombre])
                fila.update({k: u[k] for k in ("sensibilidad", "especificidad", "VPP", "VPN", "F1")})
            filas.append(fila)
    return pd.DataFrame(filas)


def ic(replicas: pd.Series, alfa=0.05):
    return float(replicas.quantile(alfa / 2)), float(replicas.quantile(1 - alfa / 2))


# -------------------------------------------------------- curva de decisión
def beneficio_neto(y, p, umbrales):
    y = np.asarray(y).astype(int)
    p = np.asarray(p)
    n = len(y)
    filas = []
    prev = y.mean()
    for t in umbrales:
        pred = p >= t
        vp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        filas.append({"umbral": t, "bn_modelo": vp / n - fp / n * t / (1 - t),
                      "bn_todos": prev - (1 - prev) * t / (1 - t), "bn_ninguno": 0.0})
    return pd.DataFrame(filas)
