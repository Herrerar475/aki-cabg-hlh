"""Agregación de predicciones fuera de pliegue y tablas de resultados (SAP §11-§16).

Nombres:
- OOF: predicciones fuera de pliegue (out-of-fold).
- p: probabilidad sin calibrar; p_platt: probabilidad recalibrada con Platt.
- promedio_por_paciente: media de las probabilidades OOF de cada paciente a
  través de las repeticiones (estimación principal, SAP §11).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALFA, DIR_OOF, INTERCEPTO_MAX_ABS, N_BOOTSTRAP, PENDIENTE_ACEPTABLE, SEMILLA
from .metricas import beneficio_neto, bootstrap, delong, en_umbral, holm, ic, resumen

MODELOS = ["RL", "RF", "XGB"]


def cargar_oof(analisis: str, modelo: str) -> pd.DataFrame:
    return pd.read_csv(DIR_OOF / f"{analisis}_{modelo}.csv.gz")


def cargar_meta(analisis: str, modelo: str) -> pd.DataFrame:
    return pd.read_csv(DIR_OOF / f"{analisis}_{modelo}_meta.csv")


def promedio_por_paciente(oof: pd.DataFrame) -> pd.DataFrame:
    g = oof.groupby("indice_cohorte")
    return pd.DataFrame({"y": g["y"].first(), "p": g["p"].mean(), "p_platt": g["p_platt"].mean(),
                         "umbral": g["umbral"].median(), "umbral_platt": g["umbral_platt"].median()})


def por_repeticion(oof: pd.DataFrame, col="p") -> pd.DataFrame:
    filas = []
    ucol = "umbral" if col == "p" else "umbral_platt"
    for rep, d in oof.groupby("rep"):
        r = resumen(d["y"], d[col])
        r.update({k: v for k, v in en_umbral(d["y"], d[col], d[ucol].to_numpy()).items()})
        r["rep"] = rep
        filas.append(r)
    return pd.DataFrame(filas)


def decision_calibracion(y, p) -> dict:
    r = resumen(y, p)
    relevante = not (PENDIENTE_ACEPTABLE[0] <= r["pendiente"] <= PENDIENTE_ACEPTABLE[1]) or \
        abs(r["CITL"]) > INTERCEPTO_MAX_ABS
    return {"CITL": r["CITL"], "pendiente": r["pendiente"], "ICI": r["ICI"],
            "descalibracion_relevante": relevante}


def evaluar(analisis: str, modelos=MODELOS, n_boot=N_BOOTSTRAP):
    """Devuelve un diccionario con todas las tablas del análisis."""
    oof = {m: cargar_oof(analisis, m) for m in modelos}
    prom = {m: promedio_por_paciente(oof[m]) for m in modelos}
    base = prom[modelos[0]]
    for m in modelos[1:]:
        assert (prom[m].index == base.index).all()
    y = base["y"].to_numpy()

    # calibración y elección de la probabilidad principal (SAP §13)
    cal = {m: decision_calibracion(y, prom[m]["p"]) for m in modelos}
    col_ppal = {m: ("p_platt" if cal[m]["descalibracion_relevante"] else "p") for m in modelos}

    # métricas puntuales con la probabilidad principal + IC bootstrap
    probs = {m: prom[m][col_ppal[m]].to_numpy() for m in modelos}
    umbr = {m: float(prom[m]["umbral" if col_ppal[m] == "p" else "umbral_platt"].median())
            for m in modelos}
    puntual = pd.DataFrame({m: resumen(y, probs[m], umbr[m]) for m in modelos}).T
    reps = bootstrap(y, probs, n=n_boot, semilla=SEMILLA, umbrales=umbr)
    ics = {}
    for m in modelos:
        rm = reps[reps["modelo"] == m]
        ics[m] = {f"{k}_IC": ic(rm[k], ALFA) for k in
                  ["AUC", "AUPRC", "Brier", "Brier_esc", "sensibilidad", "especificidad", "VPP", "VPN", "F1"]}
    # estabilidad entre repeticiones (sin calibrar, umbral por pliegue)
    estab = {m: por_repeticion(oof[m], col_ppal[m]) for m in modelos}
    estab_tab = pd.DataFrame({m: estab[m][["AUC", "AUPRC", "Brier", "pendiente", "CITL", "sensibilidad",
                                           "especificidad"]].agg(["mean", "std"]).T.apply(
        lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1) for m in modelos}).T

    # hipótesis (SAP §12): AUC sin calibrar (discriminación)
    praw = {m: prom[m]["p"].to_numpy() for m in modelos}
    pruebas = {m: delong(y, praw[m], praw["RL"]) for m in modelos if m != "RL"}
    p_holm = holm({m: pruebas[m]["p_unilateral"] for m in pruebas})
    reps_raw = bootstrap(y, praw, n=n_boot, semilla=SEMILLA + 1)
    hip = []
    for m, t in pruebas.items():
        dif = (reps_raw[reps_raw.modelo == m]["AUC"].to_numpy()
               - reps_raw[reps_raw.modelo == "RL"]["AUC"].to_numpy())
        dbr = (reps_raw[reps_raw.modelo == m]["Brier"].to_numpy()
               - reps_raw[reps_raw.modelo == "RL"]["Brier"].to_numpy())
        hip.append({"comparacion": f"{m} vs RL", "AUC_modelo": t["AUC_a"], "AUC_RL": t["AUC_b"],
                    "delta_AUC": t["delta"], "IC95_delta": (np.quantile(dif, .025), np.quantile(dif, .975)),
                    "EE_DeLong": t["EE"], "z": t["z"], "p_unilateral": t["p_unilateral"],
                    "p_Holm": p_holm[m], "rechaza_H0": p_holm[m] < ALFA,
                    "delta_Brier": float(np.mean(dbr)),
                    "IC95_delta_Brier": (np.quantile(dbr, .025), np.quantile(dbr, .975))})
    hip = pd.DataFrame(hip)

    dca = pd.concat([beneficio_neto(y, probs[m], [i / 100 for i in range(1, 51)]).assign(modelo=m)
                     for m in modelos])
    return {"oof": oof, "prom": prom, "y": y, "cal": cal, "col_ppal": col_ppal, "probs": probs,
            "umbrales": umbr, "puntual": puntual, "ics": ics, "estabilidad": estab_tab,
            "estab_reps": estab, "hipotesis": hip, "dca": dca}


def subgrupos(y, probs: dict, estratos: pd.Series, n_boot=1000):
    filas = []
    for nivel in sorted(estratos.dropna().unique(), key=str):
        mask = (estratos == nivel).to_numpy()
        ys = y[mask]
        if ys.sum() < 2 or (1 - ys).sum() < 2:
            continue
        reps = bootstrap(ys, {m: probs[m][mask] for m in probs}, n=n_boot, semilla=SEMILLA)
        for m in probs:
            r = resumen(ys, probs[m][mask])
            lo, hi = ic(reps[reps.modelo == m]["AUC"])
            filas.append({"estrato": str(nivel), "modelo": m, "n": int(mask.sum()), "eventos": int(ys.sum()),
                          "AUC": r["AUC"], "IC_inf": lo, "IC_sup": hi, "p_media": r["p_media"],
                          "prevalencia": ys.mean()})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- complementos
# Umbral por pliegue, ganancia de beneficio neto, precisión promedio y potencia.

def umbral_por_pliegue(oof: pd.DataFrame, col: str = "p") -> dict:
    """Desempeño con el umbral de Youden propio de cada pliegue externo (SAP §10-§11).

    Cada predicción fuera de pliegue se clasifica con el umbral fijado en el ciclo
    interno de su propio pliegue, sin usar el pliegue evaluado. Se resume por
    repetición (10 matrices de confusión de 955 episodios) con media y rango.
    """
    reps = por_repeticion(oof, col)
    umbr = oof.groupby(["rep", "pliegue"])["umbral" if col == "p" else "umbral_platt"].first()
    res = {"umbral_mediana_50": float(umbr.median()), "umbral_min": float(umbr.min()),
           "umbral_max": float(umbr.max())}
    for k in ["sensibilidad", "especificidad", "VPP", "VPN", "F1", "VP", "FP", "VN", "FN"]:
        res[f"{k}_media"] = float(reps[k].mean())
        res[f"{k}_min"] = float(reps[k].min())
        res[f"{k}_max"] = float(reps[k].max())
    return res


def umbral_agregado_ilustrativo(prom: pd.DataFrame, oof: pd.DataFrame) -> dict:
    """Regla de umbral único (ilustrativa): mediana global de medianas por episodio
    aplicada a la OOF promediada, frente a la mediana directa de los 50 umbrales."""
    from .metricas import en_umbral
    u_episodios = float(prom["umbral"].median())
    u_directa = float(oof.groupby(["rep", "pliegue"])["umbral"].first().median())
    y, p = prom["y"].to_numpy(), prom["p"].to_numpy()
    a, b = en_umbral(y, p, u_episodios), en_umbral(y, p, u_directa)
    return {"umbral_mediana_episodios": u_episodios, "VP_FP_VN_FN_mediana_episodios": f"{a['VP']}/{a['FP']}/{a['VN']}/{a['FN']}",
            "umbral_mediana_directa": u_directa, "VP_FP_VN_FN_directa": f"{b['VP']}/{b['FP']}/{b['VN']}/{b['FN']}"}


def ap_convenciones(y, p) -> dict:
    """Precisión promedio (AP, suma escalonada de sklearn) frente al área trapezoidal PR."""
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve
    prec, rec, _ = precision_recall_curve(y, p)
    return {"AP": float(average_precision_score(y, p)), "AUC_PR_trapezoidal": float(auc(rec, prec))}


def ganancia_dca(y, probs: dict, umbrales=None, n_boot=N_BOOTSTRAP, semilla=SEMILLA) -> pd.DataFrame:
    """Beneficio neto de cada modelo menos el de la mejor estrategia de referencia
    (máx. entre «tratar a todos» y «no tratar a nadie»), con IC 95 % por bootstrap
    estratificado de las predicciones fuera de pliegue fijas (IC condicional: no
    reproduce el reajuste, la selección ni la búsqueda)."""
    y = np.asarray(y).astype(int)
    umbrales = umbrales or [i / 100 for i in range(5, 31)]
    rng = np.random.default_rng(semilla)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]

    def gan(yb, pb, t):
        n = len(yb); prev = yb.mean()
        pred = pb >= t
        bn = ((pred & (yb == 1)).sum() - (pred & (yb == 0)).sum() * t / (1 - t)) / n
        ref = max(prev - (1 - prev) * t / (1 - t), 0.0)
        return bn, ref

    filas = []
    boot = {m: {t: [] for t in umbrales} for m in probs}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        for m, p in probs.items():
            pb = np.asarray(p)[idx]
            for t in umbrales:
                bn, ref = gan(y[idx], pb, t)
                boot[m][t].append(bn - ref)
    for m, p in probs.items():
        for t in umbrales:
            bn, ref = gan(y, np.asarray(p), t)
            pred = np.asarray(p) >= t
            lo, hi = np.quantile(boot[m][t], [0.025, 0.975])
            filas.append({"modelo": m, "umbral": t, "bn_modelo": bn, "bn_referencia": ref,
                          "ganancia": bn - ref, "IC_inf": lo, "IC_sup": hi,
                          "VP": int((pred & (y == 1)).sum()), "FP": int((pred & (y == 0)).sum())})
    return pd.DataFrame(filas)


def rangos_positivos(g: pd.DataFrame) -> dict:
    """Tramos contiguos de umbrales (cuadrícula de 1 %) con ganancia > 0 por modelo."""
    out = {}
    for m, d in g.sort_values("umbral").groupby("modelo"):
        tramos, ini, prev = [], None, None
        for t, v in zip(d.umbral, d.ganancia):
            if v > 0 and ini is None:
                ini = t
            if v <= 0 and ini is not None:
                tramos.append((ini, prev)); ini = None
            prev = t
        if ini is not None:
            tramos.append((ini, prev))
        out[m] = tramos
    return out


def potencia_prueba_reservada(auc1=0.70, auc2=0.75, eventos=30, no_eventos=209, r=0.6, alfa=0.05):
    """Potencia aproximada para ΔAUC con varianzas de Hanley-McNeil (1982) y
    correlación r entre los AUC de dos modelos evaluados en los mismos casos."""
    from scipy.stats import norm

    def var(a):
        q1, q2 = a / (2 - a), 2 * a ** 2 / (1 + a)
        return (a * (1 - a) + (eventos - 1) * (q1 - a ** 2) + (no_eventos - 1) * (q2 - a ** 2)) / (eventos * no_eventos)

    v1, v2 = var(auc1), var(auc2)
    ee = np.sqrt(v1 + v2 - 2 * r * np.sqrt(v1 * v2))
    z = (auc2 - auc1) / ee
    return {"EE_delta": float(ee), "potencia_bilateral": float(norm.cdf(z - norm.ppf(1 - alfa / 2))),
            "potencia_unilateral": float(norm.cdf(z - norm.ppf(1 - alfa))),
            "semiamplitud_IC_AUC": float(1.96 * np.sqrt(v1))}
