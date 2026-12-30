"""Validación cruzada anidada repetida y ajuste de modelos finales (SAP §9-§10, §15).

Nombres:
- cv_anidada: ejecuta la CV externa repetida (5 pliegues × R repeticiones);
  en cada pliegue hace la búsqueda interna (RandomizedSearchCV), fija el umbral
  de Youden y el recalibrador de Platt con predicciones fuera de pliegue
  internas, y predice el pliegue externo.
- ajustar_final: aplica la misma búsqueda sobre toda la cohorte y reajusta el
  mejor pipeline en el 100 % de los datos (modelo a interpretar).
- Platt: regresión logística univariada de y sobre logit(p) (Platt, 1999).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict)

from .config import (CV_EXTERNA_PLIEGUES, CV_INTERNA_PLIEGUES, METRICA_BUSQUEDA,
                     N_ITER_BUSQUEDA, SEMILLA)
from .metricas import _logit
from .modelos import espacio, pipeline


def umbral_youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return float(min(thr[j], 1.0))


def _platt(y, p):
    m = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    m.fit(_logit(p).reshape(-1, 1), y)
    return m


def _buscar(X, y, nombre, semilla, ponderar, n_jobs):
    interna = StratifiedKFold(CV_INTERNA_PLIEGUES, shuffle=True, random_state=semilla)
    busq = RandomizedSearchCV(
        pipeline(nombre, ponderar), espacio(nombre), n_iter=N_ITER_BUSQUEDA,
        scoring=METRICA_BUSQUEDA, cv=interna, n_jobs=n_jobs, random_state=semilla,
        refit=True, error_score="raise")
    busq.fit(X, y)
    oof = cross_val_predict(clone(busq.best_estimator_), X, y, cv=interna,
                            method="predict_proba", n_jobs=n_jobs)[:, 1]
    return busq, oof


def _seleccionadas(est):
    return list(est.named_steps["seleccionar"].get_feature_names_out())


def _params_legibles(params):
    return {k: (type(v).__name__ if not isinstance(v, (int, float, str, type(None))) else v)
            for k, v in params.items()}


def cv_anidada(X: pd.DataFrame, y: np.ndarray, nombre: str, repeticiones: int,
               semilla: int = SEMILLA, ponderar: bool = False, n_jobs: int = 2, log=print):
    externa = RepeatedStratifiedKFold(n_splits=CV_EXTERNA_PLIEGUES, n_repeats=repeticiones,
                                      random_state=semilla)
    filas, meta = [], []
    t0 = time.time()
    for i, (tr, te) in enumerate(externa.split(X, y)):
        rep, pliegue = divmod(i, CV_EXTERNA_PLIEGUES)
        busq, oof_int = _buscar(X.iloc[tr], y[tr], nombre, semilla + i, ponderar, n_jobs)
        mejor = busq.best_estimator_
        umbral = umbral_youden(y[tr], oof_int)
        platt = _platt(y[tr], oof_int)
        p = mejor.predict_proba(X.iloc[te])[:, 1]
        p_platt = platt.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        umbral_platt = float(platt.predict_proba(_logit(np.array([umbral])).reshape(-1, 1))[0, 1])
        for j, idx in enumerate(te):
            filas.append({"rep": rep, "pliegue": pliegue, "pos": int(idx), "y": int(y[idx]),
                          "p": float(p[j]), "p_platt": float(p_platt[j]),
                          "umbral": umbral, "umbral_platt": umbral_platt})
        meta.append({"rep": rep, "pliegue": pliegue, "logloss_interna": float(-busq.best_score_),
                     "params": json.dumps(_params_legibles(busq.best_params_), ensure_ascii=False),
                     "seleccionadas": "|".join(_seleccionadas(mejor))})
        log(f"[{nombre}] rep {rep + 1}/{repeticiones} pliegue {pliegue + 1}: "
            f"{time.time() - t0:.0f} s acumulados")
    return pd.DataFrame(filas), pd.DataFrame(meta)


def ajustar_final(X, y, nombre, semilla=SEMILLA, n_jobs=2):
    """Búsqueda interna sobre toda la cohorte y reajuste en el 100 %."""
    busq, oof = _buscar(X, y, nombre, semilla, False, n_jobs)
    return {"modelo": busq.best_estimator_, "params": _params_legibles(busq.best_params_),
            "params_obj": busq.best_params_, "umbral": umbral_youden(y, oof),
            "platt": _platt(y, oof), "oof_interna": oof,
            "seleccionadas": _seleccionadas(busq.best_estimator_)}
