"""Línea base solo con eGFR (análisis post hoc, no preespecificado en el SAP v1.0).

Repite la validación cruzada anidada de la regresión logística con un único
predictor, el eGFR CKD-EPI 2021, para medir cuánto aportan los otros 17
candidatos. Mantiene las particiones externas, la semilla, la imputación, la
estandarización, el número de configuraciones, la puntuación y los espacios de
C, l1_ratio y splines de la regresión logística principal. Lo único que cambia
es que la selección L1 anidada se reemplaza por la retención fija del eGFR.

Análisis:
- egfr_principal: desenlace aki_proxy, 5 x 10 (mismas particiones que `principal`).
- egfr_s1_razon:  desenlace aki_razon, 5 x 5 (mismas particiones que `s1_razon`).

Uso:
    python scripts/ejecutar_egfr.py              # reutiliza el caché si las huellas coinciden
    python scripts/ejecutar_egfr.py --forzar     # recalcula

Huellas: además de las globales, la entrada del manifiesto registra
script_sha256 (este archivo).
"""
import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,  # noqa: E402
                                     StratifiedKFold, cross_val_predict)

from aki.config import (CV_EXTERNA_PLIEGUES, CV_EXTERNA_REPETICIONES,  # noqa: E402
                        CV_EXTERNA_REPETICIONES_SENS, CV_INTERNA_PLIEGUES, DIR_OOF,
                        METRICA_BUSQUEDA, N_ITER_BUSQUEDA, SEMILLA)
from aki.huellas import (escribir_manifiesto, huellas_globales, leer_manifiesto, sha_archivo,  # noqa: E402
                         sha_array, sha_particiones, sha_particiones_oof)
from aki.metricas import _logit  # noqa: E402
from aki.modelos import espacio, pipeline  # noqa: E402
from aki.validacion import _params_legibles, _platt, umbral_youden  # noqa: E402
from ejecutar_cv import COLS, datos, log  # noqa: E402


class SoloPredictor(BaseEstimator, TransformerMixin):
    """Retiene una única columna (reemplaza a la selección L1)."""

    def __init__(self, columna="egfr"):
        self.columna = columna

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def transform(self, X):
        return X[[self.columna]]

    def get_feature_names_out(self, input_features=None):
        return pd.Index([self.columna]).to_numpy()


def pipeline_egfr():
    """Pipeline de la regresión logística con el paso `seleccionar` reemplazado."""
    p = pipeline("RL")
    p.set_params(seleccionar=SoloPredictor("egfr"))
    return p


def espacio_egfr():
    """Espacio de la regresión logística sin k (el número de predictores es fijo)."""
    return {k: v for k, v in espacio("RL").items() if k != "seleccionar__max_features"}


def cv_egfr(X, y, repeticiones):
    externa = RepeatedStratifiedKFold(n_splits=CV_EXTERNA_PLIEGUES, n_repeats=repeticiones,
                                      random_state=SEMILLA)
    filas, meta = [], []
    for i, (tr, te) in enumerate(externa.split(X, y)):
        rep, pliegue = divmod(i, CV_EXTERNA_PLIEGUES)
        interna = StratifiedKFold(CV_INTERNA_PLIEGUES, shuffle=True, random_state=SEMILLA + i)
        busq = RandomizedSearchCV(pipeline_egfr(), espacio_egfr(), n_iter=N_ITER_BUSQUEDA,
                                  scoring=METRICA_BUSQUEDA, cv=interna, n_jobs=2,
                                  random_state=SEMILLA + i, refit=True, error_score="raise")
        busq.fit(X.iloc[tr], y[tr])
        oof_int = cross_val_predict(clone(busq.best_estimator_), X.iloc[tr], y[tr], cv=interna,
                                    method="predict_proba", n_jobs=2)[:, 1]
        umbral, platt = umbral_youden(y[tr], oof_int), _platt(y[tr], oof_int)
        p = busq.best_estimator_.predict_proba(X.iloc[te])[:, 1]
        pp = platt.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        up = float(platt.predict_proba(_logit([umbral]).reshape(-1, 1))[0, 1])
        filas += [{"rep": rep, "pliegue": pliegue, "pos": int(k), "y": int(y[k]), "p": float(p[j]),
                   "p_platt": float(pp[j]), "umbral": umbral, "umbral_platt": up}
                  for j, k in enumerate(te)]
        meta.append({"rep": rep, "pliegue": pliegue, "logloss_interna": float(-busq.best_score_),
                     "params": json.dumps(_params_legibles(busq.best_params_), ensure_ascii=False)})
    return pd.DataFrame(filas), pd.DataFrame(meta)


ANALISIS = {"egfr_principal": ("aki_proxy", CV_EXTERNA_REPETICIONES),
            "egfr_s1_razon": ("aki_razon", CV_EXTERNA_REPETICIONES_SENS)}


def main(forzar=False):
    D = datos()
    X = D[COLS]
    glob = huellas_globales()
    script_sha = sha_archivo(Path(__file__).resolve())
    X_sha = sha_array(X.to_numpy(dtype=float))
    for nombre, (desenlace, reps) in ANALISIS.items():
        clave, y = f"{nombre}/RL", D[desenlace].to_numpy()
        y_sha = sha_array(y)
        splits = list(RepeatedStratifiedKFold(n_splits=CV_EXTERNA_PLIEGUES, n_repeats=reps,
                                              random_state=SEMILLA).split(X, y))
        part_sha = sha_particiones(splits)
        esperado = {**glob, "script_sha256": script_sha, "y_sha256": y_sha, "X_sha256": X_sha}
        previo = leer_manifiesto().get("analisis", {}).get(clave, {})
        destino = DIR_OOF / f"{nombre}_RL.csv.gz"
        if destino.exists() and not forzar and all(previo.get(k) == v for k, v in esperado.items()):
            log(f"{clave}: caché válido (huellas coincidentes), se reutiliza")
            continue
        log(f"{clave}: inicio (n={len(y)}, eventos={int(y.sum())}, R={reps})")
        t0 = time.time()
        oof, meta = cv_egfr(X, y, reps)
        oof["indice_cohorte"] = oof["pos"]
        if sha_particiones_oof(oof, CV_EXTERNA_PLIEGUES) != part_sha:
            raise RuntimeError(f"{clave}: las particiones no coinciden con las esperadas")
        oof.to_csv(destino, index=False)
        meta.to_csv(DIR_OOF / f"{nombre}_RL_meta.csv", index=False)
        man = leer_manifiesto()
        man.setdefault("analisis", {})[clave] = {
            **esperado, "particiones_sha256": part_sha, "n": int(len(y)), "eventos": int(y.sum()),
            "repeticiones": reps, "preespecificado": False,
            "inicio": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
            "duracion_s": round(time.time() - t0, 1)}
        escribir_manifiesto(man)
        log(f"{clave}: fin ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forzar", action="store_true")
    main(ap.parse_args().forzar)
