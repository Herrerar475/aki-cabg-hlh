"""Ejecuta los cómputos pesados y los guarda en results/ (caché de los notebooks).

Uso:
    python scripts/ejecutar_cv.py --analisis todos            # principal, S1-S3, final y curvas
    python scripts/ejecutar_cv.py --analisis principal --modelos RL XGB RF
    python scripts/ejecutar_cv.py --analisis s1_razon s2_aislada s3_ponderado
    python scripts/ejecutar_cv.py --analisis final curvas

Reutilización del caché: un archivo de results/oof se reutiliza solo si su
entrada en results/manifest.json tiene las mismas huellas SHA-256 del Excel,
del SAP, del código (src/aki/huellas.py) y de las etiquetas y predictores del
análisis. En cualquier otro caso se recalcula. --forzar recalcula siempre.

Análisis (SAP §9, §15, §16):
- principal: desenlace aki_proxy, cohorte completa, 10 repeticiones.
- s1_razon: desenlace aki_razon (razón ≥ 1,5), 5 repeticiones.
- s2_aislada: CRM sin cirugía valvular registrada («Cirugía valvular» = No), 5 repeticiones.
- s3_ponderado: ponderación de clases, 5 repeticiones.
- final: modelos finales en el 100 % de la cohorte (para SHAP/LIME).
- curvas: curvas de aprendizaje con hiperparámetros finales (elegidos en la
  cohorte completa) y submuestras estratificadas por año de cirugía y desenlace.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split  # noqa: E402

from aki.cohorte import construir_cohorte  # noqa: E402
from aki.config import (CV_EXTERNA_PLIEGUES, CV_EXTERNA_REPETICIONES,  # noqa: E402
                        CV_EXTERNA_REPETICIONES_SENS, DIR_MODELOS, DIR_OOF, DIR_TABLAS, SEMILLA)
from aki.huellas import (escribir_manifiesto, entrada_valida, huellas_globales,  # noqa: E402
                         leer_manifiesto, sha_array, sha_particiones, sha_particiones_oof)
from aki.datos import cargar_base  # noqa: E402
from aki.validacion import ajustar_final, cv_anidada  # noqa: E402
from aki.variables import AUXILIARES, PREDICTORES, derivar  # noqa: E402

COLS = PREDICTORES + AUXILIARES


def datos():
    coh, _, _ = construir_cohorte(cargar_base())
    return derivar(coh).reset_index(drop=True)


def log(msg):
    linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(linea, flush=True)
    with open(RAIZ / "results" / "logs" / "ejecucion.log", "a", encoding="utf-8") as f:
        f.write(linea + "\n")


CONFIG = {
    "principal": dict(y="aki_proxy", filtro=None, R=CV_EXTERNA_REPETICIONES, ponderar=False),
    "s1_razon": dict(y="aki_razon", filtro=None, R=CV_EXTERNA_REPETICIONES_SENS, ponderar=False),
    "s2_aislada": dict(y="aki_proxy", filtro="aislada", R=CV_EXTERNA_REPETICIONES_SENS, ponderar=False),
    "s3_ponderado": dict(y="aki_proxy", filtro=None, R=CV_EXTERNA_REPETICIONES_SENS, ponderar=True),
}


def datos_analisis(D, analisis):
    """Devuelve (d, X, y) del análisis; S2 filtra «Cirugía valvular» = No."""
    cfg = CONFIG[analisis]
    d = D if cfg["filtro"] is None else D[D["valvular"] == 0].reset_index(drop=True)
    return d, d[COLS], d[cfg["y"]].to_numpy()


def correr(D, analisis, modelos, forzar=False):
    cfg = CONFIG[analisis]
    d, X, y = datos_analisis(D, analisis)
    glob = huellas_globales()
    y_sha, X_sha = sha_array(y), sha_array(X.to_numpy(dtype=float))
    splits = list(RepeatedStratifiedKFold(n_splits=CV_EXTERNA_PLIEGUES, n_repeats=cfg["R"],
                                          random_state=SEMILLA).split(X, y))
    part_sha = sha_particiones(splits)
    for m in modelos:
        clave = f"{analisis}/{m}"
        destino = DIR_OOF / f"{analisis}_{m}.csv.gz"
        if destino.exists() and not forzar and entrada_valida(clave, glob, y_sha, X_sha):
            log(f"{clave}: caché válido (huellas coincidentes), se reutiliza")
            continue
        log(f"{clave}: inicio (n={len(y)}, eventos={int(y.sum())}, R={cfg['R']})")
        t0 = time.time()
        oof, meta = cv_anidada(X, y, m, cfg["R"], ponderar=cfg["ponderar"], log=log)
        oof["indice_cohorte"] = d.index.to_numpy()[oof["pos"]]
        if sha_particiones_oof(oof, CV_EXTERNA_PLIEGUES) != part_sha:
            raise RuntimeError(f"{clave}: las particiones de la OOF no coinciden con las esperadas")
        oof.to_csv(destino, index=False)
        meta.to_csv(DIR_OOF / f"{analisis}_{m}_meta.csv", index=False)
        man = leer_manifiesto()
        man.setdefault("analisis", {})[clave] = {
            **glob, "y_sha256": y_sha, "X_sha256": X_sha, "particiones_sha256": part_sha,
            "n": int(len(y)), "eventos": int(y.sum()), "repeticiones": cfg["R"],
            "inicio": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
            "duracion_s": round(time.time() - t0, 1)}
        escribir_manifiesto(man)
        log(f"{clave}: fin ({time.time() - t0:.0f} s)")


def final(D, modelos):
    X, y = D[COLS], D["aki_proxy"].to_numpy()
    resumen = {}
    for m in modelos:
        log(f"final/{m}: inicio")
        r = ajustar_final(X, y, m)
        joblib.dump({k: v for k, v in r.items() if k != "params_obj"}, DIR_MODELOS / f"final_{m}.joblib")
        resumen[m] = {"params": r["params"], "umbral_youden": r["umbral"],
                      "seleccionadas": r["seleccionadas"]}
        man = leer_manifiesto()
        man.setdefault("analisis", {})[f"final/{m}"] = {
            **huellas_globales(), "y_sha256": sha_array(y), "X_sha256": sha_array(X.to_numpy(dtype=float)),
            "n": int(len(y)), "eventos": int(y.sum())}
        escribir_manifiesto(man)
        log(f"final/{m}: fin")
    (DIR_TABLAS / "modelos_finales.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))


def _punto_curva(est, X, y, tr, te, frac, estratos, semilla):
    if frac < 1:
        sub, _ = train_test_split(tr, train_size=frac, stratify=estratos[tr], random_state=semilla)
    else:
        sub = tr
    mod = clone(est).fit(X.iloc[sub], y[sub])
    anios = X.iloc[sub][["anio_2024", "anio_2025"]].to_numpy()
    return {"n_entrenamiento": len(sub), "eventos_entrenamiento": int(y[sub].sum()),
            "pct_2023": 100 * float(((anios[:, 0] == 0) & (anios[:, 1] == 0)).mean()),
            "pct_2025": 100 * float(anios[:, 1].mean()),
            "auc_entr": roc_auc_score(y[sub], mod.predict_proba(X.iloc[sub])[:, 1]),
            "auc_val": roc_auc_score(y[te], mod.predict_proba(X.iloc[te])[:, 1])}


def curvas(D, modelos):
    """Curvas de aprendizaje (SAP §16) con composición controlada.

    Cada pliegue externo (5 × 5, estratificado por año de cirugía × desenlace)
    se submuestrea al 20, 40, 60, 80 y 100 % con estratificación por año ×
    desenlace, de modo que todos los tamaños contienen cirugías de 2023, 2024
    y 2025 en la misma proporción. Los hiperparámetros son los del modelo final
    (búsqueda en la cohorte completa): la curva describe el efecto del tamaño
    con hiperparámetros fijos y es optimista en ese aspecto.
    """
    X, y = D[COLS], D["aki_proxy"].to_numpy()
    estratos = (D["anio"].astype(str) + "_" + D["aki_proxy"].astype(str)).to_numpy()
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEMILLA).split(X, estratos))
    fracs = [0.2, 0.4, 0.6, 0.8, 1.0]
    filas = []
    for m in modelos:
        est = joblib.load(DIR_MODELOS / f"final_{m}.joblib")["modelo"]
        res = Parallel(n_jobs=2)(delayed(_punto_curva)(est, X, y, tr, te, f, estratos, SEMILLA + i)
                                 for i, (tr, te) in enumerate(cv) for f in fracs)
        r = pd.DataFrame(res)
        r["frac"] = [f for _ in cv for f in fracs]
        for f, g in r.groupby("frac"):
            filas.append({"modelo": m, "n_entrenamiento": int(round(g.n_entrenamiento.mean())),
                          "eventos_entrenamiento": round(g.eventos_entrenamiento.mean(), 1),
                          "pct_2023": round(g.pct_2023.mean(), 1), "pct_2025": round(g.pct_2025.mean(), 1),
                          "auc_entr_media": g.auc_entr.mean(), "auc_entr_de": g.auc_entr.std(),
                          "auc_val_media": g.auc_val.mean(), "auc_val_de": g.auc_val.std()})
        log(f"curvas/{m}: fin")
    pd.DataFrame(filas).to_csv(DIR_TABLAS / "curvas_aprendizaje.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analisis", nargs="+", required=True)
    ap.add_argument("--modelos", nargs="+", default=["RL", "XGB", "RF"])
    ap.add_argument("--forzar", action="store_true", help="recalcula aunque el caché sea válido")
    a = ap.parse_args()
    orden = (["principal", "final", "curvas", "s1_razon", "s2_aislada", "s3_ponderado"]
             if a.analisis == ["todos"] else a.analisis)
    D = datos()
    for an in orden:
        if an == "final":
            final(D, a.modelos)
        elif an == "curvas":
            curvas(D, a.modelos)
        else:
            correr(D, an, a.modelos, forzar=a.forzar)
