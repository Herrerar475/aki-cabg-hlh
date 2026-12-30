"""Análisis de sensibilidad S4 (no preespecificado en el SAP v1.0): casos completos.

Repite la validación cruzada anidada (5 × 5, mismos pipelines, búsqueda y semilla)
solo en los episodios sin faltantes en los 18 predictores candidatos, para
contrastar la imputación iterativa del análisis principal con el análisis de
casos completos. Se agregó después de
conocer los resultados principales: es un análisis post hoc y se informa como tal.

Uso:
    python scripts/ejecutar_s4.py              # reutiliza el caché si las huellas coinciden
    python scripts/ejecutar_s4.py --forzar     # recalcula

Huellas: además de las globales (Excel, SAP y código de src/aki y ejecutar_cv.py),
la entrada del manifiesto registra script_sha256 (este archivo).
"""
import argparse
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

from aki.config import CV_EXTERNA_PLIEGUES, CV_EXTERNA_REPETICIONES_SENS, DIR_OOF, SEMILLA  # noqa: E402
from aki.huellas import (escribir_manifiesto, huellas_globales, leer_manifiesto, sha_archivo,  # noqa: E402
                         sha_array, sha_particiones, sha_particiones_oof)
from aki.validacion import cv_anidada  # noqa: E402
from aki.variables import PREDICTORES  # noqa: E402
from ejecutar_cv import COLS, datos, log  # noqa: E402

ANALISIS = "s4_casos_completos"


def datos_s4(D):
    """Episodios sin faltantes en los 18 predictores candidatos (desenlace aki_proxy)."""
    d = D[D[PREDICTORES].notna().all(axis=1)].reset_index(drop=True)
    return d, d[COLS], d["aki_proxy"].to_numpy()


def entrada_valida_s4(clave, glob, y_sha, X_sha, script_sha):
    e = leer_manifiesto().get("analisis", {}).get(clave)
    return bool(e) and all(e.get(k) == v for k, v in glob.items()) and e.get("y_sha256") == y_sha \
        and e.get("X_sha256") == X_sha and e.get("script_sha256") == script_sha


def main(modelos, forzar=False):
    D = datos()
    idx_completos = D.index[D[PREDICTORES].notna().all(axis=1)].to_numpy()
    d, X, y = datos_s4(D)
    glob = huellas_globales()
    script_sha = sha_archivo(Path(__file__).resolve())
    y_sha, X_sha = sha_array(y), sha_array(X.to_numpy(dtype=float))
    splits = list(RepeatedStratifiedKFold(n_splits=CV_EXTERNA_PLIEGUES, n_repeats=CV_EXTERNA_REPETICIONES_SENS,
                                          random_state=SEMILLA).split(X, y))
    part_sha = sha_particiones(splits)
    for m in modelos:
        clave = f"{ANALISIS}/{m}"
        destino = DIR_OOF / f"{ANALISIS}_{m}.csv.gz"
        if destino.exists() and not forzar and entrada_valida_s4(clave, glob, y_sha, X_sha, script_sha):
            log(f"{clave}: caché válido (huellas coincidentes), se reutiliza")
            continue
        log(f"{clave}: inicio (n={len(y)}, eventos={int(y.sum())}, R={CV_EXTERNA_REPETICIONES_SENS})")
        t0 = time.time()
        oof, meta = cv_anidada(X, y, m, CV_EXTERNA_REPETICIONES_SENS, log=log)
        oof["indice_cohorte"] = idx_completos[oof["pos"].to_numpy()]
        if sha_particiones_oof(oof, CV_EXTERNA_PLIEGUES) != part_sha:
            raise RuntimeError(f"{clave}: las particiones de la OOF no coinciden con las esperadas")
        oof.to_csv(destino, index=False)
        meta.to_csv(DIR_OOF / f"{ANALISIS}_{m}_meta.csv", index=False)
        man = leer_manifiesto()
        man.setdefault("analisis", {})[clave] = {
            **glob, "script_sha256": script_sha, "y_sha256": y_sha, "X_sha256": X_sha,
            "particiones_sha256": part_sha, "n": int(len(y)), "eventos": int(y.sum()),
            "repeticiones": CV_EXTERNA_REPETICIONES_SENS, "preespecificado": False,
            "inicio": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
            "duracion_s": round(time.time() - t0, 1)}
        escribir_manifiesto(man)
        log(f"{clave}: fin ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["RL", "XGB", "RF"])
    ap.add_argument("--forzar", action="store_true")
    a = ap.parse_args()
    main(a.modelos, a.forzar)
