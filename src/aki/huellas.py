"""Huellas (SHA-256) para reutilizar resultados guardados solo si son válidos.

Una predicción fuera de pliegue (OOF) guardada en results/oof se reutiliza
únicamente si coinciden, con las registradas en results/manifest.json:
- la huella del Excel fuente (excel_sha256),
- la huella del plan de análisis (sap_sha256, docs/SAP_v1.0.md),
- la huella del código que determina el cómputo (codigo_sha256: módulos de
  src/aki que construyen cohorte, variables, pipelines y validación, más
  scripts/ejecutar_cv.py),
- la huella de las etiquetas y de la matriz de predictores del análisis
  (y_sha256, X_sha256) y la de las particiones externas (particiones_sha256).

Si alguna difiere, el análisis se recalcula. verificar_oof() repite los
controles al leer el caché desde los notebooks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DIR_RESULTADOS, RAIZ, RUTA_BASE

MANIFIESTO = DIR_RESULTADOS / "manifest.json"
ARCHIVOS_CODIGO = ["src/aki/config.py", "src/aki/datos.py", "src/aki/cohorte.py",
                   "src/aki/variables.py", "src/aki/modelos.py", "src/aki/validacion.py",
                   "scripts/ejecutar_cv.py"]


def sha_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def sha_codigo() -> str:
    h = hashlib.sha256()
    for rel in ARCHIVOS_CODIGO:
        h.update(rel.encode())
        h.update((RAIZ / rel).read_bytes())
    return h.hexdigest()


def sha_array(a) -> str:
    a = np.ascontiguousarray(np.asarray(a, dtype=float))
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def sha_particiones(splits) -> str:
    h = hashlib.sha256()
    for i, (_, te) in enumerate(splits):
        h.update(f"{i}:".encode())
        h.update(np.sort(np.asarray(te, dtype=np.int64)).tobytes())
    return h.hexdigest()


def sha_particiones_oof(oof: pd.DataFrame, pliegues: int) -> str:
    h = hashlib.sha256()
    for (rep, pl), d in oof.groupby(["rep", "pliegue"], sort=True):
        h.update(f"{rep * pliegues + pl}:".encode())
        h.update(np.sort(d["pos"].to_numpy(dtype=np.int64)).tobytes())
    return h.hexdigest()


def huellas_globales() -> dict:
    return {"excel_sha256": sha_archivo(RUTA_BASE),
            "sap_sha256": sha_archivo(RAIZ / "docs" / "SAP_v1.0.md"),
            "codigo_sha256": sha_codigo()}


def leer_manifiesto() -> dict:
    if MANIFIESTO.exists():
        return json.loads(MANIFIESTO.read_text(encoding="utf-8"))
    return {"analisis": {}}


def escribir_manifiesto(m: dict) -> None:
    MANIFIESTO.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def entrada_valida(clave: str, globales: dict, y_sha: str, X_sha: str) -> bool:
    e = leer_manifiesto().get("analisis", {}).get(clave)
    if not e:
        return False
    return all(e.get(k) == v for k, v in globales.items()) and e.get("y_sha256") == y_sha \
        and e.get("X_sha256") == X_sha


def verificar_oof(analisis: str, modelo: str, oof: pd.DataFrame, y: np.ndarray, X: pd.DataFrame,
                  pliegues: int = 5) -> dict:
    """Controles al leer el caché: huellas, etiquetas, particiones y una OOF por episodio y repetición."""
    clave = f"{analisis}/{modelo}"
    e = leer_manifiesto()["analisis"].get(clave)
    if e is None:
        raise RuntimeError(f"{clave}: sin entrada en el manifiesto; ejecutar scripts/ejecutar_cv.py")
    g = huellas_globales()
    controles = {k: e.get(k) == v for k, v in g.items()}
    controles["y_sha256"] = e.get("y_sha256") == sha_array(y)
    controles["X_sha256"] = e.get("X_sha256") == sha_array(X.to_numpy(dtype=float))
    controles["particiones"] = e.get("particiones_sha256") == sha_particiones_oof(oof, pliegues)
    controles["etiquetas_oof"] = bool((oof["y"].to_numpy() == np.asarray(y)[oof["pos"].to_numpy()]).all())
    conteo = oof.groupby(["rep", "pos"]).size()
    controles["una_oof_por_episodio_y_rep"] = bool((conteo == 1).all()) and \
        conteo.index.get_level_values("pos").nunique() == len(y)
    fallidos = [k for k, v in controles.items() if not v]
    if fallidos:
        raise RuntimeError(f"{clave}: caché inválido ({', '.join(fallidos)}); recalcular")
    return controles
