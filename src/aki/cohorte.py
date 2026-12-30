"""Construcción de la cohorte analítica y del desenlace (SAP §2-§3).

Funciones:
- desenlaces(df): calcula cr0 (creatinina basal), cr1 (postoperatoria), el
  proxy principal `aki_proxy` y el desenlace de sensibilidad `aki_razon`.
- detectar_duplicados(df): marca episodios con igual fecha de nacimiento,
  sexo y fecha de cirugía; los idénticos en los ocho campos de deduplicación
  (CAMPOS_CLINICOS_DUP) se resuelven conservando el primero y los
  discordantes se excluyen completos. «Idéntico» se refiere solo a esos
  ocho campos: el par resuelto difiere en otros campos (p. ej., FEVI).
- construir_cohorte(df): aplica los criterios en orden fijo y devuelve
  (cohorte, tabla_de_flujo).

Abreviaturas: CRM = cirugía de revascularización miocárdica (CABG);
cr0/cr1 = creatinina sérica basal/postoperatoria en mg/dL.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PERIODO
from .datos import a_numero

CAMPOS_CLINICOS_DUP = [
    "Última creatinina preoperatoria", "Creatinina post-operatoria",
    "CEC (mín)", "Clampeo (mín)", "Número de puentes", "Peso", "Altura",
    "Cirugía valvular",
]


DECIMALES_CREATININA = 2  # precisión documentada del Excel (mg/dL con hasta 2 decimales)


def criterios_creatinina(cr0, cr1, decimales: int = DECIMALES_CREATININA):
    """Evalúa los dos criterios con aritmética entera en la precisión del registro.

    Con creatininas en centésimas (c0, c1), Δ ≥ 0,3 mg/dL equivale a c1 − c0 ≥ 30 y
    la razón ≥ 1,5 equivale a 2·c1 ≥ 3·c0. Así se evitan errores de punto flotante
    (p. ej., 0,82 − 0,52 = 0,29999…) y ambos límites quedan inclusivos.
    """
    f = 10 ** decimales
    c0 = np.round(np.asarray(cr0, float) * f)
    c1 = np.round(np.asarray(cr1, float) * f)
    with np.errstate(invalid="ignore"):
        absoluto = (c1 - c0) >= 0.3 * f
        razon = 2 * c1 >= 3 * c0
    return absoluto & ~np.isnan(c0) & ~np.isnan(c1), razon & ~np.isnan(c0) & ~np.isnan(c1)


def desenlaces(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega cr0, cr1, delta, razón, par_valido, aki_proxy y aki_razon."""
    out = df.copy()
    out["cr0"] = a_numero(out["Última creatinina preoperatoria"])
    out["cr1"] = a_numero(out["Creatinina post-operatoria"])
    out["par_valido"] = (out["cr0"] > 0) & (out["cr1"] > 0)
    out["delta_cr"] = out["cr1"] - out["cr0"]
    out["razon_cr"] = out["cr1"] / out["cr0"]
    absoluto, razon = criterios_creatinina(out["cr0"], out["cr1"])
    out["aki_proxy"] = np.where(out["par_valido"], (absoluto | razon).astype(float), np.nan)
    out["aki_razon"] = np.where(out["par_valido"], razon.astype(float), np.nan)
    out["criterio"] = np.select(
        [~out["par_valido"], absoluto & razon, absoluto, razon],
        ["no evaluable", "ambos", "solo absoluto", "solo razón"],
        default="negativo",
    )
    return out


def _clave_duplicado(df):
    fn = pd.to_datetime(df["Fecha de nacimiento"], errors="coerce").dt.strftime("%Y-%m-%d")
    fc = pd.to_datetime(df["Fecha de cirugía"], errors="coerce").dt.strftime("%Y-%m-%d")
    return fn + "|" + df["Sexo"].astype(str) + "|" + fc


def detectar_duplicados(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una tabla con los grupos duplicados y la acción aplicada."""
    clave = _clave_duplicado(df)
    filas = []
    for k, grupo in df.groupby(clave):
        if len(grupo) < 2:
            continue
        identicos = grupo[CAMPOS_CLINICOS_DUP].astype(str).nunique().max() == 1
        for j, (idx, fila) in enumerate(grupo.iterrows()):
            filas.append({
                "indice": idx, "hoja": fila["hoja"], "fila_excel": fila["fila_excel"],
                "grupo": k.split("|")[2][:7], "tipo": "idéntico" if identicos else "discordante",
                "accion": ("conservar" if j == 0 else "excluir") if identicos else "excluir",
            })
    return pd.DataFrame(filas)


def construir_cohorte(df: pd.DataFrame):
    """Aplica los criterios de elegibilidad en orden y registra el flujo."""
    d = desenlaces(df)
    edad = pd.to_numeric(d["Edad"], errors="coerce")
    fcir = pd.to_datetime(d["Fecha de cirugía"], errors="coerce")
    flujo = [("Registros fuente (hojas 2023-2025)", len(d), "")]

    def paso(mascara, etiqueta, motivo):
        nonlocal d, edad, fcir
        excl = int((~mascara).sum())
        d, edad, fcir = d[mascara], edad[mascara], fcir[mascara]
        flujo.append((etiqueta, len(d), f"{excl} excluidos: {motivo}"))

    paso(d["CRM"].eq("Sí"), "CRM registrada como «Sí»", "sin CRM")
    paso(edad >= 18, "Edad válida ≥ 18 años", "edad inválida o < 18")
    paso(fcir.between(pd.Timestamp(PERIODO[0]), pd.Timestamp(PERIODO[1])),
         "Fecha de cirugía 2023-2025", "fecha fuera del período")
    dups = detectar_duplicados(d)
    excluir = set(dups.loc[dups["accion"] == "excluir", "indice"]) if len(dups) else set()
    paso(~d.index.isin(excluir), "Sin duplicados", "duplicados (idénticos: se conserva uno; discordantes: todos)")
    paso(d["Diálisis preop"].ne("Sí"), "Sin diálisis preoperatoria", "diálisis preoperatoria (AKI no aplicable)")
    paso(d["par_valido"], "Par válido de creatininas (cohorte analítica)", "creatinina ausente, cero o no convertible")
    tabla = pd.DataFrame(flujo, columns=["paso", "n", "detalle"])
    eventos = [None] * len(tabla)
    eventos[-1] = int(d["aki_proxy"].sum())
    tabla["eventos_aki_proxy"] = pd.array(eventos, dtype="Int64")
    return d.copy(), tabla, dups
