"""Carga y armonización del Excel fuente.

Funciones:
- cargar_base(ruta): lee las tres hojas anuales, armoniza encabezados y
  devuelve un único DataFrame con columnas `hoja` y `fila_excel`.
- a_numero(serie): extrae el primer número de textos como "83 kg" o "1.2 mg/dl".
- si_no(serie): convierte «Sí»/«No» a 1/0 y cualquier otro valor
  («Desconocido», vacío) a NaN.

La hoja 2023 tiene 319 columnas y las hojas 2024-2025 tienen 320: falta
«Código Fonasa» (posición 77). Se inserta vacía para alinear por nombre y
posición. Los encabezados repetidos (p. ej. «Tipo», «Edad», «Sexo») se
desambiguan con sufijo «__k» en orden de aparición, sin perder el bloque
clínico al que pertenecen.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import HOJAS, RUTA_BASE

_POS_CODIGO_FONASA = 77


def _nombres_unicos(encabezados):
    vistos, nombres = {}, []
    for h in encabezados:
        h = str(h).strip()
        k = vistos.get(h, 0)
        vistos[h] = k + 1
        nombres.append(h if k == 0 else f"{h}__{k}")
    return nombres


def cargar_base(ruta=RUTA_BASE) -> pd.DataFrame:
    """Lee y concatena las hojas anuales con encabezados armonizados."""
    marcos, referencia = [], None
    for hoja in HOJAS:
        crudo = pd.read_excel(ruta, sheet_name=hoja, header=None)
        encabezados = list(crudo.iloc[0])
        datos = crudo.iloc[1:].reset_index(drop=True)
        if len(encabezados) == 319:
            datos.insert(_POS_CODIGO_FONASA, "__insertada", np.nan)
            encabezados = (
                encabezados[:_POS_CODIGO_FONASA]
                + ["Código Fonasa"]
                + encabezados[_POS_CODIGO_FONASA:]
            )
        nombres = _nombres_unicos(encabezados)
        if referencia is None:
            referencia = nombres
        elif nombres != referencia:
            raise ValueError(f"Encabezados de la hoja {hoja} no armonizan")
        datos.columns = nombres
        datos["hoja"] = int(hoja)
        datos["fila_excel"] = np.arange(2, len(datos) + 2)
        marcos.append(datos)
    return pd.concat(marcos, ignore_index=True)


_NUM = re.compile(r"-?\d+(?:[.,]\d+)?")


def a_numero(serie: pd.Series) -> pd.Series:
    """Primer número de cada celda; NaN si no hay número convertible."""

    def _f(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        if isinstance(x, (int, float, np.integer, np.floating)):
            return float(x)
        m = _NUM.search(str(x))
        return float(m.group(0).replace(",", ".")) if m else np.nan

    return serie.map(_f).astype(float)


def si_no(serie: pd.Series) -> pd.Series:
    """«Sí» → 1, «No» → 0, otro valor → NaN."""
    mapa = {"Sí": 1.0, "Si": 1.0, "SI": 1.0, "No": 0.0, "NO": 0.0}
    return serie.map(lambda x: mapa.get(str(x).strip(), np.nan)).astype(float)
