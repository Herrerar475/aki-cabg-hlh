"""Derivación de los 18 predictores candidatos preespecificados (SAP §6).

Todos los predictores están disponibles al término de la cirugía. Nombres:
- edad: años cumplidos.
- sexo_fem: 1 femenino, 0 masculino, NaN desconocido.
- egfr: filtrado glomerular estimado CKD-EPI 2021 (mL/min/1,73 m²) con cr0.
- imc: índice de masa corporal (kg/m²) desde «Peso» y «Altura».
- diabetes, hta, fa_preop, epoc, evp, ic, sca, sit_critica: antecedentes
  binarios (EVP = enfermedad vascular periférica; IC = insuficiencia
  cardíaca; SCA = síndrome coronario agudo; FA = fibrilación auricular).
- fevi: fracción de eyección del ventrículo izquierdo preoperatoria (%).
- urgencia: 1 si el procedimiento fue urgente o emergente.
- cec: 1 si hubo circulación extracorpórea (CEC).
- cec_min: minutos de CEC (0 si la cirugía fue sin CEC).
- valvular: 1 si hubo cirugía valvular concomitante.
- n_puentes: número de puentes coronarios.
Variables auxiliares (no predictores): anio_2024 y anio_2025 (año de cirugía,
solo para el modelo de imputación), y eurosc_log (EuroSCORE logístico, solo
como comparador orientativo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datos import a_numero, si_no

PREDICTORES = [
    "edad", "sexo_fem", "egfr", "imc", "diabetes", "hta", "fa_preop", "epoc",
    "evp", "ic", "fevi", "sca", "sit_critica", "urgencia", "cec", "cec_min",
    "valvular", "n_puentes",
]
CONTINUOS = ["edad", "egfr", "imc", "fevi", "cec_min", "n_puentes"]
BINARIOS = [p for p in PREDICTORES if p not in CONTINUOS]
AUXILIARES = ["anio_2024", "anio_2025"]

ETIQUETAS = {
    "edad": "Edad (años)", "sexo_fem": "Sexo femenino", "egfr": "eGFR CKD-EPI 2021",
    "imc": "IMC (kg/m²)", "diabetes": "Diabetes", "hta": "Hipertensión arterial",
    "fa_preop": "FA preoperatoria", "epoc": "EPOC", "evp": "Enf. vascular periférica",
    "ic": "Insuficiencia cardíaca", "fevi": "FEVI (%)", "sca": "Síndrome coronario agudo",
    "sit_critica": "Situación crítica preop.", "urgencia": "Cirugía urgente/emergente",
    "cec": "Con CEC", "cec_min": "Tiempo de CEC (min)", "valvular": "Cirugía valvular",
    "n_puentes": "N.º de puentes",
}


def egfr_ckd_epi_2021(cr, edad, femenino):
    """CKD-EPI 2021 sin raza (Inker et al., 2021). NaN si falta el sexo."""
    cr, edad, femenino = (np.asarray(v, dtype=float) for v in (cr, edad, femenino))
    k = np.where(femenino == 1, 0.7, 0.9)
    a = np.where(femenino == 1, -0.241, -0.302)
    f = np.where(femenino == 1, 1.012, 1.0)
    r = cr / k
    val = 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** edad * f
    return np.where(np.isnan(femenino) | np.isnan(cr), np.nan, val)


def derivar(cohorte: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un DataFrame con predictores, auxiliares, desenlaces y estratos."""
    c = cohorte
    X = pd.DataFrame(index=c.index)
    X["edad"] = pd.to_numeric(c["Edad"], errors="coerce")
    X["sexo_fem"] = c["Sexo"].map({"Femenino": 1.0, "Masculino": 0.0})
    X["egfr"] = egfr_ckd_epi_2021(c["cr0"], X["edad"], X["sexo_fem"])
    peso = a_numero(c["Peso"])
    talla = a_numero(c["Altura"])
    talla = np.where(talla < 3, talla * 100, talla)  # registros en metros
    imc = peso / (talla / 100) ** 2
    X["imc"] = np.where((imc >= 13) & (imc <= 60), imc, np.nan)
    for col, fuente in [("diabetes", "Diabetes"), ("hta", "HTA"), ("fa_preop", "FA preop"),
                        ("epoc", "EPOC"), ("evp", "Enfermedad vascular periférica"),
                        ("ic", "Insuficiencia cardíaca"), ("sca", "SCA"),
                        ("sit_critica", "Situación crítica pre-operatoria"),
                        ("cec", "CEC"), ("valvular", "Cirugía valvular")]:
        X[col] = si_no(c[fuente])
    fe = a_numero(c["Fracción de eyección (%)"])
    X["fevi"] = np.where((fe >= 10) & (fe <= 85), fe, np.nan)
    X["urgencia"] = c["Estado del procedimiento"].map(
        {"Electiva": 0.0, "Urgente": 1.0, "Emergente": 1.0})
    cmin = a_numero(c["CEC (mín)"])
    cmin = np.where((cmin >= 10) & (cmin <= 400), cmin, np.nan)
    X["cec_min"] = np.where(X["cec"] == 0, 0.0, cmin)
    npu = a_numero(c["Número de puentes"])
    X["n_puentes"] = np.where((npu >= 0) & (npu <= 6), npu, np.nan)
    anio = pd.to_datetime(c["Fecha de cirugía"]).dt.year
    X["anio_2024"] = (anio == 2024).astype(float)
    X["anio_2025"] = (anio == 2025).astype(float)
    # desenlaces, estratos y comparador
    X["aki_proxy"] = c["aki_proxy"].astype(int)
    X["aki_razon"] = c["aki_razon"].astype(int)
    X["criterio"] = c["criterio"]
    X["anio"] = anio
    X["sexo"] = c["Sexo"]
    X["grupo_quir"] = np.where(X["valvular"] == 1, "CRM + valvular", "CRM aislada")
    X["eurosc_log"] = a_numero(c["Logístico"]) / 100.0
    X["cr0"], X["cr1"] = c["cr0"], c["cr1"]
    X["compra_servicio"] = c["Compra de servicio"]
    X["hoja"], X["fila_excel"] = c["hoja"], c["fila_excel"]
    return X
