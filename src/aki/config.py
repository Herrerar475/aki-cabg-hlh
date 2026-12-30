"""Configuración central del proyecto AKI post-CABG (Hospital Las Higueras).

Todas las constantes que fijan decisiones del plan de análisis preespecificado
(SAP v1.0, docs/SAP_v1.0.md) se declaran aquí para que los notebooks y scripts
las compartan sin duplicarlas.

Nombres usados:
- RAIZ: carpeta raíz del repositorio.
- SEMILLA: semilla aleatoria global (reproducibilidad).
- RUTA_BASE: ruta del Excel fuente (no versionado; ver README).
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
RUTA_BASE = RAIZ / "data" / "raw" / "BBDD_Pacientes_Renal_ML_Anonimizada.xlsx"
DIR_PROCESADOS = RAIZ / "data" / "processed"
DIR_RESULTADOS = RAIZ / "results"
DIR_TABLAS = DIR_RESULTADOS / "tables"
DIR_FIGURAS = DIR_RESULTADOS / "figures"
DIR_OOF = DIR_RESULTADOS / "oof"
DIR_MODELOS = DIR_RESULTADOS / "models"

SEMILLA = 2026

# Hojas anuales del Excel y período de estudio (fecha de cirugía)
HOJAS = ["2023", "2024", "2025"]
PERIODO = ("2023-01-01", "2025-12-31")

# Validación cruzada anidada repetida (SAP §8)
CV_EXTERNA_PLIEGUES = 5
CV_EXTERNA_REPETICIONES = 10          # análisis principal
CV_EXTERNA_REPETICIONES_SENS = 5      # análisis de sensibilidad
CV_INTERNA_PLIEGUES = 5
N_ITER_BUSQUEDA = 20                  # mismo presupuesto para los tres modelos
METRICA_BUSQUEDA = "neg_log_loss"     # regla de puntuación propia

# Presupuesto de predictores (Riley et al., 2020; SAP §6)
K_PREDICTORES = [6, 8, 10, 12]

# Bootstrap (SAP §11)
N_BOOTSTRAP = 2000
ALFA = 0.05

# Regla de descalibración relevante (SAP §13)
PENDIENTE_ACEPTABLE = (0.8, 1.2)
INTERCEPTO_MAX_ABS = 0.2

# Análisis de curva de decisión (SAP §14)
UMBRALES_DCA = [i / 100 for i in range(1, 51)]
RANGO_DCA_CLINICO = (0.05, 0.30)

# Paleta categórica validada (skill dataviz, slots 1-3, all-pairs PASS)
COLORES = {"RL": "#257de0", "RF": "#f47230", "XGB": "#00b894"}
ESTILOS = {"RL": "-", "RF": "--", "XGB": ":"}
NOMBRES_MODELO = {
    "RL": "Regresión logística regularizada",
    "RF": "Random Forest",
    "XGB": "XGBoost",
}

# Crear carpetas de trabajo si no existen (el repositorio se distribuye sin datos)
for _d in (DIR_PROCESADOS, DIR_TABLAS, DIR_FIGURAS, DIR_OOF, DIR_MODELOS, DIR_RESULTADOS / "logs", RAIZ / "data" / "raw"):
    _d.mkdir(parents=True, exist_ok=True)
