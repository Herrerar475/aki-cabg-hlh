# aki-cabg-hlh

Código reproducible del proyecto de grado del Magíster en Data Science de la Universidad San Sebastián:
*Modelo de machine learning entrenado sobre registros clínicos anonimizados de pacientes del Hospital Las Higueras, para predecir AKI post-CABG.*

Autor: Ivo Herrera Ríos. Profesora guía: Camila Riquelme Bahamondes.

> Este repositorio no contiene datos de pacientes. Incluye solo código, documentación y resultados agregados.
> Es un trabajo académico de validación interna y no debe usarse para decisiones clínicas.

## Qué hace

1. Armoniza las tres hojas anuales de la base fuente y audita la calidad del registro.
2. Construye la cohorte analítica con reglas preespecificadas: 955 episodios y 122 eventos `aki_proxy`.
3. Compara regresión logística regularizada (RL), Random Forest (RF) y XGBoost (XGB) con validación cruzada anidada repetida (5 pliegues por 10 repeticiones).
4. Evalúa discriminación, calibración, curva de decisión, subgrupos y sensibilidad, y contrasta la hipótesis con DeLong y Holm.
5. Explica los modelos con SHAP y LIME.
6. Agrega análisis post hoc: casos completos, línea base solo con eGFR y comparación de interpretabilidad.

## Resultados principales

| Modelo | AUC-ROC (IC 95 %) | Pendiente de calibración | ICI |
|---|---|---|---|
| Regresión logística regularizada | 0,668 (0,611 a 0,722) | 0,947 | 0,014 |
| Random Forest | 0,658 (0,602 a 0,712) | 1,005 | 0,012 |
| XGBoost | 0,651 (0,594 a 0,705) | 0,939 | 0,018 |
| Solo eGFR (post hoc) | 0,643 (0,582 a 0,700) | 0,974 | 0,008 |

Ningún ensamble superó a la regresión logística, y el aporte de los demás predictores frente al eGFR no quedó demostrado.

## Estructura

```
src/aki/               módulos: config, datos, cohorte, variables, modelos, validacion, metricas,
                       evaluacion, figuras, explicabilidad y huellas
scripts/               ejecutar_cv.py (validación cruzada anidada con caché verificada por huellas),
                       ejecutar_s4.py (casos completos), ejecutar_egfr.py (línea base solo con eGFR),
                       construir_notebooks.py y fuentes nb_*.py
notebooks/             01 auditoría y cohorte, 02 descriptivo, 03 preprocesamiento y fuga,
                       04 modelamiento, 05 evaluación, 06 explicabilidad, 07 análisis complementarios
notebooks/html/        los mismos notebooks exportados a HTML
docs/                  plan de análisis estadístico (SAP v1.0) y registro de su fijación
results/tables/        tablas agregadas en CSV
results/figures/       figuras en PNG (300 dpi)
results/manifest.json  huellas SHA-256 y tiempos de cada análisis
results/logs/          registro de ejecución
data/raw/              carpeta vacía para la base fuente (no se distribuye)
```

## Nombres usados

| Nombre | Significado |
|---|---|
| `aki_proxy` | 1 si la creatinina postoperatoria menos la basal es ≥ 0,3 mg/dL o si su razón es ≥ 1,5 |
| `aki_razon` | 1 si la razón es ≥ 1,5 (análisis de sensibilidad) |
| `cr0`, `cr1` | creatinina basal y postoperatoria (mg/dL) |
| `egfr` | filtrado glomerular estimado CKD-EPI 2021 |
| OOF | predicción fuera de pliegue (*out-of-fold*) |
| `k` | número de predictores que retiene la selección L1 anidada (`seleccionar__max_features`) |
| `modelo__max_features` | en Random Forest, fracción de los predictores retenidos que se sortea en cada división |
| huella | resumen SHA-256 de un archivo o arreglo. Si cambia, el resultado guardado no se reutiliza |
| AP | precisión promedio, estimación del área bajo la curva precisión-recall |
| CRM | cirugía de revascularización miocárdica (CABG) |
| CEC | circulación extracorpórea |

## Cómo reproducir

Se necesita acceso autorizado a la base del Hospital Las Higueras. Sin ella se puede revisar el código, los notebooks ejecutados y los resultados agregados.

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.13
pip install -r requirements.txt
# 1) copiar la base a data/raw/ (ver data/raw/LEEME.txt)
# 2) validación cruzada: principal, modelos finales, curvas y sensibilidades S1 a S3 (cerca de 2 h con 2 núcleos)
python scripts/ejecutar_cv.py --analisis todos
python scripts/ejecutar_s4.py          # post hoc: casos completos
python scripts/ejecutar_egfr.py        # post hoc: línea base solo con eGFR
# 3) generar y ejecutar los notebooks en orden
python scripts/construir_notebooks.py nb_01_02 nb_03 nb_04_06 nb_07
cd notebooks
for nb in 01_auditoria_y_cohorte 02_descriptivo 03_preprocesamiento_y_fuga 04_modelamiento_cv_anidada 05_evaluacion 06_explicabilidad 07_analisis_complementarios; do
  jupyter nbconvert --to notebook --execute --inplace $nb.ipynb || exit 1
done
```

La semilla global es 2026 (`src/aki/config.py`). Un resultado guardado se reutiliza solo si coinciden sus huellas, y `--forzar` recalcula todo.

## Privacidad

- La base fuente no se distribuye. Se recibió sin nombre ni RUT de los pacientes y se trata como base desidentificada.
- No se publican las predicciones por episodio (`results/oof`), los modelos serializados (`results/models`) ni el listado de conciliación para el custodio.
- En los notebooks se omitieron las salidas que muestran registros individuales. Cada una lleva una nota en su lugar.
- `.gitignore` bloquea la base, los datos derivados y esos archivos.

## Trazabilidad

`docs/SAP_v1.0.md` conserva su texto original, porque modificarlo invalidaría la huella SHA-256 registrada en `docs/registro_SAP.txt` y en `results/manifest.json`. En ese plan, "Rev. B" se refiere al protocolo aprobado del proyecto.

`results/logs/ejecucion.log` es el registro de cómputo. En esta copia solo se cambió el rótulo de las dos líneas separadoras (`===`), que usaban un número interno de versión. Las fechas y las líneas de cómputo son las originales.
