# Plan de análisis estadístico (SAP) — versión 1.0

**Proyecto:** Modelo de machine learning entrenado sobre registros clínicos anonimizados de pacientes del Hospital Las Higueras, para predecir AKI post-CABG.
**Autor:** Ivo Herrera Ríos · **Profesora guía:** Camila Riquelme Bahamondes
**Fecha de fijación:** 29-11-2026, antes de ajustar cualquier modelo predictivo o de calcular cualquier métrica de desempeño. La huella SHA-256 de este archivo se registra en `docs/registro_SAP.txt`.
**Documento base:** protocolo Rev. B (Capítulos I–III). Toda diferencia respecto de Rev. B se registra como desviación justificada en §17.

## 1. Fuente de datos

- Archivo `BBDD_Pacientes_Renal_ML_Anonimizada.xlsx`, con las hojas 2023 (319 columnas), 2024 y 2025 (320 columnas). La base se usa tal como fue entregada, sin modificar ni completar celdas.
- Armonización: se inserta la columna «Código Fonasa» (posición 77) en la hoja 2023, y los encabezados repetidos se desambiguan por orden de aparición.
- Las hojas corresponden al año de **ingreso hospitalario**. El período de estudio se define por la **fecha de cirugía**.

## 2. Cohorte analítica (criterios en orden fijo)

1. CRM = «Sí».
2. Edad ≥ 18 años.
3. Fecha de cirugía entre el 01-01-2023 y el 31-12-2025, sin corregir fechas por inferencia.
4. Duplicados: episodios con la misma fecha de nacimiento, sexo y fecha de cirugía.
   - Si son idénticos en creatininas, CEC, clampeo, puentes, peso, talla y cirugía valvular, se conserva el primero.
   - En caso contrario se excluyen todos los registros del grupo (duplicado no resoluble).
5. «Diálisis preop» ≠ «Sí». El campo identifica de forma inequívoca la terapia de reemplazo renal previa, y la definición de AKI no es aplicable en ese caso.
6. Par válido de creatininas: basal y postoperatoria convertibles y mayores que 0. No se imputa el desenlace.

## 3. Desenlaces

- **Principal (`aki_proxy`):** 1 si la creatinina postoperatoria menos la basal es ≥ 0,3 mg/dL, o si la razón postoperatoria/basal es ≥ 1,5; 0 en otro caso.
- **Sensibilidad (`aki_razon`):** razón ≥ 1,5. Es el componente concordante con la clasificación RIFLE del propio registro.
- Se reporta la composición del desenlace: solo criterio absoluto, solo razón, o ambos.

## 4. Momento de predicción

Término de la cirugía. Se excluyen todas las variables posteriores al cierre quirúrgico (creatinina postoperatoria, RIFLE, diálisis postoperatoria, complicaciones, estadía, alta, defunción, transfusiones postoperatorias).

## 5. Criterios de selección a priori de predictores candidatos

Un campo es candidato si cumple todas estas condiciones:

- Está disponible al término de la cirugía.
- Su asociación con AKI asociada a cirugía cardíaca está documentada en la literatura (KDIGO, 2012; Wang & Bellomo, 2017; Thakar et al., 2005).
- Tiene ≤ 20 % de valores faltantes o «Desconocido» en la cohorte.
- No es constante ni un valor por defecto.
- No es administrativo ni identificador.

Esta selección se hace **sin mirar la asociación con el desenlace**.

## 6. Predictores candidatos (18) y presupuesto

| Variable | Definición |
|---|---|
| edad | años |
| sexo_fem | 1 femenino; «Desconocido» → faltante |
| egfr | CKD-EPI 2021 con la creatinina basal (reemplaza a la creatinina basal para evitar duplicar información) |
| imc | peso/talla²; valores fuera de 13–60 → faltante; talla < 3 interpretada en metros |
| diabetes, hta, fa_preop, epoc, evp, ic, sca, sit_critica | Sí=1, No=0, Desconocido → faltante |
| fevi | fracción de eyección preoperatoria (%); 0 o fuera de 10–85 → faltante |
| urgencia | urgente o emergente = 1 |
| cec | circulación extracorpórea sí/no |
| cec_min | minutos de CEC; 0 en cirugía sin CEC; fuera de 10–400 → faltante |
| valvular | cirugía valvular concomitante |
| n_puentes | número de puentes; fuera de 0–6 → faltante |

**Excluidos, con su motivo:**

- Creatinina basal: colineal con eGFR.
- Clampeo: colineal con CEC.
- Duración quirúrgica: colineal con CEC, 9 % faltante y extremos implausibles.
- NYHA, tabaquismo, dislipidemia y ACV: > 20 % desconocido, con estructura por año.
- HbA1c: 85 % sin dato.
- Campos de perfusión intraoperatoria: vacíos o constantes.
- Bloque EuroSCORE: constante o limitado a 2023–2024.
- Procedencia, compra de servicio y perfusionista: administrativos o identificadores.
- Año de cirugía: se usa solo como variable auxiliar de imputación.

**Presupuesto:** Riley et al. (2020) con un C anticipado de 0,70–0,75 admite unos 6–10 parámetros. Para respetar el límite de 10–12 predictores de Rev. B, en todos los modelos se aplica una selección estadística anidada con k ∈ {6, 8, 10, 12}.

## 7. Preprocesamiento (ajustado solo con los datos de entrenamiento de cada pliegue)

1. Imputación iterativa (IterativeImputer, BayesianRidge, 10 iteraciones, semilla fija) sobre los 18 predictores más los indicadores de año 2024 y 2025 (auxiliares), que se eliminan después de imputar. Los binarios imputados se recortan a [0, 1].
2. Estandarización (media 0, desviación estándar 1).
3. Selección estadística: SelectFromModel con regresión logística L1 (C = 0,5) y max_features = k, con k como hiperparámetro.
4. Solo en la regresión logística: opción de splines cúbicos (SplineTransformer, 4 nodos) para las continuas seleccionadas, como hiperparámetro (sí/no).

## 8. Modelos y espacios de búsqueda (presupuesto idéntico: 20 configuraciones aleatorias)

- **RL (regresión logística regularizada):** solver saga; C log-uniforme en [10⁻³, 10]; l1_ratio ∈ {0; 0,25; 0,5; 0,75; 1}; splines ∈ {no, sí}; k.
- **RF (Random Forest):** 500 árboles; max_depth ∈ {3, 5, 8, None}; min_samples_leaf ∈ {5, 10, 20, 40}; max_features ∈ {sqrt; 0,33; 0,5}; k.
- **XGB (XGBoost):** n_estimators ∈ {100, 200, 400, 600}; learning_rate log-uniforme en [0,01; 0,2]; max_depth ∈ {2, 3, 4}; min_child_weight ∈ {1, 5, 10}; subsample y colsample_bytree ∈ {0,6; 0,8; 1,0}; reg_lambda ∈ {1, 5, 10}; gamma ∈ {0, 1}; k.
- Sin ponderación de clases en el análisis principal (van den Goorbergh et al., 2022).
- Búsqueda aleatoria (RandomizedSearchCV) con CV interna estratificada de 5 pliegues y puntuación por log-loss (regla de puntuación propia).

## 9. Validación (decisión 9b)

- Validación cruzada anidada repetida sobre **toda** la cohorte: 5 pliegues externos estratificados × 10 repeticiones (semilla 2026). Las particiones son idénticas para los tres modelos.
- No se reserva un conjunto de prueba aislado (Steyerberg, 2018).
- En cada pliegue externo:
  1. Búsqueda interna.
  2. Predicciones fuera de pliegue internas (cross_val_predict, 5 pliegues) para fijar el umbral y el recalibrador de Platt.
  3. Ajuste del mejor pipeline en el entrenamiento externo.
  4. Predicción del pliegue externo con la probabilidad sin calibrar y con la probabilidad calibrada con Platt.

## 10. Umbral de clasificación

Índice de Youden máximo sobre las predicciones fuera de pliegue internas del entrenamiento externo. Nunca se usa el pliegue de evaluación.

## 11. Métricas

- **Por repetición:** AUC-ROC, AUC-PR, Brier, Brier escalado, intercepto y pendiente de calibración, ICI; en el umbral: sensibilidad, especificidad, VPP, VPN, F1 y exactitud.
- **Estimación principal:** promedio por paciente de las probabilidades fuera de pliegue a través de las 10 repeticiones, con IC 95 % por bootstrap estratificado (2.000 réplicas).
- Se reporta además la media ± DE entre repeticiones.

## 12. Hipótesis (operacionalización de la hipótesis de Rev. B, sin cambiar su sentido)

- Para M ∈ {RF, XGB}: H0_M: AUC_M ≤ AUC_RL; H1_M: AUC_M > AUC_RL.
- Prueba de DeLong pareada unilateral sobre las probabilidades promedio fuera de pliegue. Corrección de Holm para dos comparaciones; α familiar = 0,05.
- La hipótesis de trabajo se considera respaldada si se rechaza al menos una H0_M. Se reporta el IC 95 % bilateral por bootstrap pareado de ΔAUC.
- La no superioridad se interpreta como hallazgo informativo, no como fracaso.

## 13. Calibración

La descalibración es relevante si la pendiente queda fuera de [0,8; 1,2] o si |intercepto| > 0,2 (escala logit). En ese caso, la probabilidad recalibrada con Platt pasa a ser la principal para calibración y DCA de ese modelo. No se usa regresión isotónica, porque requiere más eventos (Niculescu-Mizil & Caruana, 2005).

## 14. Curva de decisión

Beneficio neto entre umbrales del 1 % al 50 %, frente a «tratar a todos» y «no tratar a nadie». El rango de interpretación preespecificado es 5–30 %.

## 15. Selección del modelo para OE5

- Se elige el modelo con mayor AUC fuera de pliegue.
- Si su superioridad frente a la RL no es significativa (Holm), se selecciona la RL por parsimonia y se interpreta además el ensamble de mayor AUC como contraste.
- Modelo final: búsqueda interna sobre la cohorte completa y reajuste en el 100 %.

## 16. Estabilidad, subgrupos, sensibilidad y comparador

- **Estabilidad:** DE entre repeticiones; curvas de aprendizaje (5 × 5 CV, AUC) con hiperparámetros finales.
- **Subgrupos descriptivos:** año, sexo y grupo quirúrgico, con n, eventos y AUC con IC 95 %. Sin pruebas de hipótesis.
- **Sensibilidad (5 repeticiones):**
  - S1: desenlace aki_razon.
  - S2: solo CRM aislada.
  - S3: ponderación de clases (`class_weight` = balanced; `scale_pos_weight` = negativos/positivos), con su efecto en la calibración.
- **EuroSCORE logístico:** comparador orientativo solo en el subconjunto con dato disponible (2023 y parte de 2024). Se compara el AUC frente a las predicciones fuera de pliegue de los modelos en esos mismos casos (DeLong bilateral, descriptivo). Se declara que EuroSCORE fue desarrollado para mortalidad.

## 17. Desviaciones y precisiones respecto de Rev. B

| # | Rev. B | SAP v1.0 | Justificación |
|---|---|---|---|
| D1 | CV anidada en entrenamiento + prueba reservada | CV anidada repetida sobre toda la cohorte | Con unos 120 eventos, una prueba del 25 % deja unos 30 eventos (IC ±0,10 del AUC y potencia < 25 % para ΔAUC = 0,05); la partición desperdicia información (Steyerberg, 2018). Decisión aprobada por el autor |
| D2 | TRR crónica excluida «si es inequívoca» | Exclusión por «Diálisis preop» = Sí | Aplicación del criterio de Rev. B: el campo es explícito |
| D3 | — | Desenlace de sensibilidad aki_razon | El 51 % de los eventos depende solo del criterio absoluto, cuya ventana de 48 h no es verificable |
| D4 | Hipótesis sin H0/H1 formales | H0/H1, DeLong unilateral, Holm | Operacionalización sin cambio de sentido |
| D5 | Variables intraoperatorias de perfusión | Solo variables disponibles y no constantes | Auditoría: campos vacíos o con valor por defecto |
| D6 | Umbral y calibración «según corresponda» | Reglas fijas (§10, §13) | Reducir grados de libertad del investigador |
| D7 | Grid o Random Search «según costo» | Random Search, 20 configuraciones por modelo | Igual presupuesto para todos (Bergstra & Bengio, 2012) |
| D8 | Ley 21.719 en vigencia desde el 1-12-2026 | Postergada por el Congreso (noviembre de 2026) | Actualización normativa |

## 18. Software

Python 3.13; scikit-learn 1.9.1; xgboost 3.4.1; shap 0.54.1; lime 0.2; statsmodels 0.15; pandas 3.0.5; numpy 2.5.3. Semilla global 2026.
