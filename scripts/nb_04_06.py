"""Fuente de los notebooks 04, 05 y 06."""

CAB = """import sys, warnings, json
from pathlib import Path
RAIZ = Path.cwd().parent
sys.path.insert(0, str(RAIZ / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from aki.config import DIR_TABLAS, DIR_PROCESADOS, DIR_OOF, DIR_MODELOS, NOMBRES_MODELO, COLORES
from aki.variables import PREDICTORES, AUXILIARES, ETIQUETAS
from aki import figuras as F
D = pd.read_pickle(DIR_PROCESADOS / "analitica.pkl")"""

NB04 = [
("md", """# 04. Modelamiento con validación cruzada anidada repetida (OE3)

**Objetivo.** Comparar la regresión logística regularizada (RL), Random Forest (RF) y XGBoost (XGB) con particiones idénticas, búsqueda de hiperparámetros anidada y el mismo presupuesto de búsqueda (SAP §8–§9).

**Cómputo.** La validación es intensiva (50 particiones externas × 20 configuraciones × 5 pliegues internos por modelo). Se ejecuta con `scripts/ejecutar_cv.py`, que guarda las predicciones fuera de pliegue en `results/oof/` y registra en `results/manifest.json` las huellas SHA-256 del Excel, del SAP, del código, de las etiquetas, de los predictores y de las particiones. Este notebook lee esa caché solo si todas las huellas coinciden (sección 0); con `RECALCULAR = True` ejecuta el script completo (principal, modelos finales, curvas y sensibilidades S1–S3), que reutiliza únicamente los análisis con huellas coincidentes. Los tiempos observados se leen del manifiesto.

**Nombres:**
- **OOF** (*out-of-fold*): predicción de un episodio hecha por un modelo que no lo vio en su entrenamiento.
- **k:** número máximo de predictores retenidos.
- **log-loss:** pérdida logarítmica, la regla de puntuación de la búsqueda interna."""),
("code", CAB + """
import subprocess
RECALCULAR = False
if RECALCULAR:
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "ejecutar_cv.py"), "--analisis", "todos"], check=True)
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "ejecutar_s4.py")], check=True)
sys.path.insert(0, str(RAIZ / "scripts"))
from ejecutar_cv import datos_analisis, CONFIG
from aki.huellas import verificar_oof, leer_manifiesto
from aki.cohorte import construir_cohorte
from aki.datos import cargar_base
from aki.variables import derivar
DD = derivar(construir_cohorte(cargar_base())[0]).reset_index(drop=True)
controles = []
for an in CONFIG:
    _, Xa, ya = datos_analisis(DD, an)
    for m in ["RL", "RF", "XGB"]:
        c = verificar_oof(an, m, pd.read_csv(DIR_OOF / f"{an}_{m}.csv.gz"), ya, Xa)
        controles.append({"análisis": an, "modelo": m, **{k: "✓" if v else "✗" for k, v in c.items()}})
from ejecutar_s4 import datos_s4, ANALISIS as A4
from aki.huellas import sha_archivo
if (DIR_OOF / f"{A4}_RL.csv.gz").exists():
    _, X4, y4 = datos_s4(DD)
    s4_sha = sha_archivo(RAIZ / "scripts" / "ejecutar_s4.py")
    for m in ["RL", "RF", "XGB"]:
        c = verificar_oof(A4, m, pd.read_csv(DIR_OOF / f"{A4}_{m}.csv.gz"), y4, X4)
        c["script_sha256"] = leer_manifiesto()["analisis"][f"{A4}/{m}"].get("script_sha256") == s4_sha
        controles.append({"análisis": A4 + " (post hoc)", "modelo": m, **{k: "✓" if v else "✗" for k, v in c.items()}})
man = leer_manifiesto()["analisis"]
tiempos = pd.DataFrame([{"análisis/modelo": k, "inicio": v.get("inicio"), "duración (min)": round(v.get("duracion_s", float("nan")) / 60, 1)}
                        for k, v in man.items() if "duracion_s" in v])
display(pd.DataFrame(controles)); display(tiempos)
print("Tiempo observado: principal", round(sum(v["duracion_s"] for k, v in man.items() if k.startswith("principal/")) / 60, 1), "min;",
      "sensibilidades S1–S3", round(sum(v["duracion_s"] for k, v in man.items() if k[:2] in ("s1", "s2", "s3")) / 60, 1), "min;",
      "S4 (post hoc)", round(sum(v["duracion_s"] for k, v in man.items() if k.startswith("s4")) / 60, 1), "min (2 núcleos)")
meta = {m: pd.read_csv(DIR_OOF / f"principal_{m}_meta.csv") for m in ["RL", "RF", "XGB"]}
oof = {m: pd.read_csv(DIR_OOF / f"principal_{m}.csv.gz") for m in ["RL", "RF", "XGB"]}
for m in oof:
    print(m, "particiones externas:", len(meta[m]), "| predicciones OOF:", len(oof[m]), "| episodios:", oof[m].indice_cohorte.nunique())"""),
("md", "## 1. Las particiones externas son idénticas para los tres modelos"),
("code", """claves = {m: oof[m].sort_values(["rep", "pliegue", "indice_cohorte"])[["rep", "pliegue", "indice_cohorte"]].to_numpy() for m in oof}
print("RL = RF:", (claves["RL"] == claves["RF"]).all(), "| RL = XGB:", (claves["RL"] == claves["XGB"]).all())"""),
("md", "## 2. Hiperparámetros elegidos en el ciclo interno"),
("code", """res = []
for m, d in meta.items():
    p = d["params"].map(json.loads)
    k = p.map(lambda x: x["seleccionar__max_features"])
    fila = {"modelo": m, "log-loss interna (media)": round(d["logloss_interna"].mean(), 4),
            "k elegido (moda)": int(k.mode()[0]), "k: frecuencias": k.value_counts().sort_index().to_dict()}
    if m == "RL":
        spl = p.map(lambda x: x["spline__spl"] != "passthrough")
        fila["splines elegidos (% particiones)"] = round(100 * spl.mean(), 1)
        # columnas de diseño antes de la penalización: 6 por continua con spline (4 nodos, grado 3), 1 por binaria
        sel_ = d["seleccionadas"].str.split("|")
        cols = [sum(6 if v in ["edad", "egfr", "imc", "fevi", "cec_min", "n_puentes"] else 1 for v in s_) for s_ in sel_]
        cols_spl = np.array(cols)[spl.to_numpy()]
        pd.DataFrame({"particiones_con_splines": [int(spl.sum())], "columnas_min": [int(cols_spl.min()) if len(cols_spl) else None],
                      "columnas_max": [int(cols_spl.max()) if len(cols_spl) else None],
                      "k_con_splines": [", ".join(map(str, sorted(k[spl].tolist())))]}).to_csv(DIR_TABLAS / "04_splines_columnas.csv", index=False)
        print("RL con splines:", int(spl.sum()), "particiones; columnas de diseño:", sorted(cols_spl.tolist()), "con k =", sorted(k[spl].tolist()))
        fila["l1_ratio (moda)"] = p.map(lambda x: x["modelo__l1_ratio"]).mode()[0]
        fila["C (mediana)"] = round(p.map(lambda x: x["modelo__C"]).median(), 4)
    if m == "RF":
        fila["modelo__max_features (frecuencias)"] = p.map(lambda x: str(x["modelo__max_features"])).value_counts().to_dict()
        fila["max_depth 3 o 5 (particiones)"] = int(p.map(lambda x: x["modelo__max_depth"] in (3, 5)).sum())
    if m == "XGB":
        fila["max_depth 2 o 3 (particiones)"] = int(p.map(lambda x: x["modelo__max_depth"] in (2, 3)).sum())
        fila["learning_rate (mediana)"] = round(p.map(lambda x: x["modelo__learning_rate"]).median(), 4)
        fila["100-200 árboles (particiones)"] = int(p.map(lambda x: x["modelo__n_estimators"] in (100, 200)).sum())
    res.append(fila)
hip = pd.DataFrame(res); hip.to_csv(DIR_TABLAS / "04_hiperparametros_resumen.csv", index=False); hip"""),
("md", """## 3. Frecuencia de retención de cada predictor
Porcentaje de las 50 particiones externas en que el paso `seleccionar` retuvo cada predictor. `SelectFromModel` con umbral −∞ retiene las k posiciones de mayor |coeficiente| L1 (k = `seleccionar__max_features`), de modo que una variable retenida puede tener coeficiente L1 igual a cero; por eso la métrica se denomina **frecuencia de retención**. En Random Forest, `modelo__max_features` es otro hiperparámetro: la fracción de los predictores retenidos que se sortea en cada división del árbol."""),
("code", """freq = pd.DataFrame({m: pd.Series("|".join(d["seleccionadas"]).split("|")).value_counts() / len(d) * 100 for m, d in meta.items()}).reindex(PREDICTORES).fillna(0).round(1)
freq.index = [ETIQUETAS[v] for v in freq.index]
freq = freq.sort_values("RL", ascending=False)
freq.to_csv(DIR_TABLAS / "04_frecuencia_seleccion.csv")
fig, ax = plt.subplots(figsize=(5.4, 6.0))
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#f5f9ff", "#84b9f3", "#1757ac"])
im = ax.imshow(freq.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels([NOMBRES_MODELO[m] for m in freq.columns], fontsize=8)
ax.set_yticks(range(len(freq))); ax.set_yticklabels(freq.index, fontsize=8); ax.grid(False)
for i in range(freq.shape[0]):
    for j in range(3):
        v = freq.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 60 else "#191919")
cb = fig.colorbar(im, ax=ax, fraction=0.05); cb.set_label("% de particiones externas")
_ = F.guardar(fig, "fig_frecuencia_seleccion")
freq"""),
("md", "## 4. Modelos finales (búsqueda sobre la cohorte completa, SAP §15)"),
("code", """fin = json.loads((DIR_TABLAS / "modelos_finales.json").read_text())
tab = pd.DataFrame([{"modelo": m, "predictores seleccionados": ", ".join(ETIQUETAS[v] for v in r["seleccionadas"]),
                     "umbral de Youden (OOF interna)": round(r["umbral_youden"], 3),
                     "hiperparámetros": "; ".join(f"{k.split('__')[1]}={round(v, 4) if isinstance(v, float) else v}" for k, v in r["params"].items())}
                    for m, r in fin.items()])
tab.to_csv(DIR_TABLAS / "04_modelos_finales.csv", index=False); tab"""),
("md", """## 5. Especificación completa de la regresión logística final (TRIPOD+AI, ítem 22)
El pipeline final aplica imputación iterativa, recorte de binarios, estandarización (media y DE del entrenamiento), retención de 8 predictores y regresión logística sin splines. Para un episodio con datos completos, la probabilidad es 1 / (1 + exp(−η)), con η = β0 + Σ βj·(xj − media_j)/DE_j. La tabla entrega β por unidad estandarizada y por unidad original. Los modelos de ensamble se entregan como objetos serializados en el entorno autorizado."""),
("code", """import joblib
mf = joblib.load(DIR_MODELOS / "final_RL.joblib")["modelo"]
sel = list(mf.named_steps["seleccionar"].get_feature_names_out())
esc = mf.named_steps["escalar"]; nombres_esc = list(esc.feature_names_in_)
lr = mf.named_steps["modelo"]
assert mf.named_steps["spline"].transformers[0][1] == "passthrough", "el modelo final usa splines: los coeficientes no son lineales"
cols_lr = list(mf[:-1].transform(D[PREDICTORES + AUXILIARES].iloc[:2]).columns)
coef = pd.Series(lr.coef_[0], index=cols_lr)
filas = [{"término": "Intercepto (β0, escala estandarizada)", "β estandarizado": float(lr.intercept_[0]), "media": None, "DE": None, "β por unidad original": None}]
b0_orig = float(lr.intercept_[0])
for v in sel:
    j = nombres_esc.index(v); mu, de = float(esc.mean_[j]), float(esc.scale_[j])
    filas.append({"término": ETIQUETAS[v], "β estandarizado": float(coef[v]), "media": mu, "DE": de, "β por unidad original": float(coef[v]) / de})
    b0_orig -= float(coef[v]) * mu / de
filas.append({"término": "Intercepto en unidades originales", "β estandarizado": None, "media": None, "DE": None, "β por unidad original": b0_orig})
coefs = pd.DataFrame(filas); coefs.to_csv(DIR_TABLAS / "04_coeficientes_RL_final.csv", index=False)
coefs.round(5)"""),
]

NB05 = [
("md", """# 05. Evaluación: discriminación, calibración, utilidad, estabilidad y sensibilidad (OE4)

**Objetivo.** Evaluar los tres modelos sobre las predicciones fuera de pliegue (OOF), contrastar la hipótesis y aplicar las reglas preespecificadas de calibración, umbral y curva de decisión (SAP §10–§16).

**Nombres:**
- **AUC / AUPRC:** áreas bajo las curvas ROC y precisión-recall.
- **Brier esc.:** Brier escalado.
- **CITL:** calibración en el total (intercepto).
- **ICI:** índice integrado de calibración.
- **DCA:** análisis de curva de decisión.
- **VPP / VPN:** valores predictivos positivo y negativo.
- **IC:** intervalo de confianza del 95 % por *bootstrap* estratificado (2.000 réplicas)."""),
("code", CAB + """
from aki.evaluacion import (evaluar, subgrupos, MODELOS, umbral_por_pliegue, umbral_agregado_ilustrativo,
                            ap_convenciones, ganancia_dca, rangos_positivos)
from aki.metricas import delong, resumen, bootstrap, ic as ic_boot
from aki.config import ALFA
E = evaluar("principal")
y = E["y"]
idx = E["prom"]["RL"].index
Dp = D.loc[idx]
print("Episodios:", len(y), "| eventos:", int(y.sum()))"""),
("md", "## 1. Calibración de las probabilidades sin recalibrar y decisión preespecificada"),
("code", """cal = pd.DataFrame(E["cal"]).T.assign(probabilidad_principal=pd.Series(E["col_ppal"]))
cal.to_csv(DIR_TABLAS / "05_decision_calibracion.csv"); cal"""),
("md", "## 2. Desempeño principal (probabilidades OOF promediadas en 10 repeticiones)"),
("code", """filas = []
for m in MODELOS:
    r, ic = E["puntual"].loc[m], E["ics"][m]
    f = lambda k, d=3: f"{r[k]:.{d}f} ({ic[k + '_IC'][0]:.{d}f}–{ic[k + '_IC'][1]:.{d}f})"
    filas.append({"Modelo": NOMBRES_MODELO[m], "Probabilidad": "Platt" if E["col_ppal"][m] == "p_platt" else "sin recalibrar",
                  "AUC-ROC": f("AUC"), "AP": f("AUPRC"), "Brier": f("Brier"), "Brier esc.": f("Brier_esc"),
                  "CITL": round(r["CITL"], 3), "Pendiente": round(r["pendiente"], 3), "ICI": round(r["ICI"], 3),
                  "Umbral": round(r["umbral"], 3), "Sensibilidad": f("sensibilidad"), "Especificidad": f("especificidad"),
                  "VPP": f("VPP"), "VPN": f("VPN"), "F1": f("F1"),
                  "VP/FP/VN/FN": f"{int(r['VP'])}/{int(r['FP'])}/{int(r['VN'])}/{int(r['FN'])}"})
tab = pd.DataFrame(filas); tab.to_csv(DIR_TABLAS / "05_metricas_principal.csv", index=False); tab.T"""),
("md", """## 2b. Precisión promedio (AP) y convención del área PR
`average_precision_score` (sklearn) calcula la precisión promedio como suma escalonada; la integración trapezoidal de la curva PR da un valor algo menor. Las tablas reportan AP."""),
("code", """apc = pd.DataFrame({NOMBRES_MODELO[m]: ap_convenciones(y, E["prom"][m]["p"]) for m in MODELOS}).T
apc.to_csv(DIR_TABLAS / "05_ap_convenciones.csv"); apc.round(4)"""),
("md", """## 2c. Desempeño con el umbral de Youden de cada pliegue (estimación validada)
Cada predicción fuera de pliegue se clasifica con el umbral fijado en el ciclo interno de su propio pliegue (SAP §10); se resume la matriz de confusión de cada repetición (media y rango de 10). Como ilustración se agrega una regla de umbral único (mediana global de umbrales aplicada a la OOF promediada), que usa umbrales de pliegues cuyo entrenamiento pudo incluir al episodio evaluado y por eso no se informa en la tesis."""),
("code", """upl = pd.DataFrame({m: umbral_por_pliegue(E["oof"][m]) for m in MODELOS}).T
upl.to_csv(DIR_TABLAS / "05_umbral_por_pliegue.csv")
ilus = pd.DataFrame({m: umbral_agregado_ilustrativo(E["prom"][m], E["oof"][m]) for m in MODELOS}).T
ilus.to_csv(DIR_TABLAS / "05_umbral_agregado_ilustrativo.csv")
display(upl.round(3)); ilus"""),
("md", "## 3. Estabilidad entre repeticiones (media ± DE de las 10 repeticiones; umbral propio de cada pliegue)"),
("code", """E["estabilidad"].to_csv(DIR_TABLAS / "05_estabilidad.csv")
# dos estimaciones de la pendiente: OOF promediada (SAP §11, estimación principal) y media por repetición
pend = pd.DataFrame({"pendiente OOF promediada": {m: E["cal"][m]["pendiente"] for m in MODELOS},
                     "pendiente media por repetición": {m: E["estab_reps"][m]["pendiente"].mean() for m in MODELOS},
                     "episodios con p > 0,35": {m: int((E["prom"][m]["p"] > 0.35).sum()) for m in MODELOS}})
pend.to_csv(DIR_TABLAS / "05_pendientes.csv")
display(E["estabilidad"]); pend.round(3)"""),
("md", "## 4. Contraste de la hipótesis (DeLong pareado unilateral, Holm)"),
("code", """h = E["hipotesis"].copy()
h.to_csv(DIR_TABLAS / "05_hipotesis.csv", index=False)
h"""),
("md", "## 5. Curvas ROC, calibración y curva de decisión"),
("code", """praw = {m: E["prom"][m]["p"].to_numpy() for m in MODELOS}
aucs = {m: E["puntual"].loc[m, "AUC"] for m in MODELOS}
F.roc(y, praw, {m: resumen(y, praw[m])["AUC"] for m in MODELOS})
F.calibracion(y, E["probs"], nombre="fig_calibracion")
F.calibracion(y, praw, nombre="fig_calibracion_sin_recalibrar")
F.dca(E["dca"])
dca = E["dca"].pivot(index="umbral", columns="modelo", values="bn_modelo").join(E["dca"].groupby("umbral")[["bn_todos"]].first())
dca.loc[[0.05, 0.10, 0.15, 0.20, 0.25, 0.30]].round(4).to_csv(DIR_TABLAS / "05_dca_umbrales.csv")
display(dca.loc[[0.05, 0.10, 0.15, 0.20, 0.25, 0.30]].round(4))"""),
("md", """## 5b. Ganancia de beneficio neto frente a la mejor estrategia de referencia
Ganancia = beneficio neto del modelo − máx(«tratar a todos», «no tratar a nadie»), en la cuadrícula preespecificada de 5–30 % (pasos de 1 %). El IC 95 % proviene de 2.000 réplicas bootstrap estratificadas de las predicciones fuera de pliegue **fijas**: es condicional a esas predicciones y no reproduce el reajuste, la selección ni la búsqueda."""),
("code", """gd = ganancia_dca(y, E["probs"])
gd.to_csv(DIR_TABLAS / "05_dca_ganancia.csv", index=False)
rng_ = rangos_positivos(gd)
pd.Series({m: "; ".join(f"{a:.0%}–{b:.0%}" for a, b in t) for m, t in rng_.items()}).to_csv(DIR_TABLAS / "05_dca_rangos.csv", header=["umbrales con ganancia > 0"])
print({m: [(round(a, 2), round(b, 2)) for a, b in t] for m, t in rng_.items()})
gd[gd.umbral.isin([0.10, 0.15, 0.20, 0.25, 0.30])].round(4)"""),
("md", "## 6. Subgrupos (descriptivo, sin pruebas de hipótesis)"),
("code", """sg = pd.concat([
    subgrupos(y, E["probs"], ("Año " + Dp["anio"].astype(str)).reset_index(drop=True)),
    subgrupos(y, E["probs"], Dp["sexo"].replace({"Desconocido": np.nan}).reset_index(drop=True)),
    subgrupos(y, E["probs"], Dp["grupo_quir"].reset_index(drop=True)),
])
sg.to_csv(DIR_TABLAS / "05_subgrupos.csv", index=False)
_ = F.bosque(sg)
sg.round(3)"""),
("md", """## 7. Curvas de aprendizaje (hiperparámetros finales, 5 × 5 CV)
Submuestras estratificadas por año de cirugía × desenlace: todos los tamaños contienen cirugías de 2023, 2024 y 2025 en proporciones similares (columnas `pct_2023` y `pct_2025`). Los hiperparámetros son los del modelo final, elegidos en la cohorte completa; la curva describe el efecto del tamaño con hiperparámetros fijos."""),
("code", """ca = pd.read_csv(DIR_TABLAS / "curvas_aprendizaje.csv")
F.curvas_aprendizaje(ca); ca.round(3)"""),
("md", """## 8. Análisis de sensibilidad (5 repeticiones)
- **S1:** desenlace aki_razon (razón ≥ 1,5).
- **S2:** CRM sin cirugía valvular registrada («Cirugía valvular» = No; dos episodios registran procedimiento aórtico y uno defecto septal, notebook 01 §7c).
- **S3:** ponderación de clases.
- **S4 (post hoc):** casos completos, es decir, episodios sin faltantes en los 18 predictores; no estaba en el SAP v1.0 y se agregó después de conocer los resultados principales, a solicitud del autor."""),
("code", """sens = []
for an, etq in [("principal", "Principal (aki_proxy, cohorte completa, 10 rep.)"), ("s1_razon", "S1: aki_razon"),
                ("s2_aislada", "S2: CRM sin valvular registrada"), ("s3_ponderado", "S3: ponderación de clases"),
                ("s4_casos_completos", "S4: casos completos (post hoc)")]:
    if not (DIR_OOF / f"{an}_RL.csv.gz").exists():
        print("falta", an); continue
    Es = E if an == "principal" else evaluar(an, n_boot=1000)
    # AUC e IC sobre la probabilidad sin recalibrar (discriminación), con bootstrap propio
    reps_s = bootstrap(Es["y"], {m: Es["prom"][m]["p"].to_numpy() for m in MODELOS}, n=2000, semilla=2026)
    for m in MODELOS:
        pr = Es["prom"][m]["p"].to_numpy(); r = resumen(Es["y"], pr)
        lo, hi = ic_boot(reps_s[reps_s.modelo == m]["AUC"])
        hrow = Es["hipotesis"].set_index("comparacion")
        sens.append({"Análisis": etq, "n": r["n"], "eventos": r["eventos"], "Modelo": m,
                     "AUC (IC 95 %)": f"{r['AUC']:.3f} ({lo:.3f}–{hi:.3f})",
                     "Brier": round(r["Brier"], 4), "Pendiente (sin recalibrar)": round(r["pendiente"], 3),
                     "CITL (sin recalibrar)": round(r["CITL"], 3), "p media predicha": round(r["p_media"], 3),
                     "p Holm vs RL": None if m == "RL" else round(hrow.loc[f"{m} vs RL", "p_Holm"], 3)})
sens = pd.DataFrame(sens); sens.to_csv(DIR_TABLAS / "05_sensibilidad.csv", index=False)
# principal restringido a las mismas 5 primeras repeticiones que S1–S3 (comparación con igual número de repeticiones)
p5 = {}
for m in MODELOS:
    o5 = E["oof"][m][E["oof"][m].rep < 5]
    pm5 = o5.groupby("indice_cohorte").agg(y=("y", "first"), p=("p", "mean"))
    p5[m] = resumen(pm5["y"], pm5["p"])["AUC"]
pd.Series(p5, name="AUC principal (5 primeras repeticiones)").to_csv(DIR_TABLAS / "05_principal_5rep.csv")
# principal (con imputación, 10 rep.) evaluado solo en los episodios que S4 incluye: separa el efecto de la muestra del de la imputación
if (DIR_OOF / "s4_casos_completos_RL.csv.gz").exists():
    idx_cc = pd.read_csv(DIR_OOF / "s4_casos_completos_RL.csv.gz")["indice_cohorte"].unique()
    pc = {}
    for m in MODELOS:
        pm = E["prom"][m].loc[idx_cc]
        pc[m] = resumen(pm["y"], pm["p"])["AUC"]
    pd.Series(pc, name="AUC principal evaluado en los casos completos").to_csv(DIR_TABLAS / "05_principal_en_completos.csv")
    print("Principal evaluado en los", len(idx_cc), "casos completos:", {k: round(v, 3) for k, v in pc.items()})
display(sens); pd.Series(p5).round(3)"""),
("md", """## 9. Comparador orientativo: EuroSCORE logístico
Se usa el campo «Logístico» (EuroSCORE logístico; Roques et al., 2003), no el «Aditivo» ni EuroSCORE II, cuyos insumos son constantes en esta base. Solo en los episodios con el dato disponible (2023 y parte de 2024). EuroSCORE estima mortalidad operatoria, no AKI; la prueba de DeLong bilateral es un contraste descriptivo."""),
("code", """mask = Dp["eurosc_log"].notna().to_numpy()
ye, eu = y[mask], Dp["eurosc_log"].to_numpy()[mask]
filas = [{"Comparador": "EuroSCORE logístico", "n": int(mask.sum()), "eventos": int(ye.sum()), "AUC": resumen(ye, eu)["AUC"], "p bilateral vs EuroSCORE": None}]
for m in MODELOS:
    t = delong(ye, praw[m][mask], eu)
    filas.append({"Comparador": NOMBRES_MODELO[m], "n": int(mask.sum()), "eventos": int(ye.sum()), "AUC": t["AUC_a"], "p bilateral vs EuroSCORE": t["p_bilateral"]})
eus = pd.DataFrame(filas); eus.to_csv(DIR_TABLAS / "05_euroscore.csv", index=False); eus.round(3)"""),
]

NB06 = [
("md", """# 06. Explicabilidad: SHAP, LIME y prototipo de reporte (OE5)

**Objetivo.** Aplicar la regla preespecificada de selección del modelo a interpretar (SAP §15), describir la importancia global y local con SHAP, contrastar con LIME y su estabilidad, y generar el prototipo de reporte explicable.

**Nombres:**
- **SHAP:** contribución de cada predictor a la probabilidad de un episodio, en puntos de probabilidad respecto del valor base.
- **Valor base:** predicción media sobre el conjunto de fondo.
- **LIME:** aproximación lineal local.
- **Jaccard:** proporción de coincidencia entre los conjuntos de cinco variables principales de dos ejecuciones."""),
("code", CAB + """
import joblib
from aki.explicabilidad import valores_shap, importancia, lime_estabilidad, etiqueta, matrices
from aki.evaluacion import promedio_por_paciente, cargar_oof
X = D[PREDICTORES + AUXILIARES]
hip = pd.read_csv(DIR_TABLAS / "05_hipotesis.csv")
cal = pd.read_csv(DIR_TABLAS / "05_decision_calibracion.csv", index_col=0)
aucs = {m: float(pd.read_csv(DIR_TABLAS / "05_metricas_principal.csv").set_index("Modelo").loc[NOMBRES_MODELO[m], "AUC-ROC"].split(" ")[0]) for m in ["RL", "RF", "XGB"]}
mejor = max(aucs, key=aucs.get)
significativo = bool(hip.loc[hip.comparacion == f"{mejor} vs RL", "rechaza_H0"].any()) if mejor != "RL" else False
seleccionado = mejor if (mejor == "RL" or significativo) else "RL"
contraste = max([m for m in ["RF", "XGB"]], key=aucs.get)
print("AUC:", aucs, "| mayor AUC:", mejor, "| superioridad significativa:", significativo)
print("Modelo seleccionado para OE5:", seleccionado, "| contraste:", contraste)
json.dump({"aucs": aucs, "mayor_auc": mejor, "significativo": significativo, "seleccionado": seleccionado, "contraste": contraste},
          open(DIR_TABLAS / "06_seleccion.json", "w"), indent=2)"""),
("md", "## 1. Valores SHAP de los tres modelos finales"),
("code", """fin = {m: joblib.load(DIR_MODELOS / f"final_{m}.joblib") for m in ["RL", "RF", "XGB"]}
SH = {}
for m in ["RL", "RF", "XGB"]:
    sv, base, Z, U = valores_shap(m, fin[m]["modelo"], X)
    SH[m] = dict(sv=sv, base=base, Z=Z, U=U, fondo=valores_shap.fondo_efectivo)
    print(m, "valor base:", round(base, 4), "| fondo efectivo:", valores_shap.fondo_efectivo, "episodios | predictores:", list(sv.columns))
pd.Series({m: SH[m]["fondo"] for m in SH}, name="fondo efectivo (episodios)").to_csv(DIR_TABLAS / "06_shap_fondo.csv")
imp = pd.DataFrame({m: importancia(SH[m]["sv"]) for m in SH}).fillna(0)
imp = imp.loc[imp.max(axis=1).sort_values(ascending=False).index]
imp.index = [etiqueta(v) for v in imp.index]
imp.round(4).to_csv(DIR_TABLAS / "06_shap_importancia.csv"); imp.round(4)"""),
("code", """fig, ax = plt.subplots(figsize=(6.4, 0.34 * len(imp) + 1.0))
yy = np.arange(len(imp)); h = 0.26
for j, m in enumerate(["RL", "RF", "XGB"]):
    ax.barh(yy + (j - 1) * h, imp[m].values * 100, height=h, color=COLORES[m], label=NOMBRES_MODELO[m], edgecolor="white", linewidth=0.5)
ax.set_yticks(yy); ax.set_yticklabels(imp.index, fontsize=8.5); ax.invert_yaxis()
ax.set_xlabel("Media de |SHAP| (puntos porcentuales de probabilidad)"); ax.grid(axis="y", visible=False)
ax.legend(fontsize=8, loc="lower right")
_ = F.guardar(fig, "fig_shap_importancia")"""),
("md", "## 2. Resumen SHAP del modelo seleccionado y del contraste"),
("code", """import shap
for m, nombre in [(seleccionado, "fig_shap_resumen"), (contraste, "fig_shap_resumen_contraste")]:
    sv, U = SH[m]["sv"], SH[m]["U"]
    plt.figure()
    shap.summary_plot(sv.values * 100, U.values, feature_names=[etiqueta(c) for c in sv.columns], show=False, plot_size=(6.4, 0.42 * sv.shape[1] + 1.4), color_bar_label="Valor del predictor")
    fig = plt.gcf(); fig.axes[0].set_xlabel("SHAP (puntos porcentuales de probabilidad)")
    if len(fig.axes) > 1:
        fig.axes[-1].set_yticklabels(["Bajo", "Alto"])
    F.guardar(fig, nombre)"""),
("md", "## 3. Dependencia de las tres variables más importantes (modelo seleccionado)"),
("code", """m = seleccionado; sv, U = SH[m]["sv"], SH[m]["U"]
top = importancia(sv).index[:3]
fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.0), sharey=True)
for ax, v in zip(axs, top):
    ax.scatter(U[v], sv[v] * 100, s=7, alpha=0.5, color=COLORES[m], edgecolor="none")
    ax.axhline(0, color="#666666", lw=0.7); ax.set_xlabel(etiqueta(v), fontsize=8.5)
axs[0].set_ylabel("SHAP (p.p.)")
_ = F.guardar(fig, "fig_shap_dependencia")"""),
("md", """## 4. Explicaciones locales: cuatro casos seleccionados con las predicciones OOF
Casos: verdadero positivo (VP) de mayor riesgo, falso negativo (FN) de menor riesgo, caso más cercano al umbral y verdadero negativo (VN) típico. La **selección** usa la probabilidad OOF promediada; la **explicación** (SHAP y LIME) corresponde a la predicción del modelo final reajustado en toda la cohorte, que vio a esos episodios. Se informan ambas probabilidades. Por privacidad no se imprimen los índices de los episodios. Los valores mostrados son los imputados por el pipeline cuando el dato faltaba."""),
("code", """pm = promedio_por_paciente(cargar_oof("principal", seleccionado))
col = "p_platt" if cal.loc[seleccionado, "probabilidad_principal"] == "p_platt" else "p"
u = pm["umbral" if col == "p" else "umbral_platt"].median()
pos, neg = pm[pm.y == 1], pm[pm.y == 0]
casos = {"VP de mayor riesgo": pos[col].idxmax(), "FN de menor riesgo": pos[col].idxmin(),
         "Caso cercano al umbral": (pm[col] - u).abs().idxmin(),
         "VN típico": (neg[col] - neg[col].median()).abs().idxmin()}
sv, U, base = SH[seleccionado]["sv"], SH[seleccionado]["U"], SH[seleccionado]["base"]
loc = []
fig, axs = plt.subplots(2, 2, figsize=(8.8, 6.6))
for ax, (etq, i) in zip(axs.ravel(), casos.items()):
    s = sv.loc[i].sort_values(key=abs, ascending=False).head(6)[::-1]
    cols = ["#dc3c3d" if x > 0 else "#1757ac" for x in s.values]
    ax.barh([f"{etiqueta(v)} = " + f"{U.loc[i, v]:.1f}".replace(".", ",") for v in s.index], s.values * 100, color=cols, height=0.6)
    ax.axvline(0, color="#666666", lw=0.7)
    pf = base + sv.loc[i].sum()
    ax.set_title(f"{etq}\\ny = {int(pm.loc[i, 'y'])}, p OOF = {pm.loc[i, col]:.2f}, p modelo final = {pf:.2f}", fontsize=8.5)
    ax.set_title(ax.get_title().replace("0.", "0,"), fontsize=8.5)
    ax.tick_params(axis="y", labelsize=7.5); ax.grid(axis="y", visible=False)
    for v in sv.columns:
        loc.append({"caso": etq, "variable": etiqueta(v), "valor": U.loc[i, v], "shap": sv.loc[i, v]})
for ax in axs[1]: ax.set_xlabel("SHAP (p.p.; rojo aumenta, azul disminuye el riesgo)", fontsize=8)
fig.tight_layout(); _ = F.guardar(fig, "fig_shap_local")
pd.DataFrame(loc).to_csv(DIR_TABLAS / "06_shap_local.csv", index=False)
probs_casos = pd.DataFrame([{"caso": etq, "y": int(pm.loc[i, "y"]), "p OOF promediada": pm.loc[i, col],
                             "p modelo final": float(fin[seleccionado]["modelo"].predict_proba(X.loc[[i]])[:, 1][0]),
                             "predictores imputados": int(X.loc[i, PREDICTORES].isna().sum())} for etq, i in casos.items()])
probs_casos.to_csv(DIR_TABLAS / "06_casos_probabilidades.csv", index=False)
probs_casos.round(3)"""),
("md", "## 5. LIME y estabilidad entre 10 semillas"),
("code", """lime_tab, estab = lime_estabilidad(seleccionado, fin[seleccionado]["modelo"], X, casos)
lime_tab, estab = lime_tab.drop(columns=["indice"]), estab.drop(columns=["indice"])   # sin índices de episodios
lime_tab.to_csv(DIR_TABLAS / "06_lime_explicaciones.csv", index=False)
estab.to_csv(DIR_TABLAS / "06_lime_estabilidad.csv", index=False)
coinc = []
for etq, i in casos.items():
    top_shap = set(sv.loc[i].abs().sort_values(ascending=False).head(5).index)
    top_lime = set(lime_tab[lime_tab.caso == etq].variable)
    coinc.append({"caso": etq, "coincidencia SHAP–LIME (top-5)": len(top_shap & top_lime) / len(top_shap | top_lime)})
coinc = pd.DataFrame(coinc); coinc.to_csv(DIR_TABLAS / "06_shap_lime_coincidencia.csv", index=False)
display(estab.round(3)); display(coinc.round(3)); lime_tab"""),
("md", """## 6. Prototipo de reporte explicable (uso académico)
Las bandas de riesgo (bajo: < 0,5 veces la prevalencia; alto: > 2 veces) son cortes ilustrativos para comunicar la probabilidad; cumplen una función distinta del umbral de Youden y no fueron validados como reglas de decisión."""),
("code", """prev = float(D.aki_proxy.mean())
def banda(p):
    return "BAJO" if p < 0.5 * prev else ("ALTO" if p > 2 * prev else "INTERMEDIO")
i = casos["Caso cercano al umbral"]
modelo = fin[seleccionado]
p_raw = float(modelo["modelo"].predict_proba(X.loc[[i]])[:, 1][0])
from aki.metricas import _logit
p_rep = float(modelo["platt"].predict_proba(_logit(np.array([p_raw])).reshape(-1, 1))[0, 1]) if col == "p_platt" else p_raw
contrib = sv.loc[i].sort_values(key=abs, ascending=False).head(5)
fig = plt.figure(figsize=(7.2, 5.2)); fig.patch.set_facecolor("white")
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.add_patch(plt.Rectangle((0.02, 0.02), 0.96, 0.96, fill=False, ec="#1757ac", lw=1.2))
ax.text(0.05, 0.92, "Reporte explicable de riesgo — prototipo académico", fontsize=12, weight="bold", color="#191919")
ax.text(0.05, 0.87, f"Modelo: {NOMBRES_MODELO[seleccionado]}. Momento: término de la cirugía. Desenlace: aki_proxy", fontsize=8.5, color="#444444")
ax.text(0.05, 0.76, f"Probabilidad estimada: {100*p_rep:.1f} %".replace(".", ","), fontsize=15, weight="bold", color="#1757ac")
ax.text(0.05, 0.70, f"Banda de riesgo: {banda(p_rep)}  (prevalencia de la cohorte {100*prev:.1f} %; bajo < {50*prev:.1f} %; alto > {200*prev:.1f} %)".replace(".", ","), fontsize=9)
ax.text(0.05, 0.62, "Principales contribuciones (SHAP, puntos porcentuales):", fontsize=9.5, weight="bold")
for k, (v, s) in enumerate(contrib.items()):
    val = f"{U.loc[i, v]:.1f}".replace(".", ","); aporte = f"{100*s:+.1f}".replace(".", ",")
    ax.text(0.07, 0.565 - 0.05 * k, f"{'▲' if s > 0 else '▼'}  {etiqueta(v)} = {val}:  {aporte} p.p.", fontsize=9, color="#dc3c3d" if s > 0 else "#1757ac")
adv = ("Advertencias: estimación retrospectiva de un proxy basado en creatinina (no diagnóstico KDIGO). Validación solo interna,\\n"
       "en un hospital. Las contribuciones son asociaciones predictivas, no efectos causales. No usar para decisiones clínicas.")
ax.text(0.05, 0.12, adv, fontsize=7.8, color="#444444", va="bottom")
_ = F.guardar(fig, "fig_reporte_prototipo")
print(f"Caso cercano al umbral: p modelo final = {p_rep:.3f}, banda {banda(p_rep)}")"""),
]
