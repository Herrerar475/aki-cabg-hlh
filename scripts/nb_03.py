"""Fuente del notebook 03."""

NB03 = [
("md", """# 03. Preprocesamiento, control de fuga de información y tamaño muestral (OE2)

**Objetivo.** Documentar el diccionario de predictores candidatos, las variables excluidas por fuga de información, los pipelines (imputación → estandarización → selección → modelo) y el cálculo de tamaño muestral de Riley et al. (2020).

**Salidas:** `results/tables/03_diccionario_predictores.csv`, `03_exclusiones_fuga.csv`, `03_reglas_tratamiento.csv`, `03_patron_faltantes.csv`, `03_diagnostico_imputacion.csv`, `03_espacios_busqueda.csv`, `03_riley.csv`.

**Nombres:**
- **Fuga de información (*data leakage*):** usar en el entrenamiento información que no estaría disponible en el momento de predicción, o que proviene del conjunto de evaluación.
- **Pipeline:** cadena de transformaciones y modelo que se ajusta solo con los datos de entrenamiento de cada pliegue.
- **R²CS:** R² de Cox-Snell.
- **EPP:** eventos por parámetro."""),
("code", """import sys, warnings
from pathlib import Path
RAIZ = Path.cwd().parent
sys.path.insert(0, str(RAIZ / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from aki.config import DIR_TABLAS, DIR_PROCESADOS, SEMILLA, K_PREDICTORES, N_ITER_BUSQUEDA
from aki.variables import PREDICTORES, CONTINUOS, AUXILIARES, ETIQUETAS
from aki.modelos import pipeline, espacio
D = pd.read_pickle(DIR_PROCESADOS / "analitica.pkl")
print(len(D), "episodios")"""),
("md", "## 1. Diccionario de predictores candidatos (fijado a priori, SAP §5–§6)"),
("code", """fuente = {"edad": ("Edad", "Años cumplidos", "Preoperatorio"),
 "sexo_fem": ("Sexo", "Femenino = 1; Desconocido → faltante", "Preoperatorio"),
 "egfr": ("Última creatinina preoperatoria, Edad, Sexo", "CKD-EPI 2021 (Inker et al., 2021)", "Preoperatorio"),
 "imc": ("Peso, Altura", "kg/m²; fuera de 13–60 → faltante", "Preoperatorio"),
 "diabetes": ("Diabetes", "Sí/No", "Preoperatorio"), "hta": ("HTA", "Sí/No", "Preoperatorio"),
 "fa_preop": ("FA preop", "Sí/No", "Preoperatorio"), "epoc": ("EPOC", "Sí/No; Desconocido → faltante", "Preoperatorio"),
 "evp": ("Enfermedad vascular periférica", "Sí/No", "Preoperatorio"), "ic": ("Insuficiencia cardíaca", "Sí/No", "Preoperatorio"),
 "fevi": ("Fracción de eyección (%)", "%; 0 o fuera de 10–85 → faltante", "Preoperatorio"),
 "sca": ("SCA", "Sí/No", "Preoperatorio"), "sit_critica": ("Situación crítica pre-operatoria", "Sí/No", "Preoperatorio"),
 "urgencia": ("Estado del procedimiento", "Urgente o Emergente = 1", "Preoperatorio"),
 "cec": ("CEC", "Sí/No", "Intraoperatorio"), "cec_min": ("CEC (mín)", "Minutos; 0 sin CEC; fuera de 10–400 → faltante", "Intraoperatorio"),
 "valvular": ("Cirugía valvular", "Sí/No", "Intraoperatorio"), "n_puentes": ("Número de puentes", "Conteo 0–6", "Intraoperatorio")}
dic = pd.DataFrame([{"variable": v, "etiqueta": ETIQUETAS[v], "campo fuente": fuente[v][0], "derivación": fuente[v][1],
    "tipo": "continua" if v in CONTINUOS else "binaria", "momento": fuente[v][2],
    "faltantes n (%)": f"{int(D[v].isna().sum())} ({100*D[v].isna().mean():.1f})"} for v in PREDICTORES])
dic.to_csv(DIR_TABLAS / "03_diccionario_predictores.csv", index=False)
dic"""),
("md", "## 2. Campos excluidos por ser posteriores al momento de predicción (fuga) o por calidad"),
("code", """fuga = pd.DataFrame([
 ("Creatinina post-operatoria", "Define el desenlace", "Fuga"), ("RIFLE", "Derivado de las mismas creatininas", "Fuga"),
 ("Diálisis postop", "Posterior a la cirugía", "Fuga"), ("Fecha de alta / Días de estadía / UCO", "Posterior", "Fuga"),
 ("Defunción < 30 días / Fecha de defunción", "Posterior", "Fuga"), ("Transfusiones GR/plasma/plaquetas", "Postoperatorias", "Fuga"),
 ("Complicaciones postoperatorias (FA postop, vasoplejía, bajo gasto, reoperación, etc.)", "Posteriores", "Fuga"),
 ("Reinternación < 30 días / Traslado a otro hospital", "Posteriores", "Fuga"),
 ("Última creatinina preoperatoria", "Contenida en eGFR; acoplada al desenlace", "Redundancia"),
 ("Clampeo (mín) / Hora inicio-fin", "Colineales con CEC (mín); extremos implausibles", "Redundancia"),
 ("NYHA, Tabaquismo, Dislipidemia, ACV", "> 20 % desconocido con estructura por año", "Calidad"),
 ("Hb glicosilada", "85 % cero o vacío", "Calidad"),
 ("Hb/lactato/glicemia en CEC, débito urinario, temperatura, índice cardíaco, NAD", "Vacíos o constantes", "Calidad"),
 ("Bloque de insumos de EuroSCORE II (18 campos tras «Logístico», incluido «Tipo de intervención» = «Isolated CABG»)", "Un único valor en los 1.593 registros (valor por defecto)", "Calidad"),
 ("«Aditivo» (EuroSCORE aditivo) / «Logístico» (EuroSCORE logístico)", "Solo 2023–2024; «Logístico» se usó como comparador descriptivo", "Comparador"),
 ("Procedencia, Compra de servicio, Perfusión, Previsión", "Administrativos o identificadores", "Privacidad / transportabilidad"),
], columns=["campo", "motivo", "categoría"])
fuga.to_csv(DIR_TABLAS / "03_exclusiones_fuga.csv", index=False)
assert not set(PREDICTORES) & {"cr1", "aki_proxy", "aki_razon", "criterio"}
fuga"""),
("md", """## 2b. Reglas de tratamiento de datos y registros afectados
Cada regla se aplica por código sobre una copia; el Excel fuente no se modifica. Los conteos se calculan sobre la cohorte analítica (n = 955), salvo la armonización, que se cuenta sobre los 1.593 registros fuente. Los rangos de plausibilidad se fijaron a priori, antes de modelar, y están pendientes de validación clínica."""),
("code", """from aki.datos import cargar_base, a_numero, si_no
from aki.cohorte import construir_cohorte
B = cargar_base()
C = construir_cohorte(B)[0].reset_index(drop=True)
n = len(C)
num = {"Edad": "Edad", "Peso": "Peso", "Altura": "Altura", "Fracción de eyección (%)": "FEVI", "CEC (mín)": "Tiempo de CEC",
       "Número de puentes": "N.º de puentes", "Última creatinina preoperatoria": "Creatinina basal", "Creatinina post-operatoria": "Creatinina postoperatoria"}
texto = {k: int(C[k].map(lambda v: isinstance(v, str)).sum()) for k in num}
no_conv = {k: int((C[k].notna() & a_numero(C[k]).isna()).sum()) for k in num}
peso, talla = a_numero(C["Peso"]), a_numero(C["Altura"])
t_cm = np.where(talla < 3, talla * 100, talla); imc = peso / (t_cm / 100) ** 2
fe = a_numero(C["Fracción de eyección (%)"]); cm = a_numero(C["CEC (mín)"]); cec = si_no(C["CEC"])
npu = a_numero(C["Número de puentes"])
desc = {v: int(si_no(C[f]).isna().sum()) for v, f in [("EPOC", "EPOC"), ("SCA", "SCA"), ("Enfermedad vascular periférica", "Enfermedad vascular periférica"), ("CEC", "CEC")]}
crit_revc = np.select([(C["cr1"] - C["cr0"] >= 0.3) & (C["cr1"] / C["cr0"] >= 1.5), C["cr1"] - C["cr0"] >= 0.3, C["cr1"] / C["cr0"] >= 1.5], ["ambos", "solo absoluto", "solo razón"], "negativo")
reglas = [
 ("Armonización", "Inserción de la columna «Código Fonasa» que falta en la hoja 2023, para alinear las tres hojas", "Todas", f"{int((B['hoja'] == 2023).sum())} registros (hoja 2023)", "Las hojas anuales tienen columnas desalineadas"),
 ("Armonización", "Sufijo «__k» en nombres de columna repetidos", "Bloques repetidos (p. ej., EuroSCORE II)", f"{sum('__' in c for c in B.columns)} columnas", "Evitar que dos campos distintos compartan nombre"),
 ("Conversión", "Texto a número: primer número de la celda; sin número → faltante", ", ".join(num.values()), f"{sum(texto.values()):,} celdas de texto convertidas; {sum(no_conv.values())} sin número".replace(",", "."), "Campos numéricos almacenados como texto (p. ej., unidades en la celda)"),
 ("Período", "Período definido por la fecha de cirugía, no por la hoja", "Fecha de cirugía", "9 registros con CRM discordantes con su hoja; 4 excluidos", "Las hojas se organizan por año de ingreso"),
 ("Desenlace", "Criterios de creatinina en centésimas de mg/dL, con límites inclusivos", "aki_proxy, aki_razon", f"{int((crit_revc != C['criterio'].to_numpy()).sum())} episodio reclasificado entre criterios; 0 etiquetas cambiadas", "Evitar errores de punto flotante (Anexo D, C1)"),
 ("Codificación", "Sí = 1, No = 0, «Desconocido» o vacío → faltante", "10 binarios", "; ".join(f"{k} {v}" for k, v in desc.items() if v) + "; resto 0", "No inventar categorías; los faltantes se imputan dentro del pipeline"),
 ("Codificación", "Femenino = 1, Masculino = 0, «Desconocido» → faltante", "Sexo", f"{int(C['Sexo'].isin(['Femenino', 'Masculino']).eq(False).sum())}", "Idem"),
 ("Codificación", "Electiva = 0; Urgente o Emergente = 1", "Urgencia", f"{int(C['Estado del procedimiento'].isin(['Urgente', 'Emergente']).sum())} urgentes o emergentes", "Pocos emergentes para una categoría propia"),
 ("Derivación", "eGFR por CKD-EPI 2021 con creatinina basal, edad y sexo; faltante si falta el sexo", "eGFR", f"{n - int(C['Sexo'].isin(['Femenino', 'Masculino']).eq(False).sum())} calculados; {int(C['Sexo'].isin(['Femenino', 'Masculino']).eq(False).sum())} faltantes", "Ecuación sin raza (Inker et al., 2021)"),
 ("Unidades", "Talla menor que 3 se interpreta en metros y se multiplica por 100", "Altura → IMC", f"{int((talla < 3).sum())}", "Registro mixto en metros y centímetros"),
 ("Plausibilidad", "IMC fuera de 13–60 kg/m² → faltante", "IMC", f"{int(((imc < 13) | (imc > 60)).sum())} (además, {int(imc.isna().sum())} sin peso o talla)", "Valores incompatibles con un adulto operado; rango fijado a priori"),
 ("Plausibilidad", "FEVI de 0 o fuera de 10–85 % → faltante", "FEVI", f"{int((fe == 0).sum())} con 0 (valor por defecto) y {int(((fe > 0) & ((fe < 10) | (fe > 85))).sum())} fuera de rango (86 %); {int(fe.isna().sum())} vacíos", "0 % no es posible en un paciente operado; rango fijado a priori"),
 ("Plausibilidad", "Tiempo de CEC fuera de 10–400 min → faltante", "Tiempo de CEC", f"{int((((cm < 10) | (cm > 400)) & (cec == 1)).sum())}", "Duraciones incompatibles con una CRM; rango fijado a priori"),
 ("Coherencia", "CEC = No → tiempo de CEC = 0 min", "Tiempo de CEC", f"{int((cec == 0).sum())} sin CEC, de ellos {int(((cec == 0) & (cm > 0)).sum())} con minutos registrados", "Cirugía sin bomba; el tiempo de CEC es 0 por definición"),
 ("Plausibilidad", "Número de puentes fuera de 0–6 → faltante", "N.º de puentes", f"{int(((npu < 0) | (npu > 6)).sum())}", "Rango fijado a priori"),
 ("Selección de campos", "Exclusión de campos constantes, con más de 20 % de faltantes o posteriores a la cirugía", "Ver sección 2", f"{len(fuga)} grupos de campos", "Calidad y control de fuga de información"),
 ("Dentro del pipeline", "Imputación iterativa con el año de cirugía como auxiliar; recorte de binarios a [0, 1]; estandarización", "18 predictores", f"{int(D[PREDICTORES].isna().sum().sum())} celdas faltantes en {int(D[PREDICTORES].isna().any(axis=1).sum())} episodios", "Se ajusta en cada pliegue de entrenamiento (sin fuga)"),
]
reglas = pd.DataFrame(reglas, columns=["etapa", "regla", "variable", "registros afectados", "justificación"])
reglas.to_csv(DIR_TABLAS / "03_reglas_tratamiento.csv", index=False)
reglas"""),
("md", """## 3. Pipelines: todo el preprocesamiento se ajusta dentro del entrenamiento
El año de cirugía (`anio_2024`, `anio_2025`) entra solo al imputador como variable auxiliar y se elimina antes del modelo. Como el pipeline completo se pasa a la validación cruzada, la imputación, la estandarización, la selección y el ajuste se recalculan en cada pliegue sin ver los datos de evaluación."""),
("code", """for m in ["RL", "RF", "XGB"]:
    print(f"--- {m}"); print(pipeline(m))"""),
("code", """filas = []
for m in ["RL", "RF", "XGB"]:
    for k, v in espacio(m).items():
        txt = (f"log-uniforme [{v.a:g}, {v.b:g}]" if hasattr(v, "a") and hasattr(v, "b") else
               str([getattr(x, "__class__", type(x)).__name__ if not isinstance(x, (int, float, str, type(None))) else x for x in v]))
        filas.append({"modelo": m, "hiperparámetro": k, "valores": txt})
esp = pd.DataFrame(filas)
esp.to_csv(DIR_TABLAS / "03_espacios_busqueda.csv", index=False)
print("Configuraciones aleatorias por búsqueda:", N_ITER_BUSQUEDA)
esp"""),
("md", """## 3b. Patrón de faltantes y diagnóstico de la imputación
Descriptivo: el imputador del pipeline (mismos parámetros) se ajusta una vez sobre la cohorte completa solo para comparar valores observados e imputados; en la validación cruzada se ajusta dentro de cada pliegue. Se contrasta además si la presencia de faltantes se asocia con el desenlace o con el año (prueba exacta de Fisher y χ²)."""),
("code", """from scipy.stats import fisher_exact, chi2_contingency
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
inc = D[PREDICTORES].isna().any(axis=1)
tab_y = pd.crosstab(inc, D["aki_proxy"])
_, p_y = fisher_exact(tab_y.to_numpy())
_, p_anio, _, _ = chi2_contingency(pd.crosstab(inc, D["anio"]).to_numpy())
patron = pd.DataFrame([
    {"grupo": "Casos completos", "n": int((~inc).sum()), "eventos": int(D.loc[~inc, "aki_proxy"].sum())},
    {"grupo": "Con ≥ 1 faltante", "n": int(inc.sum()), "eventos": int(D.loc[inc, "aki_proxy"].sum())}])
patron["% eventos"] = (100 * patron["eventos"] / patron["n"]).round(1)
patron["% por año (2023/2024/2025)"] = [" / ".join(f"{100 * x:.1f}" for x in (D.loc[~inc if g == 0 else inc, "anio"].value_counts(normalize=True).reindex([2023, 2024, 2025]).fillna(0))) for g in (0, 1)]
print(f"Faltante vs desenlace: p (Fisher) = {p_y:.3f}; faltante vs año: p (χ²) = {p_anio:.3g}")
pd.DataFrame([{"prueba": "faltante vs aki_proxy (Fisher)", "p": p_y}, {"prueba": "faltante vs año (χ²)", "p": p_anio}]).to_csv(DIR_TABLAS / "03_faltantes_pruebas.csv", index=False)
patron.to_csv(DIR_TABLAS / "03_patron_faltantes.csv", index=False)
display(patron)
Xi = D[PREDICTORES + AUXILIARES]
imp = IterativeImputer(max_iter=10, random_state=SEMILLA, keep_empty_features=True).fit(Xi)
Z = pd.DataFrame(imp.transform(Xi), columns=Xi.columns, index=Xi.index)
print("Iteraciones del imputador:", imp.n_iter_, "de 10 (menos de 10 = convergió por tolerancia)")
filas = []
for v in [v for v in PREDICTORES if D[v].isna().any()]:
    m = D[v].isna(); obs = D.loc[~m, v]; im = Z.loc[m, v]
    if v in CONTINUOS:
        filas.append({"predictor": ETIQUETAS[v], "imputados": int(m.sum()), "observado: media (DE)": f"{obs.mean():.1f} ({obs.std():.1f})",
                      "imputado: media (DE)": f"{im.mean():.1f} ({im.std():.1f})", "imputados fuera del rango observado": int(((im < obs.min()) | (im > obs.max())).sum())})
    else:
        filas.append({"predictor": ETIQUETAS[v], "imputados": int(m.sum()), "observado: media (DE)": f"{100 * obs.mean():.1f} %",
                      "imputado: media (DE)": f"{100 * im.clip(0, 1).mean():.1f} % (prob. media)", "imputados fuera del rango observado": int(((im < 0) | (im > 1)).sum())})
diag = pd.DataFrame(filas)
diag.to_csv(DIR_TABLAS / "03_diagnostico_imputacion.csv", index=False)
pd.DataFrame([{"iteraciones": int(imp.n_iter_)}]).to_csv(DIR_TABLAS / "03_imputador_iteraciones.csv", index=False)
diag"""),
("md", """## 4. Tamaño muestral mínimo (Riley et al., 2020)
Para un desenlace binario, el número máximo de parámetros P que admite una muestra n con prevalencia φ se obtiene de:
- **Criterio 1** (contracción ≥ 0,9): P = n × (S − 1) × ln(1 − R²CS/S), con S = 0,9.
- **Criterio 2** (optimismo del R² de Nagelkerke ≤ 0,05).
- **Criterio 3** (precisión del intercepto): n ≥ (1,96/0,05)² × φ(1 − φ).

R²CS se anticipa por simulación a partir de un estadístico C plausible (0,70; 0,75; 0,80). Este cálculo usa solo n y la prevalencia, no el desempeño de los modelos. P cuenta **todos los parámetros candidatos**, es decir, los que se evalúan para entrar al modelo, y no solo los retenidos por la selección. Los 18 candidatos suman 18 parámetros con términos lineales y hasta 48 si las seis continuas se expanden con splines (12 binarios más 6 × 6 columnas). Como la muestra admite menos parámetros que esos 18, el tamaño muestral es una limitación del estudio. Se agrega el n que exigiría el criterio 1 para 18 parámetros. El cálculo es una evaluación de factibilidad para la regresión paramétrica y no un tamaño mínimo para los ensambles. El criterio 3 se expresa como mínimo entero (redondeo hacia arriba)."""),
("code", """from sklearn.linear_model import LogisticRegression
from scipy.stats import norm
rng = np.random.default_rng(SEMILLA)
def r2cs(c, phi, N=300_000):
    d = np.sqrt(2) * norm.ppf(c); y = rng.random(N) < phi; lp = np.where(y, d, 0) + rng.standard_normal(N)
    p = LogisticRegression(C=1e6).fit(lp.reshape(-1, 1), y).predict_proba(lp.reshape(-1, 1))[:, 1]
    ll = np.sum(y*np.log(p) + (1-y)*np.log(1-p)); ll0 = N*(phi*np.log(phi) + (1-phi)*np.log(1-phi))
    return 1 - np.exp(2*(ll0 - ll)/N)
filas = []
for etiqueta, d, yv in [("Cohorte principal (aki_proxy)", D, "aki_proxy"), ("CRM sin valvular registrada (aki_proxy)", D[D.valvular == 0], "aki_proxy"),
                        ("Cohorte principal (aki_razon)", D, "aki_razon")]:
    n, phi = len(d), d[yv].mean()
    maxr2 = 1 - np.exp(2*(phi*np.log(phi) + (1-phi)*np.log(1-phi)))
    for c in (0.70, 0.75, 0.80):
        r2 = r2cs(c, phi); S2 = r2/(r2 + 0.05*maxr2)
        filas.append({"escenario": etiqueta, "n": n, "eventos": int(d[yv].sum()), "C anticipado": c, "R2CS": round(r2, 4),
                      "P máx. criterio 1": round(n*(0.9-1)*np.log(1-r2/0.9), 1), "P máx. criterio 2": round(n*(S2-1)*np.log(1-r2/S2), 1),
                      "n mínimo criterio 3": int(np.ceil((1.96/0.05)**2*phi*(1-phi))),
                      "n requerido 18 parámetros (criterio 1)": int(np.ceil(18/((0.9-1)*np.log(1-r2/0.9))))})
riley = pd.DataFrame(filas)
riley.to_csv(DIR_TABLAS / "03_riley.csv", index=False)
riley"""),
("md", """## 5. Supuestos de la potencia citada en la desviación D1
La desviación D1 (validación cruzada sobre toda la cohorte en vez de una prueba reservada) se justificó con la potencia que tendría una prueba del 25 % (unos 239 episodios y 30 eventos). Se explicitan los supuestos: AUC de 0,70 frente a 0,75, varianzas de Hanley y McNeil (1982), correlación r entre los AUC de dos modelos evaluados en los mismos casos y α = 0,05."""),
("code", """from aki.evaluacion import potencia_prueba_reservada
pot = pd.DataFrame([{"r": r, **potencia_prueba_reservada(r=r)} for r in (0.5, 0.6, 0.7)]).round(3)
pot.to_csv(DIR_TABLAS / "03_potencia_D1.csv", index=False)
pot"""),
]
