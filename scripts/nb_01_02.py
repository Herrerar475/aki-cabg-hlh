"""Fuente de los notebooks 01 y 02 (se convierte a .ipynb con construir_notebooks.py)."""

NB01 = [
("md", """# 01. Auditoría de la base y construcción de la cohorte (OE1)

**Objetivo.** Armonizar las tres hojas anuales, verificar las cifras declaradas en el protocolo aprobado, auditar la calidad del registro y construir la cohorte analítica con las reglas preespecificadas del SAP v1.0 (§1–§3).

**Entradas:** `data/raw/BBDD_Pacientes_Renal_ML_Anonimizada.xlsx` (no versionado).
**Salidas:** `results/tables/01_*.csv`, `results/figures/fig_flujo_cohorte.png`, `fig_faltantes_anio.png`, `fig_composicion_desenlace.png`, `data/processed/cohorte.pkl`.

**Nombres usados:** CRM = cirugía de revascularización miocárdica (CABG); `cr0`/`cr1` = creatinina basal/postoperatoria (mg/dL); `aki_proxy` = desenlace principal; `aki_razon` = desenlace de sensibilidad (razón ≥ 1,5).

> Privacidad: este notebook no imprime fechas de nacimiento, nombres, comunas ni números de fila del Excel. Las fechas clínicas se muestran solo como año-mes. Los registros que requieren conciliación con el custodio se guardan en `data/restringido/` (fuera del repositorio distribuido)."""),
("code", """import sys, warnings
from pathlib import Path
RAIZ = Path.cwd().parent
sys.path.insert(0, str(RAIZ / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from aki.config import DIR_TABLAS, DIR_FIGURAS, DIR_PROCESADOS
from aki.datos import cargar_base, a_numero
from aki.cohorte import construir_cohorte, desenlaces, detectar_duplicados, CAMPOS_CLINICOS_DUP
from aki.variables import derivar
from aki import figuras as F
DIR_RESTRINGIDO = RAIZ / "data" / "restringido"   # fuera del repositorio distribuido
DIR_RESTRINGIDO.mkdir(parents=True, exist_ok=True)
conciliar = []   # listado para el custodio (hoja y fila Excel); no se imprime
pd.set_option("display.width", 160)
base = cargar_base()
print("Dimensiones:", base.shape)
base.groupby("hoja").size().rename("registros").to_frame()"""),
("md", """## 1. Verificación de las cifras del protocolo aprobado
Se recalculan las cifras descriptivas que el protocolo declara sobre el archivo, antes de cualquier depuración."""),
("code", """crm = base[base["CRM"] == "Sí"]
edad = pd.to_numeric(crm["Edad"], errors="coerce")
cr0, cr1 = a_numero(crm["Última creatinina preoperatoria"]), a_numero(crm["Creatinina post-operatoria"])
verif = pd.DataFrame([
    ("Registros totales", 1593, len(base)),
    ("Registros hoja 2023/2024/2025", "516/540/537", "/".join(map(str, base.groupby("hoja").size()))),
    ("CRM = Sí", 1046, len(crm)),
    ("CRM por hoja", "336/350/360", "/".join(map(str, crm.groupby("hoja").size()))),
    ("Sexo M/F/Desconocido", "813/225/8", "/".join(str((crm["Sexo"] == s).sum()) for s in ["Masculino", "Femenino", "Desconocido"])),
    ("Mediana edad (RIC)", "65 (59–72)", f"{edad.median():.0f} ({edad.quantile(.25):.0f}–{edad.quantile(.75):.0f})"),
    ("Diabetes = Sí", 516, int((crm["Diabetes"] == "Sí").sum())),
    ("Cirugía valvular = Sí", 129, int((crm["Cirugía valvular"] == "Sí").sum())),
    ("Creatinina basal ausente o no convertible", 7, int(cr0.isna().sum())),
    ("Creatinina postoperatoria vacía", 10, int(cr1.isna().sum())),
    ("Creatinina basal = 0 / postoperatoria = 0", "20/25", f"{int((cr0 == 0).sum())}/{int((cr1 == 0).sum())}"),
], columns=["Cifra", "Protocolo", "Recalculado"])
verif.to_csv(DIR_TABLAS / "01_verificacion_protocolo.csv", index=False)
verif"""),
("md", """## 2. Campos constantes o con valor por defecto
Un campo con un único valor en todos los registros con CRM no aporta información; si ese valor es clínicamente implausible (por ejemplo, «Anuria» en todos los pacientes), corresponde a un valor por defecto del registro."""),
("code", """campos = ["Tipo de intervención", "Débito urinario", "Temperatura", "Índice cardíaco",
          "Hemoglobina Pre CEC", "Hemoglobina en CEC", "Lactato CEC", "Glicemia máxima en CEC",
          "Uso de Vasopresor: NAD", "Valor Vasopresor", "Transfusión en CEC - GR",
          "Protección miocárdica - Tipo de cardioplejia", "Urgencia", "Insuficiencia renal",
          "NYHA", "Diabetes insulina dependiente", "Situación crítica pre-operatoria__1", "CCS class 4 angina"]
filas = []
for c in campos:
    s = crm[c]
    moda = s.astype(str).value_counts().index[0]
    filas.append({"campo": c, "% vacío": round(100 * s.isna().mean(), 1),
                  "valores distintos (no vacíos)": s.dropna().astype(str).nunique(),
                  "valor más frecuente": moda, "% con ese valor": round(100 * (s.astype(str) == moda).mean(), 1)})
const = pd.DataFrame(filas)
print("«Tipo de intervención» en los 1.593 registros:", base["Tipo de intervención"].value_counts().to_dict())
const.to_csv(DIR_TABLAS / "01_campos_constantes.csv", index=False)
const"""),
("md", """## 3. Faltantes y «Desconocido» por año
Se tabula el porcentaje de valores vacíos o «Desconocido» por hoja para campos clínicos relevantes. Una estructura por año indica que el mecanismo de faltantes no es completamente aleatorio (MCAR)."""),
("code", """def desconocido(s):
    t = s.astype(str).str.strip()
    return s.isna() | t.isin(["Desconocido", "Desconocida", "nan", ""])
campos_f = {"Clase funcional (NYHA)": "NYHA", "Tabaquismo": "Tabaquismo", "Dialipemia": "Dislipidemia",
            "ACV": "ACV", "Angor estable": "Angor estable", "Valvulopatía": "Valvulopatía",
            "Defunción < 30 días": "Defunción < 30 d", "Diálisis postop": "Diálisis postop.",
            "Perfusión": "Perfusionista", "Hora de inicio de cirugía": "Hora inicio cirugía",
            "Aditivo": "EuroSCORE aditivo", "Logístico": "EuroSCORE logístico"}
falt = pd.DataFrame({etq: crm.groupby("hoja")[c].apply(lambda s: 100 * desconocido(s).mean())
                     for c, etq in campos_f.items()}).T.round(1)
fe = a_numero(crm["Fracción de eyección (%)"])
falt.loc["FEVI (0 o vacío)"] = (crm.assign(v=fe).groupby("hoja")["v"].apply(lambda s: 100 * ((s == 0) | s.isna()).mean())).round(1)
falt.to_csv(DIR_TABLAS / "01_faltantes_por_anio.csv")
fig, ax = plt.subplots(figsize=(5.6, 4.6))
im = ax.imshow(falt.values, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#f5f9ff", "#84b9f3", "#1757ac"]), vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(falt.columns); ax.set_yticks(range(len(falt))); ax.set_yticklabels(falt.index)
for i in range(falt.shape[0]):
    for j in range(falt.shape[1]):
        v = falt.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 55 else "#191919")
ax.grid(False); ax.set_xlabel("Hoja (año de ingreso)")
cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label("% vacío o «Desconocido»")
_ = F.guardar(fig, "fig_faltantes_anio")
falt"""),
("md", """## 4. Fechas: hoja anual frente a fecha de cirugía
Las hojas siguen el año de **ingreso**. Se listan las discordancias entre el año de la hoja y el de la cirugía (solo año-mes)."""),
("code", """fc = pd.to_datetime(crm["Fecha de cirugía"], errors="coerce"); fi = pd.to_datetime(crm["Fecha de ingreso hospitalaria"], errors="coerce")
fa = pd.to_datetime(crm["Fecha de alta hospitalaria"], errors="coerce")
disc = crm[fc.dt.year != crm["hoja"]]
conciliar += [{"hoja": h, "fila_excel": f, "inconsistencia": "Año de cirugía distinto del año de la hoja"} for h, f in zip(disc["hoja"], disc["fila_excel"])]
tabla_f = pd.DataFrame({"hoja": disc["hoja"],
    "ingreso (año-mes)": fi[disc.index].dt.strftime("%Y-%m"), "cirugía (año-mes)": fc[disc.index].dt.strftime("%Y-%m"),
    "alta (año-mes)": fa[disc.index].dt.strftime("%Y-%m"),
    "en período 2023-2025": fc[disc.index].dt.year.between(2023, 2025)}).reset_index(drop=True)   # sin posiciones de la fuente
print("Ingresos posteriores a la cirugía:", int(((fc - fi).dt.days < 0).sum()))
tabla_f.to_csv(DIR_TABLAS / "01_fechas_discordantes.csv", index=False)
tabla_f"""),
("md", """## 5. El campo RIFLE se deriva de las mismas creatininas
Se recalcula la clase RIFLE con la razón cr1/cr0 (Riesgo ≥ 1,5; Injuria ≥ 2; Falla ≥ 3 o cr1 ≥ 4 mg/dL con alza ≥ 0,5) y se cruza con el campo registrado, en los registros con CRM y par válido (antes de cerrar la elegibilidad). Si coinciden, el campo no es un estándar de referencia independiente; además es información postoperatoria y queda fuera del conjunto predictor. Las discordancias «Falla»/«Normal» se desglosan según las banderas de diálisis."""),
("code", """d = desenlaces(crm)
v = d[d["par_valido"]]
calc = np.select([(v.razon_cr >= 3) | ((v.cr1 >= 4) & (v.delta_cr >= 0.5)), v.razon_cr >= 2, v.razon_cr >= 1.5],
                 ["Falla", "Injuria", "Riesgo"], "Normal")
rifle = pd.crosstab(v["RIFLE"].fillna("vacío"), pd.Series(calc, index=v.index, name="RIFLE recalculado"))
rifle.to_csv(DIR_TABLAS / "01_rifle_recalculado.csv")
print("Base de la tabla: registros con CRM y par válido de creatininas, antes de cerrar la elegibilidad:", len(v))
disc_r = (v["RIFLE"] == "Falla") & (calc == "Normal")
desg = pd.crosstab(v.loc[disc_r, "Diálisis preop"].rename("Diálisis preop"), v.loc[disc_r, "Diálisis postop"].rename("Diálisis postop"))
desg.to_csv(DIR_TABLAS / "01_rifle_discordancias.csv")
print("Discordancias «Falla» registrada / «Normal» recalculada:", int(disc_r.sum()))
display(rifle); desg"""),
("md", """## 6. Duplicados
Se consideran posibles duplicados los episodios con igual fecha de nacimiento, sexo y fecha de cirugía (la clave no se imprime). Los idénticos **en los ocho campos de deduplicación** (creatininas, tiempos de CEC y clampeo, número de puentes, peso, talla y cirugía valvular) se resuelven conservando el primero; los discordantes se excluyen completos (SAP §2). «Idéntico» se refiere solo a esos ocho campos."""),
("code", """elig = crm[(edad >= 18) & fc.between("2023-01-01", "2025-12-31")]
dups = detectar_duplicados(elig)
dups["tipo"] = dups["tipo"].replace({"idéntico": "idéntico en los campos de deduplicación"})
conciliar += [{"hoja": h, "fila_excel": f, "inconsistencia": f"Duplicado ({t}; {a})"} for h, f, t, a in zip(dups.hoja, dups.fila_excel, dups.tipo, dups.accion)]
idx_id = dups.loc[dups.tipo.str.startswith("idéntico"), "indice"]
difieren = [c for c in base.columns if c not in ("hoja", "fila_excel") and base.loc[idx_id, c].astype(str).nunique() > 1]
print("El par «idéntico» coincide en", len(CAMPOS_CLINICOS_DUP), "campos y difiere en", len(difieren), "campos, entre ellos:",
      [c for c in difieren if c in ("Insuficiencia cardíaca", "Fracción de eyección (%)", "Estado del procedimiento")])
dups.drop(columns=["indice", "fila_excel"]).to_csv(DIR_TABLAS / "01_duplicados.csv", index=False)
dups.drop(columns=["indice", "fila_excel", "grupo"])"""),
("md", """## 7. Cohorte analítica y flujo de selección"""),
("code", """cohorte, flujo, _ = construir_cohorte(base)
flujo.to_csv(DIR_TABLAS / "01_flujo_cohorte.csv", index=False)
cohorte.to_pickle(DIR_PROCESADOS / "cohorte.pkl")
flujo"""),
("code", """fig, ax = plt.subplots(figsize=(6.4, 7.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0.2, len(flujo) * 1.6 + 1.0)
for i, r in flujo.iterrows():
    y = len(flujo) * 1.6 - i * 1.6
    ax.add_patch(plt.Rectangle((1.0, y - 0.55), 4.6, 1.0, fc="#eef4fc", ec="#1757ac", lw=0.9))
    txt = f"{r.paso}\\nn = {r.n:,}".replace(",", ".")
    if i == len(flujo) - 1: txt += f"; eventos aki_proxy = {int(r.eventos_aki_proxy)}"
    ax.text(3.3, y - 0.05, txt, ha="center", va="center", fontsize=8.2)
    if i < len(flujo) - 1:
        ax.annotate("", xy=(3.3, y - 1.15), xytext=(3.3, y - 0.57), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=0.8))
    if r.detalle:
        ax.text(5.8, y + 0.85, r.detalle.replace(": ", ":\\n", 1), ha="left", va="center", fontsize=7.2, color="#444444")
_ = F.guardar(fig, "fig_flujo_cohorte")"""),
("md", """## 7b. Edad registrada y cronología clínica (sin corregir datos)
La edad que usan los modelos (y la ecuación CKD-EPI 2021) es el campo «Edad» del registro. Se contrasta con la edad cumplida a la fecha de cirugía calculada desde la fecha de nacimiento, y se revisa el orden ingreso → cirugía. Los valores se conservan tal como fueron entregados; las discrepancias se informan al custodio."""),
("code", """fn = pd.to_datetime(cohorte["Fecha de nacimiento"], errors="coerce")
fcir = pd.to_datetime(cohorte["Fecha de cirugía"], errors="coerce"); fing = pd.to_datetime(cohorte["Fecha de ingreso hospitalaria"], errors="coerce")
fn_valida = fn.where(fn.dt.year <= 2025)             # un año de nacimiento posterior a 2025 se trata como no plausible
cumplida = fcir.dt.year - fn_valida.dt.year - ((fcir.dt.month < fn_valida.dt.month) | ((fcir.dt.month == fn_valida.dt.month) & (fcir.dt.day < fn_valida.dt.day))).astype(int)
dif = (pd.to_numeric(cohorte["Edad"], errors="coerce") - cumplida).abs()
y_c = cohorte["aki_proxy"]
antes_ingreso = fcir < fing; tardia = (fcir - fing).dt.days > 365
anio_ing_B = pd.to_datetime(base["Fecha de ingreso hospitalaria"], errors="coerce").dt.year
edad_cron = pd.DataFrame([
    ("Fecha de nacimiento ausente o no plausible", int(fn_valida.isna().sum()), int(y_c[fn_valida.isna()].sum())),
    ("Nacimiento posterior a la cirugía", int((fn_valida > fcir).sum()), int(y_c[fn_valida > fcir].sum())),
    ("|Edad registrada − edad cumplida| > 1 año", int((dif > 1).sum()), int(y_c[dif > 1].sum())),
    ("|Edad registrada − edad cumplida| > 10 años", int((dif > 10).sum()), int(y_c[dif > 10].sum())),
    ("Cirugía anterior al ingreso", int(antes_ingreso.sum()), int(y_c[antes_ingreso].sum())),
    ("Cirugía > 1 año después del ingreso", int(tardia.sum()), int(y_c[tardia].sum())),
    ("Cronología anómala (cualquiera de las dos anteriores)", int((antes_ingreso | tardia).sum()), int(y_c[antes_ingreso | tardia].sum())),
], columns=["Control (cohorte analítica, n = %d)" % len(cohorte), "Episodios", "Eventos aki_proxy"])
print("Año de ingreso igual al año de la hoja en", int((anio_ing_B == base["hoja"]).sum()), "de", len(base), "registros fuente")
edad_cron.to_csv(DIR_TABLAS / "01_edad_cronologia.csv", index=False)
for m_, txt in [(dif > 1, "Edad registrada discrepa > 1 año de la edad cumplida"), (fn_valida.isna(), "Fecha de nacimiento ausente o no plausible"),
                (fn_valida > fcir, "Nacimiento posterior a la cirugía"), (antes_ingreso, "Cirugía anterior al ingreso"), (tardia, "Cirugía > 1 año después del ingreso")]:
    conciliar += [{"hoja": h, "fila_excel": f, "inconsistencia": txt} for h, f in zip(cohorte.loc[m_, "hoja"], cohorte.loc[m_, "fila_excel"])]
edad_cron"""),
("md", """## 7c. Coherencia quirúrgica y criterio operacional de los estratos
Se revisan combinaciones que requieren conciliación con el custodio y la composición del análisis S2 (definido operacionalmente como «Cirugía valvular» = No)."""),
("code", """Dc = derivar(cohorte)
npu = a_numero(cohorte["Número de puentes"]); cmin = a_numero(cohorte["CEC (mín)"])
cero = npu == 0; cec_inc = (Dc["cec"] == 0) & (cmin > 0)
s2 = cohorte[Dc["valvular"] == 0]
coher = pd.DataFrame([
    ("CRM con 0 puentes registrados", int(cero.sum())),
    ("  de ellos con «Cirugía valvular» = No", int((cero & (Dc["valvular"] == 0)).sum())),
    ("CEC = No con minutos de CEC > 0 (cec_min se fijó en 0)", int(cec_inc.sum())),
    ("S2: episodios con «Cirugía valvular» = No", len(s2)),
    ("  de ellos con «Aórtica» = Sí", int((s2["Aórtica"] == "Sí").sum())),
    ("  de ellos con «Defecto del septum interventricular» distinto de No", int((s2["Defecto del septum interventricular"].astype(str) != "No").sum())),
    ("Pares con igual fecha de nacimiento y sexo en la cohorte final (revisión)", int((pd.to_datetime(cohorte["Fecha de nacimiento"], errors="coerce").dt.strftime("%Y-%m-%d") + "|" + cohorte["Sexo"].astype(str)).dropna().value_counts().gt(1).sum())),
], columns=["Control", "n"])
coher.to_csv(DIR_TABLAS / "01_coherencia_quirurgica.csv", index=False)
for m_, txt in [(cero, "CRM con 0 puentes"), (cec_inc, "CEC = No con minutos > 0")]:
    conciliar += [{"hoja": h, "fila_excel": f, "inconsistencia": txt} for h, f in zip(cohorte.loc[m_, "hoja"], cohorte.loc[m_, "fila_excel"])]
_k = pd.to_datetime(cohorte["Fecha de nacimiento"], errors="coerce").dt.strftime("%Y-%m-%d") + "|" + cohorte["Sexo"].astype(str)
m_par = _k.notna() & _k.duplicated(keep=False)
conciliar += [{"hoja": h, "fila_excel": f, "inconsistencia": "Igual fecha de nacimiento y sexo que otro episodio (¿mismo paciente?)"} for h, f in zip(cohorte.loc[m_par, "hoja"], cohorte.loc[m_par, "fila_excel"])]
m_s2 = (Dc["valvular"] == 0) & ((cohorte["Aórtica"] == "Sí") | (cohorte["Defecto del septum interventricular"].astype(str) != "No"))
conciliar += [{"hoja": h, "fila_excel": f, "inconsistencia": "Valvular = No con procedimiento concomitante registrado"} for h, f in zip(cohorte.loc[m_s2, "hoja"], cohorte.loc[m_s2, "fila_excel"])]
coher"""),
("md", """## 8. Composición del desenlace
Se cuantifica qué criterio define cada evento. Ambos criterios se evalúan con aritmética exacta en la precisión del registro (centésimas de mg/dL; límites inclusivos). Ninguna de las dos ventanas de KDIGO (48 h para Δ ≥ 0,3; siete días para la razón ≥ 1,5) puede verificarse, porque la base no registra el momento de la medición."""),
("code", """anio_cir = pd.to_datetime(cohorte["Fecha de cirugía"]).dt.year.rename("año de cirugía")
comp = pd.crosstab(anio_cir, cohorte["criterio"], margins=True, margins_name="Total")
comp = comp.reindex(columns=["negativo", "solo absoluto", "ambos", "solo razón", "Total"], fill_value=0)   # «solo razón» puede quedar vacía
comp["aki_proxy (%)"] = (100 * (comp["solo absoluto"] + comp["ambos"] + comp["solo razón"]) / comp["Total"]).round(1)
comp["aki_razon (%)"] = (100 * (comp["ambos"] + comp["solo razón"]) / comp["Total"]).round(1)
comp.to_csv(DIR_TABLAS / "01_composicion_desenlace.csv")
q = pd.qcut(cohorte["cr0"], 4)
acop = cohorte.groupby(q, observed=True).agg(n=("cr0", "size"), aki_proxy=("aki_proxy", "mean"),
        solo_absoluto=("criterio", lambda s: (s == "solo absoluto").mean())).round(3)
acop.index = [f"Q{i+1}: {iv.left:.2f}–{iv.right:.2f}".replace(".", ",") for i, iv in enumerate(acop.index)]
acop.to_csv(DIR_TABLAS / "01_acoplamiento_cr0.csv")
fig, ax = plt.subplots(figsize=(6.0, 3.6))
x = np.arange(len(acop)); w = 0.38
ax.bar(x - w/2, 100 * (acop["aki_proxy"] - acop["solo_absoluto"]), w, color="#257de0", label="Evento por razón ≥ 1,5 (con o sin Δ ≥ 0,3)")
ax.bar(x + w/2, 100 * acop["solo_absoluto"], w, color="#f47230", label="Evento solo por Δ ≥ 0,3 mg/dL")
for i in range(len(acop)):
    ax.text(x[i] + w/2, 100 * acop["solo_absoluto"].iloc[i] + 0.4, f"{100*acop['solo_absoluto'].iloc[i]:.1f}".replace(".", ","), ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels([s.replace(": ", "\\n") + " mg/dL" for s in acop.index], fontsize=8)
ax.set_ylabel("% de episodios del cuartil"); ax.set_xlabel("Cuartil de creatinina basal"); ax.legend(fontsize=7.8, loc="upper left")
_ = F.guardar(fig, "fig_composicion_desenlace")
display(comp); acop"""),
("md", """## 9. Incluidos frente a excluidos por desenlace no evaluable
El protocolo compromete comparar los episodios elegibles (CRM, edad, fecha, sin duplicados ni diálisis) con y sin par válido de creatininas."""),
("code", """pre = desenlaces(crm[(edad >= 18) & fc.between("2023-01-01", "2025-12-31") & crm["Diálisis preop"].ne("Sí")])
pre = pre[~pre.index.isin(dups.loc[dups.accion == "excluir", "indice"])]
g = pre["par_valido"].map({True: "Incluidos", False: "Excluidos (sin par válido)"})
comp_ie = pd.DataFrame({
    "n": g.value_counts(),
    "edad mediana": pre.groupby(g)["Edad"].apply(lambda s: pd.to_numeric(s).median()),
    "% femenino": pre.groupby(g)["Sexo"].apply(lambda s: 100 * (s == "Femenino").mean()).round(1),
    "% diabetes": pre.groupby(g)["Diabetes"].apply(lambda s: 100 * (s == "Sí").mean()).round(1),
    "% valvular": pre.groupby(g)["Cirugía valvular"].apply(lambda s: 100 * (s == "Sí").mean()).round(1),
    "% urgente/emergente": pre.groupby(g)["Estado del procedimiento"].apply(lambda s: 100 * s.isin(["Urgente", "Emergente"]).mean()).round(1),
    "Defunción <30 d: Sí": pre.groupby(g)["Defunción < 30 días"].apply(lambda s: int((s == "Sí").sum())),
    "Defunción <30 d: Desconocido": pre.groupby(g)["Defunción < 30 días"].apply(lambda s: int((s == "Desconocido").sum())),
    "Defunción <30 d: conocidos": pre.groupby(g)["Defunción < 30 días"].apply(lambda s: int(s.isin(["Sí", "No"]).sum())),
})
comp_ie["% defunción (sobre total)"] = (100 * comp_ie["Defunción <30 d: Sí"] / comp_ie["n"]).round(1)
comp_ie["% defunción (sobre conocidos)"] = (100 * comp_ie["Defunción <30 d: Sí"] / comp_ie["Defunción <30 d: conocidos"]).round(1)
comp_ie.to_csv(DIR_TABLAS / "01_incluidos_vs_excluidos.csv")
comp_ie"""),
("md", """## 10. Disponibilidad del EuroSCORE (comparador orientativo)"""),
("code", """eu = cohorte.assign(L=a_numero(cohorte["Logístico"]), anio=pd.to_datetime(cohorte["Fecha de cirugía"]).dt.year)
disp = eu.groupby("anio")["L"].agg(disponibles=lambda s: int(s.notna().sum()), total="size")
disp["%"] = (100 * disp.disponibles / disp.total).round(1)
disp.to_csv(DIR_TABLAS / "01_euroscore_disponibilidad.csv")
disp"""),
("md", """## 11. Listado de conciliación para el custodio (restringido)
Se guarda en `data/restringido/conciliacion_custodio.csv` con hoja, fila del Excel y tipo de inconsistencia, para que el custodio de los datos confirme o corrija la fuente. No se imprime ni se distribuye con el repositorio; aquí solo se muestran los conteos."""),
("code", """lista = pd.DataFrame(conciliar).drop_duplicates()
lista.to_csv(DIR_RESTRINGIDO / "conciliacion_custodio.csv", index=False)
lista["inconsistencia"].value_counts().rename("registros").to_frame()"""),
]

NB02 = [
("md", """# 02. Análisis descriptivo de la cohorte analítica (OE1–OE2)

**Objetivo.** Describir la cohorte con denominadores explícitos, la distribución de los predictores candidatos y sus faltantes, sin seleccionar predictores a partir de esta descripción (la lista de candidatos se fijó a priori en el SAP §5–§6).

**Salidas:** `results/tables/02_tabla1.csv`, `02_faltantes_predictores.csv`, `02_correlaciones.csv`; figura `fig_correlaciones.png`.

**Nombres:** eGFR = filtrado glomerular estimado (CKD-EPI 2021); IMC = índice de masa corporal; FEVI = fracción de eyección del ventrículo izquierdo; CEC = circulación extracorpórea; RIC = rango intercuartílico."""),
("code", """import sys, warnings
from pathlib import Path
RAIZ = Path.cwd().parent
sys.path.insert(0, str(RAIZ / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from aki.config import DIR_TABLAS, DIR_PROCESADOS
from aki.variables import derivar, PREDICTORES, CONTINUOS, BINARIOS, ETIQUETAS
from aki import figuras as F
cohorte = pd.read_pickle(DIR_PROCESADOS / "cohorte.pkl")
D = derivar(cohorte).reset_index(drop=True)
# Etiqueta operacional del estrato: «Cirugía valvular» = No no garantiza CRM aislada (ver notebook 01, §7c)
D["grupo_quir"] = D["grupo_quir"].replace({"CRM aislada": "CRM sin valvular registrada"})
D.to_pickle(DIR_PROCESADOS / "analitica.pkl")
print(len(D), "episodios;", int(D.aki_proxy.sum()), "eventos aki_proxy;", int(D.aki_razon.sum()), "eventos aki_razon")"""),
("md", "## 1. Tabla 1: características según aki_proxy"),
("code", """def fmt_cont(s):
    s = s.dropna(); return f"{s.median():.1f} [{s.quantile(.25):.1f}–{s.quantile(.75):.1f}]".replace(".", ",")
def fmt_bin(s):
    s = s.dropna(); return f"{int(s.sum())} ({100*s.mean():.1f})".replace(".", ",")
grupos = {"Total": D, "Sin aki_proxy": D[D.aki_proxy == 0], "Con aki_proxy": D[D.aki_proxy == 1]}
filas = []
for v in PREDICTORES:
    fila = {"Variable": ETIQUETAS[v] + (", mediana [RIC]" if v in CONTINUOS else ", n (%)")}
    for g, d in grupos.items():
        fila[f"{g} (n={len(d)})"] = fmt_cont(d[v]) if v in CONTINUOS else fmt_bin(d[v])
    fila["Faltantes, n"] = int(D[v].isna().sum())
    filas.append(fila)
t1 = pd.DataFrame(filas)
t1.to_csv(DIR_TABLAS / "02_tabla1.csv", index=False)
t1"""),
("md", "## 2. Faltantes de los predictores candidatos por año de cirugía"),
("code", """fp = D.groupby("anio")[PREDICTORES].apply(lambda d: d.isna().mean() * 100).T.round(1)
fp["Total (n)"] = D[PREDICTORES].isna().sum()
fp = fp[fp["Total (n)"] > 0]
fp.to_csv(DIR_TABLAS / "02_faltantes_predictores.csv")
fp"""),
("md", """## 3. Correlación entre predictores (Spearman)
Las correlaciones altas condicionan la interpretación de las atribuciones SHAP (predictores sustitutos)."""),
("code", """corr = D[PREDICTORES].corr(method="spearman")
corr.to_csv(DIR_TABLAS / "02_correlaciones.csv")
fig, ax = plt.subplots(figsize=(7.0, 6.2))
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#dc3c3d"])
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
et = [ETIQUETAS[v] for v in PREDICTORES]
ax.set_xticks(range(len(et))); ax.set_xticklabels(et, rotation=90, fontsize=7.5)
ax.set_yticks(range(len(et))); ax.set_yticklabels(et, fontsize=7.5); ax.grid(False)
for i in range(len(et)):
    for j in range(len(et)):
        if i != j and abs(corr.values[i, j]) >= 0.3:
            ax.text(j, i, f"{corr.values[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=5.8)
cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label("ρ de Spearman")
_ = F.guardar(fig, "fig_correlaciones")
pares = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(key=abs, ascending=False)
pares.head(8).round(2)"""),
("md", "## 4. Prevalencia por año y grupo quirúrgico (descriptivo)"),
("code", """prev = pd.concat({
    "Año": D.groupby("anio").agg(n=("aki_proxy", "size"), eventos=("aki_proxy", "sum"), prev=("aki_proxy", "mean")),
    "Grupo quirúrgico": D.groupby("grupo_quir").agg(n=("aki_proxy", "size"), eventos=("aki_proxy", "sum"), prev=("aki_proxy", "mean")),
    "Sexo": D.groupby("sexo").agg(n=("aki_proxy", "size"), eventos=("aki_proxy", "sum"), prev=("aki_proxy", "mean")),
})
prev["prev"] = (100 * prev["prev"]).round(1)
prev.to_csv(DIR_TABLAS / "02_prevalencias.csv")
prev"""),
]
