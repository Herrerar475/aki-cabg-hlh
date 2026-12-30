"""Fuente del notebook 07: análisis complementarios post hoc."""

CAB = """import sys, warnings, json
from pathlib import Path
RAIZ = Path.cwd().parent
sys.path.insert(0, str(RAIZ / "src")); sys.path.insert(0, str(RAIZ / "scripts"))
warnings.filterwarnings("ignore")
import joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from aki.config import DIR_TABLAS, DIR_PROCESADOS, DIR_MODELOS, DIR_OOF, NOMBRES_MODELO, SEMILLA, N_BOOTSTRAP
from aki.variables import PREDICTORES, CONTINUOS, AUXILIARES, ETIQUETAS
from aki import figuras as F
D = pd.read_pickle(DIR_PROCESADOS / "analitica.pkl")
y = D["aki_proxy"].to_numpy()
X = D[PREDICTORES + AUXILIARES]
print(len(D), "episodios,", int(y.sum()), "eventos")"""

NB07 = [
("md", """# 07. Análisis complementarios (post hoc)

**Objetivo.** Reunir los análisis que no estaban en el plan preespecificado (SAP v1.0) y que se informan como post hoc en la tesis:

1. OR cruda y valor p de cada predictor (Tabla 5 de la tesis).
2. Exploración de los signos de la FEVI y del número de puentes.
3. Línea base solo con eGFR, para medir cuánto aportan los demás predictores.
4. Explicaciones locales de SHAP y LIME lado a lado.
5. Comparación de la interpretabilidad de los tres modelos finales.

Ninguno cambia las reglas del SAP ni los modelos.

**Requisitos:** notebooks 01 a 06 y `scripts/ejecutar_egfr.py`.

**Nombres:** OR = odds ratio, RL = regresión logística regularizada, RF = Random Forest, XGB = XGBoost, OOF = predicción fuera de pliegue."""),
("code", CAB),
("md", """## 1. OR cruda y valor p
OR de una regresión logística univariable con IC 95 % de Wald. En las continuas corresponde al incremento indicado. Valor p: U de Mann-Whitney en las continuas y χ² de Pearson en las binarias (exacta de Fisher si alguna frecuencia esperada es menor que 5)."""),
("code", """INCREMENTO = {"edad": 10, "egfr": 10, "imc": 5, "fevi": 10, "cec_min": 30, "n_puentes": 1}
def or_cruda(d, v):
    s = d[[v, "aki_proxy"]].dropna()
    inc = INCREMENTO.get(v, 1)
    r = sm.Logit(s["aki_proxy"], sm.add_constant(s[v] / inc)).fit(disp=0)
    b, (lo, hi) = r.params[v], r.conf_int().loc[v]
    if v in CONTINUOS:
        p, prueba = stats.mannwhitneyu(s.loc[s.aki_proxy == 1, v], s.loc[s.aki_proxy == 0, v]).pvalue, "Mann-Whitney"
    else:
        t = pd.crosstab(s[v], s["aki_proxy"])
        chi = stats.chi2_contingency(t, correction=False)
        p, prueba = (stats.fisher_exact(t)[1], "Fisher") if chi.expected_freq.min() < 5 else (chi.pvalue, "chi2")
    return {"predictor": ETIQUETAS[v], "incremento": inc, "n": len(s), "OR": np.exp(b), "IC_inf": np.exp(lo),
            "IC_sup": np.exp(hi), "p": p, "prueba": prueba}
t5 = pd.DataFrame([or_cruda(D, v) for v in PREDICTORES])
t5.round(4).to_csv(DIR_TABLAS / "07_tabla5_or_p.csv", index=False)
t5.round(3)"""),
("md", """## 2. Signos de la FEVI y del número de puentes
Asociación cruda del número de puentes en la CRM sin cirugía valvular registrada y reajuste sin penalización de los ocho predictores del modelo final en los episodios con datos completos."""),
("code", """OCHO = ["edad", "sexo_fem", "egfr", "fa_preop", "epoc", "fevi", "cec_min", "n_puentes"]
def ajuste(d, v, inc):
    s = d[OCHO + ["aki_proxy"]].dropna()
    r = sm.Logit(s["aki_proxy"], sm.add_constant(s[OCHO])).fit(disp=0)
    lo, hi = r.conf_int().loc[v]
    return len(s), np.exp(r.params[v] * inc), np.exp(lo * inc), np.exp(hi * inc)
SV = D[D.valvular == 0]
c = or_cruda(SV, "n_puentes")
filas = [("Puentes, OR cruda, CRM sin cirugía valvular", c["n"], c["OR"], c["IC_inf"], c["IC_sup"]),
         ("Puentes, ocho predictores sin penalizar, CRM sin cirugía valvular", *ajuste(SV, "n_puentes", 1)),
         ("FEVI por 10 puntos, ocho predictores sin penalizar, cohorte completa", *ajuste(D, "fevi", 10))]
exp = pd.DataFrame(filas, columns=["análisis", "n", "OR", "IC_inf", "IC_sup"])
exp.round(4).to_csv(DIR_TABLAS / "07_exploracion_fevi_puentes.csv", index=False)
print("FEVI < 30 %:", int((D.fevi < 30).sum()), "de", int(D.fevi.notna().sum()),
      "| rho FEVI y tiempo de CEC:", round(D[["fevi", "cec_min"]].corr(method="spearman").iloc[0, 1], 2))
print("Puentes con y sin cirugía valvular:", D.groupby("valvular").n_puentes.quantile([.25, .5, .75]).unstack().to_dict("index"))
exp.round(2)"""),
("md", """## 3. Línea base solo con eGFR
Misma regresión logística, imputación, particiones y búsqueda que el análisis principal, con el eGFR como único predictor (`scripts/ejecutar_egfr.py`). Las comparaciones son descriptivas: DeLong pareado bilateral e IC 95 % por bootstrap pareado de las predicciones fuera de pliegue fijas."""),
("code", """from aki.evaluacion import cargar_oof, cargar_meta, promedio_por_paciente, por_repeticion, ganancia_dca, umbral_por_pliegue
from aki.metricas import resumen, delong, bootstrap, ic
def cargar(claves):
    pr = {k: promedio_por_paciente(cargar_oof(*c)) for k, c in claves.items()}
    yy = pr[next(iter(pr))]["y"].to_numpy()
    assert all((pr[k]["y"].to_numpy() == yy).all() for k in pr)
    return yy, {k: pr[k]["p"].to_numpy() for k in pr}
def comparar(claves, ref="eGFR"):
    yy, P = cargar(claves)
    reps = bootstrap(yy, P, n=N_BOOTSTRAP, semilla=SEMILLA)
    piv = {met: reps.pivot(index="rep", columns="modelo", values=met) for met in ("AUC", "AUPRC", "Brier", "Brier_esc")}
    filas = []
    for k, p in P.items():
        r = resumen(yy, p)
        f = {"modelo": k, "n": r["n"], "eventos": r["eventos"], "AUC": r["AUC"], "AUC_IC": ic(piv["AUC"][k]),
             "AP": r["AUPRC"], "AP_IC": ic(piv["AUPRC"][k]), "Brier": r["Brier"], "Brier_esc": r["Brier_esc"],
             "Brier_esc_IC": ic(piv["Brier_esc"][k]), "CITL": r["CITL"], "pendiente": r["pendiente"], "ICI": r["ICI"]}
        if k != ref:
            d = delong(yy, p, P[ref])
            f.update({"dAUC": d["delta"], "dAUC_IC": ic(piv["AUC"][k] - piv["AUC"][ref]), "p_bilateral": d["p_bilateral"],
                      "dAP": r["AUPRC"] - resumen(yy, P[ref])["AUPRC"], "dAP_IC": ic(piv["AUPRC"][k] - piv["AUPRC"][ref]),
                      "dBrier_esc": r["Brier_esc"] - resumen(yy, P[ref])["Brier_esc"],
                      "dBrier_esc_IC": ic(piv["Brier_esc"][k] - piv["Brier_esc"][ref])})
        filas.append(f)
    return yy, P, pd.DataFrame(filas)
y1, P1, base_ppal = comparar({"eGFR": ("egfr_principal", "RL"), "RL": ("principal", "RL"), "RF": ("principal", "RF"), "XGB": ("principal", "XGB")})
_, _, base_s1 = comparar({"eGFR": ("egfr_s1_razon", "RL"), "RL": ("s1_razon", "RL"), "RF": ("s1_razon", "RF"), "XGB": ("s1_razon", "XGB")})
base_egfr = pd.concat([base_ppal.assign(desenlace="aki_proxy"), base_s1.assign(desenlace="aki_razon")])
base_egfr.to_csv(DIR_TABLAS / "07_linea_base_egfr.csv", index=False)
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220)
base_egfr"""),
("code", """rep = por_repeticion(cargar_oof("egfr_principal", "RL"))
print("Por repetición: AUC", rep.AUC.mean().round(3), "±", rep.AUC.std().round(3), "| pendiente", rep.pendiente.mean().round(3), "±", rep.pendiente.std().round(3))
met = cargar_meta("egfr_principal", "RL"); par = met.params.map(json.loads)
print("Splines elegidos en", 100 * par.map(lambda q: q["spline__spl"] != "passthrough").mean(), "% de las particiones | C mediana", par.map(lambda q: q["modelo__C"]).median().round(3))
print(umbral_por_pliegue(cargar_oof("egfr_principal", "RL")))
g = ganancia_dca(y1, P1, umbrales=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
# diferencia de beneficio neto RL completa menos eGFR, con IC 95 % por bootstrap pareado
rng = np.random.default_rng(SEMILLA); i1, i0 = np.where(y1 == 1)[0], np.where(y1 == 0)[0]
bn = lambda yb, pb, t: (((pb >= t) & (yb == 1)).sum() - ((pb >= t) & (yb == 0)).sum() * t / (1 - t)) / len(yb)
filas = []
U = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
B = {t: [] for t in U}
for _ in range(N_BOOTSTRAP):
    ix = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
    for t in U: B[t].append(bn(y1[ix], P1["RL"][ix], t) - bn(y1[ix], P1["eGFR"][ix], t))
for t in U:
    filas.append({"umbral": t, "bn_eGFR": bn(y1, P1["eGFR"], t), "bn_RL": bn(y1, P1["RL"], t),
                  "diferencia": bn(y1, P1["RL"], t) - bn(y1, P1["eGFR"], t),
                  "IC_inf": np.quantile(B[t], .025), "IC_sup": np.quantile(B[t], .975)})
dca_egfr = pd.DataFrame(filas); dca_egfr.to_csv(DIR_TABLAS / "07_dca_egfr.csv", index=False)
display(g.pivot(index="umbral", columns="modelo", values="ganancia").round(4)); dca_egfr.round(4)"""),
("md", """El eGFR también puede usarse como puntaje directo, sin ajustar ningún modelo: a menor eGFR, mayor riesgo. Ese AUC no tiene parámetros que sobreajustar y sirve de referencia adicional. Se calcula en los episodios con eGFR disponible."""),
("code", """con = D["egfr"].notna().to_numpy()
yc, crudo, rl = y[con], -D["egfr"].to_numpy()[con], P1["RL"][con]
assert (y1 == y).all()
from sklearn.metrics import roc_auc_score
d = delong(yc, rl, crudo)
rb = bootstrap(yc, {"crudo": stats.rankdata(crudo) / (len(crudo) + 1), "RL": rl}, n=N_BOOTSTRAP, semilla=SEMILLA).pivot(index="rep", columns="modelo", values="AUC")
egfr_directo = pd.DataFrame([{"n": int(con.sum()), "eventos": int(yc.sum()), "AUC eGFR directo": d["AUC_b"], "IC_inf": rb.crudo.quantile(.025), "IC_sup": rb.crudo.quantile(.975),
    "AUC RL": d["AUC_a"], "dAUC": d["delta"], "dAUC_inf": (rb.RL - rb.crudo).quantile(.025), "dAUC_sup": (rb.RL - rb.crudo).quantile(.975), "p_bilateral": d["p_bilateral"],
    "AUC eGFR directo, aki_razon": roc_auc_score(D["aki_razon"].to_numpy()[con], crudo)}])
egfr_directo.to_csv(DIR_TABLAS / "07_egfr_directo.csv", index=False); egfr_directo.T"""),
("md", """## 4. SHAP y LIME lado a lado
Cuatro casos del notebook 06. SHAP reparte la diferencia entre la probabilidad del episodio y el valor base. LIME muestra los pesos de un modelo lineal local sobre condiciones discretizadas (por ejemplo, eGFR ≤ 63,5). Ambos se expresan en puntos porcentuales, pero no miden lo mismo: solo son comparables el signo y el orden."""),
("code", """from aki.explicabilidad import valores_shap, importancia, lime_estabilidad, etiqueta
fin = {m: joblib.load(DIR_MODELOS / f"final_{m}.joblib")["modelo"] for m in ["RL", "RF", "XGB"]}
SH = {m: valores_shap(m, fin[m], X) for m in fin}
pm = promedio_por_paciente(cargar_oof("principal", "RL")); u = pm["umbral"].median()
pos, neg = pm[pm.y == 1], pm[pm.y == 0]
casos = {"VP de mayor riesgo": pos.p.idxmax(), "FN de menor riesgo": pos.p.idxmin(),
         "Caso cercano al umbral": (pm.p - u).abs().idxmin(), "VN típico": (neg.p - neg.p.median()).abs().idxmin()}
LM = {m: lime_estabilidad(m, fin[m], X, casos) for m in fin}
previo = pd.read_csv(DIR_TABLAS / "06_lime_explicaciones.csv") if (DIR_TABLAS / "06_lime_explicaciones.csv").exists() else None
if previo is not None:
    assert np.allclose(previo.peso, LM["RL"][0].peso), "LIME no coincide con el notebook 06"
    print("LIME de la RL idéntico al del notebook 06")"""),
("code", """import re
SI_NO = {"fa_preop": ("Sin FA preoperatoria", "Con FA preoperatoria"), "sexo_fem": ("Sexo masculino", "Sexo femenino"), "epoc": ("Sin EPOC", "Con EPOC")}
CORTO = {"egfr": "eGFR", "cec_min": "Tiempo de CEC (min)", "n_puentes": "N.º de puentes", "fevi": "FEVI (%)", "edad": "Edad (años)"}
def num(t):
    x = float(t); return f"{x:.0f}" if x == int(x) else f"{x:.1f}".replace(".", ",")
def regla(r, v):
    if v in SI_NO: return SI_NO[v][0 if "<= 0" in r else 1]
    r = re.sub(r"\\d+\\.\\d+", lambda m: num(m.group()), r).replace("<=", "≤").replace(v, CORTO.get(v, etiqueta(v)))
    return r
def valor(v, x):
    if v in SI_NO: return SI_NO[v][int(round(x))]
    return f"{CORTO.get(v, etiqueta(v))} = {num(x) if v != 'egfr' else f'{x:.1f}'.replace('.', ',')}"
sv, base, Z, U_ = SH["RL"]
ROJO, AZUL = "#dc3c3d", "#1757ac"
fig, axs = plt.subplots(4, 2, figsize=(8.6, 8.8))
for (etq, i), (a1, a2) in zip(casos.items(), axs):
    s = sv.loc[i].sort_values(key=abs, ascending=False).head(5)[::-1]
    a1.barh([valor(v, U_.loc[i, v]) for v in s.index], s.values * 100, color=[ROJO if q > 0 else AZUL for q in s.values], height=0.6)
    l = LM["RL"][0]; l = l[l.caso == etq].sort_values("peso", key=abs, ascending=False)[::-1]
    a2.barh([regla(r, v) for r, v in zip(l.regla, l.variable)], l.peso * 100, color=[ROJO if q > 0 else AZUL for q in l.peso], height=0.6)
    pf = float(fin["RL"].predict_proba(X.loc[[i]])[:, 1][0])
    a1.set_title(f"SHAP. {etq}", fontsize=9, loc="left", weight="bold")
    a2.set_title("LIME", fontsize=9, loc="left", weight="bold")
    a2.text(1.0, 1.03, f"p OOF = {pm.loc[i, 'p']:.2f}, p modelo final = {pf:.2f}".replace("0.", "0,"), transform=a2.transAxes, ha="right", fontsize=7.8, color="#444444")
    for a in (a1, a2):
        a.axvline(0, color="#666666", lw=0.7); a.tick_params(labelsize=7.8); a.grid(axis="y", visible=False); a.margins(x=0.08)
axs[3, 0].set_xlabel("Contribución SHAP (puntos porcentuales)", fontsize=8.5)
axs[3, 1].set_xlabel("Peso local de LIME (puntos porcentuales)", fontsize=8.5)
fig.tight_layout(h_pad=1.4, w_pad=1.6)
_ = F.guardar(fig, "fig_shap_lime_local")
comp = []
for etq, i in casos.items():
    l = LM["RL"][0]; l = l[l.caso == etq].set_index("variable").peso
    s = sv.loc[i]; top = s.abs().sort_values(ascending=False).head(5).index
    com = [v for v in l.index if v in s.index]
    comp.append({"caso": etq, "R1_SHAP": etiqueta(top[0]), "R1_LIME": etiqueta(l.abs().idxmax()), "comunes_top5": len(set(top) & set(l.index)),
                 "mismo_signo": int(sum(np.sign(s[v]) == np.sign(l[v]) for v in com)), "comparadas": len(com)})
comp = pd.DataFrame(comp); comp.to_csv(DIR_TABLAS / "07_shap_lime_comparacion.csv", index=False); comp"""),
("md", """## 5. Interpretabilidad de los tres modelos finales
Se comparan la estructura del modelo, la forma de obtener una explicación y cuatro medidas calculadas: concentración de la importancia SHAP, concordancia de la jerarquía con la RL, estabilidad de LIME y coincidencia entre SHAP y LIME en los mismos cuatro casos."""),
("code", """imp = {m: importancia(SH[m][0]).reindex(PREDICTORES).fillna(0) for m in SH}
rf, xg = fin["RF"].named_steps["modelo"], fin["XGB"].named_steps["modelo"]
hojas_rf = [t.get_n_leaves() for t in rf.estimators_]
tx = xg.get_booster().trees_to_dataframe(); hojas_xg = tx[tx.Feature == "Leaf"].groupby("Tree").size()
estructura = {"RL": {"árboles": 0, "hojas o coeficientes": len(SH["RL"][0].columns) + 1, "profundidad": 0},
              "RF": {"árboles": len(hojas_rf), "hojas o coeficientes": int(sum(hojas_rf)), "profundidad": max(t.get_depth() for t in rf.estimators_)},
              "XGB": {"árboles": int(tx.Tree.nunique()), "hojas o coeficientes": int(hojas_xg.sum()), "profundidad": int(xg.max_depth)}}
filas = []
for m in SH:
    s = SH[m][0]; l, e = LM[m]
    coinc = [len(set(s.loc[i].abs().sort_values(ascending=False).head(5).index) & set(l[l.caso == q].variable)) /
             len(set(s.loc[i].abs().sort_values(ascending=False).head(5).index) | set(l[l.caso == q].variable)) for q, i in casos.items()]
    un = [v for v in PREDICTORES if imp[m][v] > 0 or imp["RL"][v] > 0]
    usados = int((s.abs().max() > 1e-6).sum())
    filas.append({"modelo": m, **estructura[m], "predictores retenidos": s.shape[1], "predictores con SHAP no nulo": usados,
                  "% importancia SHAP en 3 predictores": 100 * imp[m].nlargest(3).sum() / imp[m].sum(),
                  "tres primeros": ", ".join(etiqueta(v) for v in imp[m].nlargest(3).index),
                  "rho jerarquía vs RL": stats.spearmanr(imp[m][un], imp["RL"][un])[0],
                  "Jaccard LIME medio": e.jaccard_medio.mean(), "Jaccard LIME mínimo": e.jaccard_min.min(),
                  "coincidencia SHAP-LIME media": float(np.mean(coinc)),
                  "error aditividad máx": float(np.abs(SH[m][1] + s.sum(axis=1) - fin[m].predict_proba(X)[:, 1]).max())})
inter = pd.DataFrame(filas); inter.to_csv(DIR_TABLAS / "07_interpretabilidad.csv", index=False)
inter.T"""),
]
