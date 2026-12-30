"""Figuras de la tesis (estáticas, 300 dpi, aptas para impresión).

Convenciones de visualización:
- Paleta categórica validada para los tres modelos (config.COLORES), con
  codificación secundaria por estilo de línea (config.ESTILOS), porque dos
  tonos quedan bajo 3:1 de contraste sobre fondo blanco.
- Un solo eje Y por gráfico; grilla y ejes recesivos; textos en tinta neutra.
- Leyenda siempre presente con dos o más series.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess  # noqa: E402

from .config import COLORES, DIR_FIGURAS, ESTILOS, NOMBRES_MODELO  # noqa: E402

TINTA, TINTA2, GRILLA = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 9.5, "axes.edgecolor": TINTA2,
    "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRILLA, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "axes.axisbelow": True, "savefig.bbox": "tight", "lines.linewidth": 1.6,
})


_DEC = __import__("re").compile(r"^[\u2212\-]?\d+\.\d+$")


def _coma_decimal(fig):
    """Convierte las etiquetas numéricas de los ejes a coma decimal (convención en español)."""
    fig.canvas.draw()
    for ax in fig.axes:
        xl, yl = ax.get_xlim(), ax.get_ylim()
        for eje in (ax.xaxis, ax.yaxis):
            etiquetas = [t.get_text() for t in eje.get_ticklabels()]
            if any(_DEC.match(e) for e in etiquetas):
                eje.set_ticks(eje.get_ticklocs())
                eje.set_ticklabels([e.replace(".", ",") if _DEC.match(e) else e for e in etiquetas])
        ax.set_xlim(xl)
        ax.set_ylim(yl)


def guardar(fig, nombre):
    _coma_decimal(fig)
    ruta = DIR_FIGURAS / f"{nombre}.png"
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def roc(y, probs: dict, aucs: dict, nombre="fig_roc"):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=TINTA2, lw=0.8, ls=(0, (2, 2)), label="Azar (AUC 0,50)")
    for m, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=COLORES[m], ls=ESTILOS[m],
                label=f"{NOMBRES_MODELO[m]} (AUC {aucs[m]:.3f})".replace(".", ","))
    ax.set_xlabel("1 − especificidad"); ax.set_ylabel("Sensibilidad")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8.5)
    return guardar(fig, nombre)


def calibracion(y, probs: dict, nombre="fig_calibracion", maximo=0.6):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, maximo], [0, maximo], color=TINTA2, lw=0.8, ls=(0, (2, 2)), label="Calibración perfecta")
    for m, p in probs.items():
        orden = np.argsort(p)
        suav = lowess(y, p, frac=2 / 3, it=0, return_sorted=False)
        ax.plot(np.asarray(p)[orden], suav[orden], color=COLORES[m], ls=ESTILOS[m], label=NOMBRES_MODELO[m])
        cortes = np.quantile(p, np.linspace(0, 1, 11))
        grupo = np.clip(np.searchsorted(cortes, p, side="right") - 1, 0, 9)
        px = [np.mean(np.asarray(p)[grupo == g]) for g in range(10)]
        py = [np.mean(np.asarray(y)[grupo == g]) for g in range(10)]
        ax.scatter(px, py, s=16, color=COLORES[m], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xlim(0, maximo); ax.set_ylim(0, maximo)
    ax.set_xlabel("Probabilidad predicha"); ax.set_ylabel("Proporción observada de aki_proxy")
    ax.legend(loc="upper left", fontsize=8.5)
    return guardar(fig, nombre)


def dca(tabla, nombre="fig_dca", rango=(0.05, 0.30)):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    base = tabla[tabla.modelo == tabla.modelo.iloc[0]]
    ax.axvspan(*rango, color="#f2f2f2", zorder=0, lw=0)
    ax.plot(base.umbral, base.bn_todos, color=TINTA2, lw=1.0, label="Tratar a todos")
    ax.plot(base.umbral, base.bn_ninguno, color=TINTA, lw=1.0, ls=(0, (1, 1)), label="No tratar a nadie")
    for m, d in tabla.groupby("modelo", sort=False):
        ax.plot(d.umbral, d.bn_modelo, color=COLORES[m], ls=ESTILOS[m], label=NOMBRES_MODELO[m])
    ymax = max(0.02, base.bn_todos.max() * 1.15)
    ax.set_ylim(-0.02, ymax); ax.set_xlim(0, 0.5)
    ax.set_xlabel("Umbral de probabilidad"); ax.set_ylabel("Beneficio neto")
    ax.text(rango[0] + 0.005, ymax * 0.95, "rango preespecificado", fontsize=7.5, color=TINTA2, va="top")
    ax.legend(loc="upper right", fontsize=8.5)
    return guardar(fig, nombre)


def bosque(tabla, nombre="fig_subgrupos"):
    """Gráfico de bosque del AUC por subgrupo y modelo."""
    estratos = list(dict.fromkeys(tabla.estrato))
    modelos = list(dict.fromkeys(tabla.modelo))
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(estratos) * len(modelos) / 1.6 + 1.2))
    y0, ticks, etiquetas = 0, [], []
    for e in estratos:
        d = tabla[tabla.estrato == e]
        for k, m in enumerate(modelos):
            r = d[d.modelo == m].iloc[0]
            yy = y0 + k * 0.28
            ax.plot([r.IC_inf, r.IC_sup], [yy, yy], color=COLORES[m], lw=1.2)
            ax.scatter([r.AUC], [yy], color=COLORES[m], s=18, zorder=3,
                       label=NOMBRES_MODELO[m] if e == estratos[0] else None)
        ticks.append(y0 + 0.28); etiquetas.append(f"{e}  (n={int(r.n)}; eventos={int(r.eventos)})")
        y0 += 1.2
    ax.axvline(0.5, color=TINTA2, lw=0.8, ls=(0, (2, 2)))
    ax.set_yticks(ticks); ax.set_yticklabels(etiquetas, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlabel("AUC-ROC (IC 95 % bootstrap)"); ax.set_xlim(0.3, 1.0)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8, ncol=1)
    return guardar(fig, nombre)


def curvas_aprendizaje(tabla, nombre="fig_curvas_aprendizaje"):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for m, d in tabla.groupby("modelo", sort=False):
        ax.plot(d.n_entrenamiento, d.auc_val_media, color=COLORES[m], ls=ESTILOS[m], marker="o", ms=4,
                label=f"{NOMBRES_MODELO[m]} — validación")
        ax.fill_between(d.n_entrenamiento, d.auc_val_media - d.auc_val_de, d.auc_val_media + d.auc_val_de,
                        color=COLORES[m], alpha=0.12, lw=0)
        ax.plot(d.n_entrenamiento, d.auc_entr_media, color=COLORES[m], ls=ESTILOS[m], lw=0.9, alpha=0.6,
                label=f"{NOMBRES_MODELO[m]} — entrenamiento")
    ax.set_xlabel("Episodios de entrenamiento"); ax.set_ylabel("AUC-ROC")
    ax.legend(fontsize=7.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    return guardar(fig, nombre)
