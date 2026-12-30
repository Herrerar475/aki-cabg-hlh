"""Genera los notebooks .ipynb a partir de las fuentes scripts/nb_*.py."""
import sys
from pathlib import Path
import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

NOMBRES = {
    "NB01": "01_auditoria_y_cohorte.ipynb", "NB02": "02_descriptivo.ipynb",
    "NB03": "03_preprocesamiento_y_fuga.ipynb", "NB04": "04_modelamiento_cv_anidada.ipynb",
    "NB05": "05_evaluacion.ipynb", "NB06": "06_explicabilidad.ipynb", "NB07": "07_analisis_complementarios.ipynb",
}


def escribir(celdas, destino):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(t) if k == "md" else nbf.v4.new_code_cell(t) for k, t in celdas]
    nbf.write(nb, destino)


if __name__ == "__main__":
    import importlib
    for modulo in sys.argv[1:]:
        m = importlib.import_module(modulo)
        for nombre, archivo in NOMBRES.items():
            if hasattr(m, nombre):
                escribir(getattr(m, nombre), RAIZ / "notebooks" / archivo)
                print("escrito", archivo)
