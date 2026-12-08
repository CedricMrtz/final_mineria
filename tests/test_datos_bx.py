import pandas as pd

from mineria_final.datos_bx import caracteristicas_usuarios, extraer_pais


def test_extraer_pais():
    ubic = pd.Series(["nyc, new york, usa", "madrid, , spain"])
    assert extraer_pais(ubic).tolist() == ["usa", "spain"]


def test_caracteristicas_usuarios():
    detalle = pd.DataFrame({"Age": [20, 30], "count": [5, 6], "mean": [8.0, 7.9]})
    X, y = caracteristicas_usuarios(detalle)
    assert list(X.columns) == ["Age", "count"]
    assert y.tolist() == ["Generoso", "Exigente"]
