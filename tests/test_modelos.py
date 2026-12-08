import pandas as pd

from mineria_final.modelos import agrupar_kmeans, curva_codo, entrenar_knn

X = pd.DataFrame({"a": [0, 0, 1, 1, 10, 10, 11, 11] * 3, "b": [0, 1, 0, 1, 10, 11, 10, 11] * 3})
y = (["x"] * 4 + ["z"] * 4) * 3


def test_exactitud_en_rango():
    _, exactitud = entrenar_knn(X, y, k=3)
    assert 0 <= exactitud <= 1


def test_agrupar_kmeans_separa_grupos():
    etiquetas, _ = agrupar_kmeans(X, n_grupos=2)
    assert len(set(etiquetas[:4])) == 1 and etiquetas[0] != etiquetas[4]


def test_curva_codo_decrece():
    inercias = curva_codo(X, valores_k=range(1, 4))
    assert inercias[1] > inercias[2] >= inercias[3]
