from mineria_final.algoritmos import get_length, kmeans, knn


def test_get_length():
    assert get_length(0, 0, 3, 4) == 5


def test_knn_elige_la_etiqueta_mayoritaria():
    data = [["A", 0, 0], ["A", 1, 0], ["A", 0, 1], ["B", 10, 10], ["B", 11, 10]]
    assert knn(data, [0.5, 0.5], k=3) == "A"
    assert knn(data, [10, 11], k=2) == "B"


def test_kmeans_separa_dos_grupos():
    data = [[0, 0], [0, 1], [10, 10], [10, 11]]
    centroides, grupos = kmeans(data, [[0, 0], [10, 10]])
    assert centroides == [[0, 0.5], [10, 10.5]]
    assert sorted(len(g) for g in grupos) == [2, 2]
