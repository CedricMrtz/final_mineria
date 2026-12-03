"""Implementaciones propias de kNN y k-means en dos dimensiones."""

from collections import Counter


def get_length(x, y, xq, yq) -> float:
    """Distancia euclidiana entre (x, y) y (xq, yq)."""
    return ((x - xq) ** 2 + (y - yq) ** 2) ** 0.5


def get_majority(etiquetas) -> str:
    """Etiqueta más frecuente."""
    return Counter(etiquetas).most_common(1)[0][0]


def vecinos_cercanos(data, new_coord, k=5) -> list[tuple[float, str]]:
    """Los k puntos más cercanos a new_coord como (distancia, etiqueta).

    Cada elemento de data es [etiqueta, x, y].
    """
    top = [float("inf")] * k
    top_name = [None] * k
    for etiqueta, x, y in data:
        distancia = get_length(x, y, new_coord[0], new_coord[1])
        n = top.index(max(top))
        if distancia < top[n]:
            top[n] = distancia
            top_name[n] = etiqueta
    return sorted(zip(top, top_name))


def knn(data, new_coord, k=5) -> str:
    """Clasifica new_coord con la etiqueta mayoritaria de sus k vecinos."""
    return get_majority([etiqueta for _, etiqueta in vecinos_cercanos(data, new_coord, k)])


def get_centroide(grupo) -> list:
    """Punto promedio de un grupo de puntos [x, y]."""
    x = sum(p[0] for p in grupo) / len(grupo)
    y = sum(p[1] for p in grupo) / len(grupo)
    return [x, y]


def kmeans(data, centroides) -> tuple[list, list]:
    """Agrupa los puntos [x, y] de data partiendo de los centroides dados.

    Devuelve (centroides finales, grupos).
    """
    while True:
        grupos = [[] for _ in centroides]
        for punto in data:
            distancias = [get_length(punto[0], punto[1], c[0], c[1]) for c in centroides]
            grupos[distancias.index(min(distancias))].append(punto)
        # Un grupo vacío conserva su centroide anterior.
        nuevos = [get_centroide(g) if g else c for g, c in zip(grupos, centroides)]
        if nuevos == centroides:
            return centroides, grupos
        centroides = nuevos
