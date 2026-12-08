from collections import Counter


def get_length(x, y, xq, yq) -> float:
    return ((x - xq) ** 2 + (y - yq) ** 2) ** 0.5


def get_majority(etiquetas) -> str:
    return Counter(etiquetas).most_common(1)[0][0]


def vecinos_cercanos(data, new_coord, k=5) -> list[tuple[float, str]]:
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
    return get_majority([etiqueta for _, etiqueta in vecinos_cercanos(data, new_coord, k)])


def get_centroide(grupo) -> list:
    x = sum(p[0] for p in grupo) / len(grupo)
    y = sum(p[1] for p in grupo) / len(grupo)
    return [x, y]


def kmeans(data, centroides) -> tuple[list, list]:
    while True:
        grupos = [[] for _ in centroides]
        for punto in data:
            distancias = [get_length(punto[0], punto[1], c[0], c[1]) for c in centroides]
            grupos[distancias.index(min(distancias))].append(punto)
        nuevos = [get_centroide(g) if g else c for g, c in zip(grupos, centroides)]
        if nuevos == centroides:
            return centroides, grupos
        centroides = nuevos
