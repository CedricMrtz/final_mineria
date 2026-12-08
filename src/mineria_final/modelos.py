import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler


def entrenar_knn(X, y, k=5, semilla=42):
    X_ent, X_pru, y_ent, y_pru = train_test_split(
        X, y, test_size=0.3, random_state=semilla, stratify=y
    )
    escalador = StandardScaler().fit(X_ent)
    modelo = KNeighborsClassifier(n_neighbors=k)
    modelo.fit(escalador.transform(X_ent), y_ent)
    exactitud = accuracy_score(y_pru, modelo.predict(escalador.transform(X_pru)))
    return modelo, exactitud


def agrupar_kmeans(X, n_grupos=3, semilla=42):
    escalador = StandardScaler().fit(X)
    modelo = KMeans(n_clusters=n_grupos, n_init=10, random_state=semilla)
    modelo.fit(escalador.transform(X))
    return modelo.labels_, modelo.inertia_


def curva_codo(X, valores_k=range(1, 9), semilla=42) -> dict[int, float]:
    return {k: agrupar_kmeans(X, n_grupos=k, semilla=semilla)[1] for k in valores_k}


def usuarios_parecidos(matriz, fila, k=10, excluir=None) -> pd.Series:
    """Los k usuarios con gustos más parecidos a `fila` (similitud coseno, 1 = idénticos)."""
    modelo = NearestNeighbors(n_neighbors=min(k + 1, len(matriz)), metric="cosine")
    modelo.fit(matriz.values)
    distancias, indices = modelo.kneighbors([fila.values])
    similitud = pd.Series(1 - distancias[0], index=matriz.index[indices[0]])
    return similitud.drop(excluir, errors="ignore").head(k)


def recomendar_libros(matriz, usuario, k=10, n=5, fila=None) -> pd.DataFrame:
    """Recomienda n libros que el usuario no ha leído, según lo que calificaron sus k vecinos.

    El puntaje de un libro es la suma de las notas de los vecinos ponderadas por su
    similitud: pesa más lo que le gustó a alguien muy parecido y a muchos vecinos.
    """
    fila = matriz.loc[usuario] if fila is None else fila
    similitud = usuarios_parecidos(matriz, fila, k, excluir=usuario)
    notas = matriz.loc[similitud.index]

    resultado = pd.DataFrame({
        "puntaje": notas.T @ similitud,
        "vecinos": (notas > 0).sum(),
        "nota_media": notas.where(notas > 0).mean(),
    })
    resultado = resultado[(fila == 0) & (resultado["vecinos"] > 0)]
    return resultado.sort_values(["puntaje", "vecinos"], ascending=False).head(n)


def libros_similares(matriz, titulo, k=5) -> pd.Series:
    """Libros calificados por los mismos usuarios que `titulo` ("quien leyó esto también leyó")."""
    libros = matriz.T
    return usuarios_parecidos(libros, libros.loc[titulo], k, excluir=titulo)


def recomendar_populares(matriz, fila, n=5) -> pd.Index:
    """Línea base sin kNN: los n libros más calificados que el usuario no ha leído."""
    populares = (matriz > 0).sum().sort_values(ascending=False)
    return populares[fila == 0].head(n).index


def tasa_acierto(matriz, k=10, n=10, muestra=200, semilla=42, populares=False) -> float:
    """Oculta el libro mejor calificado de cada usuario y mide cuántas veces aparece en su top n.

    Con populares=True evalúa la línea base en lugar del kNN.
    """
    usuarios = matriz.sample(min(muestra, len(matriz)), random_state=semilla).index
    aciertos = 0
    for usuario in usuarios:
        fila = matriz.loc[usuario].copy()
        oculto = fila.idxmax()
        fila[oculto] = 0
        if populares:
            recomendados = recomendar_populares(matriz, fila, n)
        else:
            recomendados = recomendar_libros(matriz, usuario, k, n, fila=fila).index
        aciertos += oculto in recomendados
    return aciertos / len(usuarios)
