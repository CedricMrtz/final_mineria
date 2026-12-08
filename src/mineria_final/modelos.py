from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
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
    """Inercia de k-means para cada número de grupos (método del codo)."""
    return {k: agrupar_kmeans(X, n_grupos=k, semilla=semilla)[1] for k in valores_k}
