from mineria_final.modelos import cargar_iris, entrenar_knn

def test_exactitud_en_rango():
    X, y = cargar_iris()
    _, exactitud = entrenar_knn(X,y,k=5)
    assert 0 <= exactitud <= 1