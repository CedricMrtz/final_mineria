import pandas as pd

from mineria_final.utils import cargar_datos


def test_cargar_datos_elimina_duplicados(tmp_path):
    ruta = tmp_path / "datos.csv"
    pd.DataFrame({"a": [1, 1, 2]}).to_csv(ruta, index=False)
    assert len(cargar_datos(ruta)) == 2


def test_cargar_datos_separa_columnas_por_coma(tmp_path):
    ruta = tmp_path / "datos.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(ruta, index=False)
    assert list(cargar_datos(ruta).columns) == ["a", "b"]
