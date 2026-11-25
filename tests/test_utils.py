import pandas as pd

from mineria_final.utils import cargar_datos

def test_cargar_datos_elimina_duplicados(tmp_path):
    ruta = tmp_path / "datos.csv"
    pd.DataFrame({"a":[1,1,2]}).to_csv(ruta, index=False)
    assert len(cargar_datos(ruta)) == 2