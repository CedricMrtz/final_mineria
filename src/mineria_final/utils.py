from pathlib import Path
import pandas as pd

def cargar_datos(ruta : str | Path, sep: str = "'") -> pd.DataFrame:
    """Lee un CSV y elimina filas duplicadas."""
    return pd.read_csv(ruta, sep = sep).drop_duplicates()
