from pathlib import Path

import pandas as pd


def cargar_datos(ruta: str | Path, sep: str = ",") -> pd.DataFrame:
    return pd.read_csv(ruta, sep=sep).drop_duplicates()
