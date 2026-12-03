"""Carga y preparación del dataset Book-Crossing (data/raw/BX-*.csv)."""

from pathlib import Path

import pandas as pd

RUTA_RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
_OPCIONES_CSV = dict(sep=";", encoding="latin-1", on_bad_lines="skip")


def leer_bx(nombre: str, ruta: str | Path = RUTA_RAW) -> pd.DataFrame:
    """Lee uno de los CSV de Book-Crossing, por ejemplo "BX-Users.csv"."""
    return pd.read_csv(Path(ruta) / nombre, **_OPCIONES_CSV)


def resumen_usuarios(ruta: str | Path = RUTA_RAW) -> pd.DataFrame:
    """Por usuario: número de calificaciones (count), promedio (mean) y edad (Age).

    Solo considera calificaciones explícitas (> 0), usuarios con entre 5 y 100
    calificaciones y edades entre 10 y 90 años.
    """
    ratings = leer_bx("BX-Book-Ratings.csv", ruta)
    usuarios = leer_bx("BX-Users.csv", ruta)

    ratings = ratings[ratings["Book-Rating"] > 0]
    resumen = ratings.groupby("User-ID")["Book-Rating"].agg(["count", "mean"]).reset_index()
    detalle = resumen.merge(usuarios[["User-ID", "Age"]], on="User-ID")
    return detalle[detalle["count"].between(5, 100) & detalle["Age"].between(10, 90)]


def transacciones_titulos(ruta: str | Path = RUTA_RAW) -> list[set]:
    """Una canasta por usuario con los títulos que calificó."""
    ratings = leer_bx("BX-Book-Ratings.csv", ruta)
    libros = leer_bx("BX_Books.csv", ruta)
    detalle = ratings.merge(libros[["ISBN", "Book-Title"]], on="ISBN")
    return detalle.groupby("User-ID")["Book-Title"].apply(set).tolist()


def transacciones_autores(ruta: str | Path = RUTA_RAW) -> list[set]:
    """Una canasta por usuario con los autores que leyó (nombres normalizados)."""
    ratings = leer_bx("BX-Book-Ratings.csv", ruta)
    libros = leer_bx("BX_Books.csv", ruta)
    detalle = ratings.merge(libros[["ISBN", "Book-Author"]], on="ISBN")

    detalle["Book-Author"] = detalle["Book-Author"].astype(str).str.strip().str.lower()
    basura = {"", "nan", "none", "null", "not applicable (na )"}
    detalle = detalle[~detalle["Book-Author"].isin(basura)]

    return detalle.groupby("User-ID")["Book-Author"].apply(set).tolist()
