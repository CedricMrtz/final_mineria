from pathlib import Path

import pandas as pd

RUTA_DATA = Path(__file__).resolve().parents[2] / "data"
RUTA_RAW = RUTA_DATA / "raw"
RUTA_PROCESSED = RUTA_DATA / "processed"
_OPCIONES_CSV = dict(sep=";", encoding="latin-1", on_bad_lines="skip")


def leer_bx(nombre: str, ruta: str | Path = RUTA_RAW) -> pd.DataFrame:
    return pd.read_csv(Path(ruta) / nombre, **_OPCIONES_CSV)


def resumen_usuarios(ruta: str | Path = RUTA_RAW) -> pd.DataFrame:
    ratings = leer_bx("BX-Book-Ratings.csv", ruta)
    usuarios = leer_bx("BX-Users.csv", ruta)

    ratings = ratings[ratings["Book-Rating"] > 0]
    resumen = ratings.groupby("User-ID")["Book-Rating"].agg(["count", "mean"]).reset_index()
    detalle = resumen.merge(usuarios[["User-ID", "Age"]], on="User-ID")
    return detalle[detalle["count"].between(5, 100) & detalle["Age"].between(10, 90)]


def extraer_pais(ubicacion: pd.Series) -> pd.Series:
    return ubicacion.str.split(",").str[-1].str.strip()


def caracteristicas_usuarios(detalle: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = detalle[["Age", "count"]]
    y = (detalle["mean"] >= 8).map({True: "Generoso", False: "Exigente"}).rename("clase")
    return X, y


def calificaciones_con_titulo(ruta: str | Path = RUTA_RAW) -> pd.DataFrame:
    ratings = leer_bx("BX-Book-Ratings.csv", ruta)
    libros = leer_bx("BX_Books.csv", ruta)
    ratings = ratings[ratings["Book-Rating"] > 0]
    return ratings.merge(libros[["ISBN", "Book-Title"]], on="ISBN")


def matriz_usuario_libro(
    calificaciones: pd.DataFrame, min_por_libro: int = 20, min_por_usuario: int = 20
) -> pd.DataFrame:
    """Tabla usuarios x libros con la nota de cada uno (0 = no lo calificó)."""
    por_libro = calificaciones.groupby("Book-Title")["User-ID"].transform("size")
    calificaciones = calificaciones[por_libro >= min_por_libro]
    por_usuario = calificaciones.groupby("User-ID")["Book-Title"].transform("size")
    calificaciones = calificaciones[por_usuario >= min_por_usuario]
    return calificaciones.pivot_table(
        index="User-ID", columns="Book-Title", values="Book-Rating", aggfunc="mean", fill_value=0
    )


def guardar_procesado(df: pd.DataFrame, nombre: str) -> Path:
    RUTA_PROCESSED.mkdir(parents=True, exist_ok=True)
    ruta = RUTA_PROCESSED / nombre
    df.to_csv(ruta, index=False)
    return ruta


def transacciones_titulos(ruta: str | Path = RUTA_RAW) -> list[set]:
    ratings = leer_bx("BX-Book-Ratings.csv", ruta)
    libros = leer_bx("BX_Books.csv", ruta)
    detalle = ratings.merge(libros[["ISBN", "Book-Title"]], on="ISBN")
    return detalle.groupby("User-ID")["Book-Title"].apply(set).tolist()


def transacciones_autores(ruta: str | Path = RUTA_RAW) -> list[set]:
    ratings = leer_bx("BX-Book-Ratings.csv", ruta)
    libros = leer_bx("BX_Books.csv", ruta)
    detalle = ratings.merge(libros[["ISBN", "Book-Author"]], on="ISBN")

    detalle["Book-Author"] = detalle["Book-Author"].astype(str).str.strip().str.lower()
    basura = {"", "nan", "none", "null", "not applicable (na )"}
    detalle = detalle[~detalle["Book-Author"].isin(basura)]

    return detalle.groupby("User-ID")["Book-Author"].apply(set).tolist()
