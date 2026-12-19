# Librerias
from collections import Counter
from pathlib import Path
import pandas as pd

# Constantes
CARPETA_CHECKPOINTS = ".ipynb_checkpoints"

# Columnas que necesitamos para relacionar archivos y eventos (no los 257 sensores)
COLUMNAS_CLAVE = ["time_stamp", "asset_id", "id", "train_test", "status_type_id"]


def listar_csv(ruta_base):
    """Devuelve, ordenadas, las rutas de todos los CSV de `ruta_base` y sus subcarpetas.

    Ignora las copias que Jupyter guarda en las carpetas .ipynb_checkpoints.
    """
    ruta = Path(ruta_base)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe la ruta: {ruta.resolve()}")
    return sorted(
        archivo
        for archivo in ruta.rglob("*.csv")
        if CARPETA_CHECKPOINTS not in archivo.parts
    )


def contar_csv_por_carpeta(ruta_base):
    """Imprime cuántos CSV hay en cada carpeta de `ruta_base`."""
    conteo = Counter(archivo.parent for archivo in listar_csv(ruta_base))
    for carpeta, n in conteo.items():
        print(f"{carpeta}  ->  {n} archivos")


def mirar_cabecera(ruta_csv, n_filas=3, sep=";", **opciones):
    """Lee solo las primeras `n_filas` de un CSV, para no cargarlo entero en memoria.

    Con n_filas=0 devuelve solo la cabecera (los nombres de las columnas).
    """
    # **opciones reenvía otros parámetros a read_csv (ej: usecols) sin tocar la función
    return pd.read_csv(ruta_csv, nrows=n_filas, sep=sep, **opciones)


def cargar_columnas(rutas, columnas):
    """Lee solo `columnas` de cada CSV y añade el event_id deducido del nombre del archivo."""
    # parse_dates necesita time_stamp, así que lo exigimos antes de leer nada
    if "time_stamp" not in columnas:
        raise ValueError("'columnas' debe incluir 'time_stamp'")

    partes = []
    for ruta in rutas:
        # El nombre del archivo (19.csv) es el event_id; si no es un número, avisamos
        if not ruta.stem.isdigit():
            print(f"Aviso: se ignora {ruta.name} (su nombre no es un event_id)")
            continue

        # usecols limita las columnas leídas; parse_dates convierte time_stamp a datetime
        df = pd.read_csv(ruta, sep=";", usecols=columnas, parse_dates=["time_stamp"])
        df["event_id"] = int(ruta.stem)  # stem = nombre sin extensión
        partes.append(df)

    # Una sola tabla con todos los archivos (ignore_index reinicia el índice)
    return pd.concat(partes, ignore_index=True)


def cargar_columnas_clave(rutas):
    """Atajo: carga solo las columnas de identificación (para el análisis de eventos)."""
    return cargar_columnas(rutas, COLUMNAS_CLAVE)


def cargar_eventos(ruta_eventos):
    """Lee event_info.csv con ';' y las fechas del evento como datetime."""
    # parse_dates permite comparar después con time_stamp de los datos
    return pd.read_csv(
        ruta_eventos, sep=";", parse_dates=["event_start", "event_end"]
    )