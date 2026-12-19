import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import CLAVE_FISICA, guardar_parquet


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Semilla del sorteo de turbinas: fijarla hace la asignación reproducible
SEMILLA_DIVISION = 42

# Grupos de turbinas según su tipo de avería (event_info.csv). El sorteo respeta
# esta estructura: cada conjunto lleva exactamente una turbina de cada grupo.
GRUPOS_TURBINAS = {
    "transformador": [11, 13, 14],
    "rodamiento": [6, 7, 12],
    "sana": [0, 2, 5],
}

# Columna de la tabla limpia que identifica la turbina
COLUMNA_TURBINA = "asset_id"

# Archivos de salida (en Data/processed, nunca en raw)
CARPETA_SALIDA = Path("Data/processed")
ARCHIVO_ASIGNACION = "asignacion_turbinas.json"
ARCHIVO_TRAIN_VALIDACION = "train_validacion.parquet"
ARCHIVO_TEST = "test.parquet"


# ---------------------------------------------------------------------------
# Sorteo de turbinas
# ---------------------------------------------------------------------------

def sortear_test(semilla=SEMILLA_DIVISION, grupos=GRUPOS_TURBINAS):
    """Elige al azar una turbina de cada grupo para test. Devuelve (test, restantes por grupo)."""
    azar = random.Random(semilla)
    test, restantes = [], {}
    for nombre, turbinas in grupos.items():
        # sorted hace que el resultado dependa solo de la semilla, no del orden de la lista
        elegida = azar.choice(sorted(turbinas))
        test.append(elegida)
        restantes[nombre] = [t for t in sorted(turbinas) if t != elegida]
    return sorted(test), restantes


def generar_particiones(restantes):
    """Devuelve todas las particiones de las turbinas restantes en 2 bloques estratificados.

    restantes: dict grupo -> 2 turbinas. Cada bloque lleva una turbina de cada grupo.
    Los bloques A y B no tienen orden, así que con 3 grupos hay 2**3 / 2 = 4 particiones.
    Cada partición es (bloque_a, bloque_b), con A el que contiene la primera turbina
    del primer grupo.
    """
    for nombre, turbinas in restantes.items():
        if len(turbinas) != 2:
            raise ValueError(f"El grupo '{nombre}' debe tener 2 turbinas restantes: {turbinas}")
    grupos = list(restantes.values())
    particiones = []
    # Fijamos la primera turbina del primer grupo en A para no contar dos veces A/B y B/A
    primero = grupos[0]
    for eleccion in itertools.product(*[range(2)] * (len(grupos) - 1)):
        bloque_a = [primero[0]] + [g[i] for g, i in zip(grupos[1:], eleccion)]
        bloque_b = [primero[1]] + [g[1 - i] for g, i in zip(grupos[1:], eleccion)]
        particiones.append((sorted(bloque_a), sorted(bloque_b)))
    return particiones


def sortear_asignacion(semilla=SEMILLA_DIVISION, grupos=GRUPOS_TURBINAS):
    """Hace todo el sorteo y devuelve la asignación como diccionario (guardable en JSON).

    Claves: semilla, grupos, test y particiones (las 4, cada una con bloque_a y bloque_b).
    """
    test, restantes = sortear_test(semilla, grupos)
    particiones = generar_particiones(restantes)
    asignacion = {
        "semilla": semilla,
        "grupos": {k: sorted(v) for k, v in grupos.items()},
        "test": test,
        "particiones": [{"bloque_a": a, "bloque_b": b} for a, b in particiones],
    }
    validar_asignacion(asignacion)
    return asignacion


def validar_asignacion(asignacion):
    """Lanza ValueError si la asignación no cumple la estructura 1 transformador + 1 rodamiento + 1 sana."""
    grupos = asignacion["grupos"]
    todas = sorted(t for ts in grupos.values() for t in ts)
    conjuntos = [asignacion["test"]]
    for p in asignacion["particiones"]:
        conjuntos += [p["bloque_a"], p["bloque_b"]]
    for conj in conjuntos:
        for nombre, turbinas in grupos.items():
            n = len(set(conj) & set(turbinas))
            if n != 1:
                raise ValueError(f"El conjunto {conj} tiene {n} turbinas del grupo '{nombre}', debe tener 1")
    for p in asignacion["particiones"]:
        union = sorted(p["bloque_a"] + p["bloque_b"] + asignacion["test"])
        if union != todas:
            raise ValueError(f"La partición {p} no reparte las 9 turbinas sin repetir")


def guardar_asignacion(asignacion, ruta=CARPETA_SALIDA / ARCHIVO_ASIGNACION):
    """Guarda la asignación en JSON (no admite rutas dentro de raw)."""
    ruta = Path(ruta)
    if "raw" in ruta.resolve().parts:
        raise ValueError(f"No se escribe en datos originales: {ruta.resolve()}")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(asignacion, indent=2), encoding="utf-8")
    return ruta


def cargar_asignacion(ruta=CARPETA_SALIDA / ARCHIVO_ASIGNACION):
    """Lee la asignación guardada y la valida."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe la asignación: {ruta}")
    asignacion = json.loads(ruta.read_text(encoding="utf-8"))
    validar_asignacion(asignacion)
    return asignacion


# ---------------------------------------------------------------------------
# Aplicar la asignación a los datos
# ---------------------------------------------------------------------------

def separar_test(datos, asignacion):
    """Devuelve (train_validacion, test) separando por turbina. Es lo único que se hace con el test."""
    if COLUMNA_TURBINA not in datos.columns:
        raise ValueError(f"Falta la columna '{COLUMNA_TURBINA}'")
    es_test = datos[COLUMNA_TURBINA].isin(asignacion["test"])
    return datos[~es_test].reset_index(drop=True), datos[es_test].reset_index(drop=True)


def pares_validacion_cruzada(train_validacion, asignacion):
    """Lista de 8 ajustes: (id, turbinas_train, turbinas_val, indices_train, indices_val).

    Para cada una de las 4 particiones se entrena con un bloque y se valida con el otro,
    y viceversa. Los índices son posicionales sobre `train_validacion`.
    """
    turbina = train_validacion[COLUMNA_TURBINA].to_numpy()
    pares = []
    for i, p in enumerate(asignacion["particiones"]):
        for sentido, (entrena, valida) in (("A->B", (p["bloque_a"], p["bloque_b"])),
                                           ("B->A", (p["bloque_b"], p["bloque_a"]))):
            idx_train = np.flatnonzero(np.isin(turbina, entrena))
            idx_val = np.flatnonzero(np.isin(turbina, valida))
            pares.append({"id": f"p{i}_{sentido}", "turbinas_train": entrena,
                          "turbinas_val": valida, "idx_train": idx_train, "idx_val": idx_val})
    return pares


def resumen_conjuntos(conjuntos):
    """Tabla con filas, positivos y % de positivos por conjunto. conjuntos: dict nombre -> DataFrame."""
    filas = []
    for nombre, d in conjuntos.items():
        filas.append({"conjunto": nombre, "turbinas": sorted(d[COLUMNA_TURBINA].unique().tolist()),
                      "filas": len(d), "positivos": int(d["target"].sum()),
                      "pct_positivos": round(100 * d["target"].mean(), 2)})
    return pd.DataFrame(filas).set_index("conjunto")


def comprobar_division(train_validacion, test, asignacion):
    """Lanza ValueError si hay turbinas o instantes físicos en dos conjuntos, o conjuntos sin ambas clases."""
    if set(train_validacion[COLUMNA_TURBINA]) & set(test[COLUMNA_TURBINA]):
        raise ValueError("Hay turbinas en train_validacion y en test")
    # Instantes físicos compartidos entre train_validacion y test
    comunes = train_validacion[CLAVE_FISICA].merge(test[CLAVE_FISICA], on=CLAVE_FISICA)
    if len(comunes):
        raise ValueError(f"{len(comunes)} instantes físicos están en train_validacion y en test")
    if train_validacion[CLAVE_FISICA].duplicated().any() or test[CLAVE_FISICA].duplicated().any():
        raise ValueError("Instantes físicos duplicados dentro de un conjunto")
    # Cada bloque de cada partición y el test deben tener positivos y negativos
    bloques = {"test": test}
    for i, p in enumerate(asignacion["particiones"]):
        for nombre in ("bloque_a", "bloque_b"):
            bloques[f"p{i}_{nombre}"] = train_validacion[train_validacion[COLUMNA_TURBINA].isin(p[nombre])]
    for nombre, d in bloques.items():
        if d["target"].nunique() != 2:
            raise ValueError(f"El conjunto '{nombre}' no tiene positivos y negativos")


def guardar_division(datos, asignacion, carpeta=CARPETA_SALIDA):
    """Separa el test por turbina, comprueba la división y guarda asignación y dos parquet."""
    carpeta = Path(carpeta)
    train_validacion, test = separar_test(datos, asignacion)
    comprobar_division(train_validacion, test, asignacion)
    guardar_asignacion(asignacion, carpeta / ARCHIVO_ASIGNACION)
    guardar_parquet(train_validacion, carpeta / ARCHIVO_TRAIN_VALIDACION)
    guardar_parquet(test, carpeta / ARCHIVO_TEST)
    return train_validacion, test
