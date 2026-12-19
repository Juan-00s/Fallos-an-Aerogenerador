import operator
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loading import mirar_cabecera


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Zonas que no entran en el dataset (funcionamiento restringido tras el fallo)
ZONAS_EXCLUIDAS = ["margen_anomalia"]

# Una lectura física es una turbina en un instante; los archivos de una misma turbina la repiten
CLAVE_FISICA = ["asset_id", "time_stamp"]

# Variables del modelo (fase 3, decisión 6): las 63 medias de 10 minutos, escritas
# a mano para que ninguna columna nueva entre en el modelo sin decidirlo.
FEATURES = [
    "sensor_0_avg", "sensor_1_avg", "sensor_2_avg", "sensor_3_avg", "sensor_4_avg",
    "sensor_5_avg", "sensor_6_avg", "sensor_7_avg", "sensor_8_avg", "sensor_9_avg",
    "sensor_10_avg", "reactive_power_11_avg", "sensor_12_avg", "sensor_13_avg",
    "sensor_14_avg", "sensor_15_avg", "sensor_16_avg", "sensor_17_avg", "sensor_18_avg",
    "sensor_19_avg", "sensor_20_avg", "sensor_21_avg", "sensor_22_avg", "sensor_23_avg",
    "sensor_24_avg", "sensor_25_avg", "sensor_26_avg", "sensor_27_avg", "sensor_28_avg",
    "sensor_29_avg", "sensor_30_avg", "sensor_31_avg", "sensor_32_avg", "sensor_33_avg",
    "sensor_34_avg", "sensor_35_avg", "sensor_36_avg", "sensor_37_avg", "sensor_38_avg",
    "sensor_39_avg", "sensor_40_avg", "sensor_41_avg", "sensor_42_avg", "sensor_43_avg",
    "sensor_44_avg", "sensor_45_avg", "sensor_46_avg", "sensor_47_avg", "sensor_48_avg",
    "sensor_49_avg", "sensor_50_avg", "sensor_51_avg", "sensor_52_avg", "sensor_53_avg",
    "sensor_54_avg", "sensor_55_avg", "sensor_56_avg", "sensor_57_avg", "power_58_avg",
    "wind_speed_59_avg", "wind_speed_60_avg", "wind_speed_61_avg", "power_62_avg",
]
N_FEATURES = 63

# Columnas de la tabla limpia que NO son variables del modelo:
# - zona y train_test codifican el target;
# - id, event_id, asset_id y time_stamp identifican el evento (fuga de información);
# - target es la etiqueta y conflicto_etiqueta solo sirve para la comprobación de la fase 8;
# - status_type_id no entra en el baseline (decisión 7); se probará como ablación en la fase 7.
COLUMNAS_NO_VARIABLES = [
    "time_stamp", "asset_id", "id", "train_test", "status_type_id",
    "event_id", "target", "zona", "conflicto_etiqueta",
]

# Reglas fijas de valores físicamente imposibles (fase 3, decisión 8).
# Son umbrales físicos, no estadísticos: no se calculan con los datos y no filtran
# información del test. Lo que no aparece aquí se mantiene a propósito (decisión 10):
# saturaciones de sensor_6 y wind_speed_60, topes de sensor_19 (-399,99) y
# sensor_7 (-49,99), tensión 0, temperaturas a 0 y las medias contaminadas por
# encima de -50 de sensor_51 y sensor_52.
UMBRAL_DESBORDE_CONTADOR = 2**31   # desbordamiento de un contador de 32 bits
UMBRAL_SONDA_TEMPERATURA = -50     # por debajo, sonda abierta o marca de error (-273,2)
VELOCIDAD_VIENTO_MINIMA = 0        # una velocidad no puede ser negativa
UMBRAL_DELTA_PAR = -10_000         # bloque separado del resto (mínimo normal -8.521)

# Comparaciones permitidas: el valor es inválido si comparacion(valor, umbral) es verdadera
COMPARACIONES = {">=": operator.ge, "<": operator.lt}

# Carpeta de datos originales: solo lectura, nunca se guarda nada en ella
CARPETA_RAW = "raw"

ReglaInvalido = namedtuple("ReglaInvalido", ["nombre", "columnas", "comparacion", "umbral"])

REGLAS_INVALIDOS = [
    ReglaInvalido(
        "contador_desbordado",
        ["sensor_0_avg", "sensor_1_avg", "sensor_2_avg", "sensor_3_avg"],
        ">=", UMBRAL_DESBORDE_CONTADOR,
    ),
    ReglaInvalido(
        "sonda_rodamiento_rotor", ["sensor_51_avg", "sensor_52_avg"],
        "<", UMBRAL_SONDA_TEMPERATURA,
    ),
    ReglaInvalido(
        "viento_negativo",
        ["sensor_6_avg", "wind_speed_59_avg", "wind_speed_60_avg", "wind_speed_61_avg"],
        "<", VELOCIDAD_VIENTO_MINIMA,
    ),
    ReglaInvalido(
        "sonda_temperatura",
        ["sensor_8_avg", "sensor_32_avg", "sensor_34_avg", "sensor_35_avg",
         "sensor_36_avg", "sensor_37_avg", "sensor_38_avg", "sensor_39_avg"],
        "<", UMBRAL_SONDA_TEMPERATURA,
    ),
    ReglaInvalido("delta_par_fuera_rango", ["sensor_5_avg"], "<", UMBRAL_DELTA_PAR),
]


def comprobar_features(features=FEATURES, no_variables=COLUMNAS_NO_VARIABLES):
    """Lanza ValueError si FEATURES no son 63 columnas _avg distintas o si incluye alguna no variable."""
    prohibidas = sorted(set(features) & set(no_variables))
    if prohibidas:
        raise ValueError(f"FEATURES incluye columnas que no son variables: {prohibidas}")
    if len(set(features)) != N_FEATURES:
        raise ValueError(f"FEATURES debe tener {N_FEATURES} columnas distintas, tiene {len(set(features))}")
    sin_avg = [c for c in features if not c.endswith("_avg")]
    if sin_avg:
        raise ValueError(f"FEATURES solo admite columnas _avg: {sin_avg}")


# Se comprueba al importar el módulo: si alguien edita mal las listas, falla en el acto
comprobar_features()


# ---------------------------------------------------------------------------
# Fase 2: target y zonas
# ---------------------------------------------------------------------------

def etiquetar_target(claves, eventos):
    """Devuelve una Serie con 1 si la fila cae en la ventana de un evento y es 'anomaly', 0 si no.

    claves: DataFrame con las columnas 'event_id' y 'time_stamp'.
    eventos: DataFrame de event_info (event_id, event_label, event_start, event_end).
    """
    # Indexamos event_info por event_id para poder buscar cada evento con .map
    info = eventos.set_index("event_id")

    # Error claro si algún archivo no tiene su evento en event_info
    sin_evento = set(claves["event_id"].unique()) - set(info.index)
    if sin_evento:
        raise ValueError(f"event_id sin fila en event_info: {sorted(sin_evento)}")

    # .map traslada a cada fila los datos de su evento, conservando el índice de claves
    inicio = claves["event_id"].map(info["event_start"])
    fin = claves["event_id"].map(info["event_end"])
    es_anomalia = claves["event_id"].map(info["event_label"]) == "anomaly"

    # La fila está en la ventana si su fecha queda entre inicio y fin (ambos incluidos)
    dentro_ventana = (claves["time_stamp"] >= inicio) & (claves["time_stamp"] <= fin)

    # & exige las dos condiciones; astype(int) convierte True/False en 1/0
    return (es_anomalia & dentro_ventana).astype(int)


def asignar_zona(claves, eventos):
    """Clasifica cada fila en una zona: train, ventana_anomalia, margen_anomalia o prediction_normal."""
    # Reutilizamos la regla del target en vez de repetirla
    target = etiquetar_target(claves, eventos)
    etiqueta_evento = claves["event_id"].map(eventos.set_index("event_id")["event_label"])

    # np.select toma la zona de la PRIMERA condición que se cumple, así que el orden importa
    condiciones = [
        claves["train_test"] == "train",   # 1º: todo el tramo train
        target == 1,                       # 2º: dentro de la ventana anómala
        etiqueta_evento == "anomaly",      # 3º: evento anomaly fuera de la ventana = margen
    ]
    zonas = ["train", "ventana_anomalia", "margen_anomalia"]

    # np.select devuelve un array: lo envolvemos en Serie con el índice de claves
    return pd.Series(
        np.select(condiciones, zonas, default="prediction_normal"),
        index=claves.index,
    )


def filtrar_zonas(claves, zonas_excluidas=ZONAS_EXCLUIDAS):
    """Devuelve una copia de claves sin las filas de las zonas excluidas."""
    if "zona" not in claves.columns:
        raise ValueError("Falta la columna 'zona': ejecuta asignar_zona antes.")
    # ~ niega la máscara: nos quedamos con lo que NO está en las zonas excluidas
    return claves[~claves["zona"].isin(zonas_excluidas)].copy()


# ---------------------------------------------------------------------------
# Fase 3: columnas, repetidos y valores inválidos
# ---------------------------------------------------------------------------

def columnas_avg(ruta_csv):
    """Devuelve los nombres de las columnas de medias (_avg) de un CSV de datos."""
    # n_filas=0 lee solo la cabecera, sin cargar ningún dato
    cabecera = mirar_cabecera(ruta_csv, n_filas=0)
    return [c for c in cabecera.columns if c.endswith("_avg")]


def eliminar_lecturas_repetidas(datos, instantes_margen):
    """Deja una fila por (asset_id, time_stamp).

    - Excluye los instantes que son margen en algún archivo.
    - Si un instante tiene etiquetas distintas, prevalece target=1.
    - Marca esos instantes en la columna 'conflicto_etiqueta'.
    """
    # Comprobación temprana: sin estas columnas, el resto fallaría con errores confusos
    faltan = [c for c in CLAVE_FISICA + ["target"] if c not in datos.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en datos: {faltan}")

    # 1. Marcamos las filas cuyo instante es margen en algún archivo.
    # El merge con how="left" conserva el orden y el número de filas de datos;
    # drop_duplicates en la tabla de márgenes evita que se multipliquen filas.
    marcadas = datos[CLAVE_FISICA].merge(
        instantes_margen.drop_duplicates(), on=CLAVE_FISICA, how="left", indicator=True
    )
    # to_numpy() da un array posicional, así no depende del índice de datos
    es_margen = (marcadas["_merge"] == "both").to_numpy()
    datos = datos[~es_margen].copy()

    # 2. Un instante está en conflicto si sus copias tienen más de una etiqueta distinta.
    # transform escribe ese resultado en cada fila de su grupo (turbina, instante).
    n_etiquetas = datos.groupby(CLAVE_FISICA)["target"].transform("nunique")
    datos["conflicto_etiqueta"] = n_etiquetas > 1

    # 3. Ordenamos poniendo antes los target=1; drop_duplicates se queda con la primera
    # copia de cada instante, así el 1 prevalece sobre el 0.
    datos = datos.sort_values("target", ascending=False, kind="stable")
    datos = datos.drop_duplicates(subset=CLAVE_FISICA, keep="first")

    # Orden final por turbina y fecha, con el índice reiniciado
    return datos.sort_values(CLAVE_FISICA).reset_index(drop=True)


def mascara_regla(datos, regla):
    """Devuelve un DataFrame booleano (filas x columnas de la regla) con True donde el valor es inválido."""
    faltan = [c for c in regla.columnas if c not in datos.columns]
    if faltan:
        raise ValueError(f"Regla '{regla.nombre}': faltan columnas en datos: {faltan}")
    if regla.comparacion not in COMPARACIONES:
        raise ValueError(
            f"Regla '{regla.nombre}': comparación '{regla.comparacion}' no admitida; "
            f"usa una de {list(COMPARACIONES)}"
        )
    # La comparación con NaN da False, así que un NaN previo nunca cuenta como inválido
    return COMPARACIONES[regla.comparacion](datos[regla.columnas], regla.umbral)


def convertir_invalidos_en_nan(datos, reglas=REGLAS_INVALIDOS):
    """Devuelve (copia de datos con los valores inválidos a NaN, resumen de lo convertido).

    No modifica `datos`. No imputa nada: la imputación se ajusta solo con train en la fase 5.
    El resumen tiene una fila por (regla, columna) con:
    - valores_a_nan: valores de esa columna convertidos en NaN;
    - filas_regla: filas con al menos un valor inválido en cualquier columna de la regla.
    """
    limpios = datos.copy()
    filas_resumen = []
    for regla in reglas:
        # Las máscaras se calculan sobre la entrada original, así cada regla
        # cuenta lo suyo aunque otra regla ya hubiera tocado la misma columna
        invalidos = mascara_regla(datos, regla)
        filas_regla = int(invalidos.any(axis=1).sum())
        for columna in regla.columnas:
            # mask pone NaN donde la máscara es True y deja el resto igual
            limpios[columna] = limpios[columna].mask(invalidos[columna])
            filas_resumen.append({
                "regla": regla.nombre,
                "columna": columna,
                "condicion": f"{regla.comparacion} {regla.umbral}",
                "valores_a_nan": int(invalidos[columna].sum()),
                "filas_regla": filas_regla,
            })
    resumen = pd.DataFrame(filas_resumen).set_index(["regla", "columna"])
    return limpios, resumen


def guardar_parquet(datos, ruta):
    """Guarda `datos` en parquet en `ruta`, creando la carpeta si no existe.

    Lanza ValueError si la ruta está dentro de una carpeta 'raw' (datos originales).
    """
    ruta = Path(ruta)
    # resolve() convierte "../Data/raw/x" en una ruta absoluta para mirar todas sus carpetas
    if CARPETA_RAW in ruta.resolve().parts:
        raise ValueError(f"No se escribe en la carpeta de datos originales: {ruta.resolve()}")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    # index=False: el índice es solo un contador de filas, no un dato
    datos.to_parquet(ruta, index=False)
    return ruta
