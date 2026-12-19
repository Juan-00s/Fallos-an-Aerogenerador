"""Fases 6 y 7: modelos (árbol, Random Forest y HistGradientBoosting), métricas de validación, elección de combinación y umbral, y su lectura.

Las funciones de métricas y de gráficas son comunes a todos los modelos (mismas
métricas en las fases 6, 7 y 8). Todo se calcula solo con train y validación: este
módulo nunca carga el test.
"""

import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.pipelines import (COLUMNA_ESTADO, COLUMNAS_SENSORES, PipelineProyecto, construir_pipeline,
                           nombres_columnas_salida)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Semilla de los modelos (el desempate de divisiones del árbol). La de la división de
# turbinas es otra: division.SEMILLA_DIVISION.
SEMILLA_MODELO = 42

# Rejilla de la fase 6 (decisión 1 del usuario, 2026-11-28): 4 x 3 = 12 combinaciones
REJILLA_ARBOL = {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [200, 1000, 5000]}

# Hiperparámetros fijos del baseline (fase 6)
CRITERIO_ARBOL = "gini"
PESO_CLASES = "balanced"

# Hiperparámetros fijos que se registran en MLflow junto a los de la rejilla
PARAMETROS_FIJOS_ARBOL = {"criterion": CRITERIO_ARBOL, "class_weight": PESO_CLASES,
                          "random_state": SEMILLA_MODELO}

# Rejillas de la fase 7 (decisión 2 del usuario, 2026-11-29): 2 x 2 x 2 = 8 combinaciones cada una
REJILLA_RF = {"n_estimators": [100, 300], "max_depth": [5, 10], "min_samples_leaf": [1000, 5000]}
REJILLA_HGB = {"learning_rate": [0.05, 0.1], "max_iter": [100, 300], "max_depth": [3, 5]}

# Rejilla ampliada del boosting (decisión 1 del usuario, 2026-12-01, tras la primera ejecución de la fase 7):
# hacia modelos más simples, porque la combinación elegida estaba en el borde de REJILLA_HGB. Son 8
# combinaciones; la de 0,05 / 100 / 3 ya estaba en REJILLA_HGB y no se repite (ver `omitir` en `ejecutar_rejilla`).
# La elección final se hace entre todas las combinaciones de las dos rejillas.
REJILLA_HGB_AMPLIADA = {"learning_rate": [0.02, 0.05], "max_iter": [50, 100], "max_depth": [2, 3]}

# Hiperparámetros fijos de la fase 7 (se registran en MLflow junto a los de la rejilla).
# HGB: `early_stopping=False` es obligatorio; con "auto" y más de 10.000 filas el modelo
# separaría filas al azar para su validación interna (incumple la regla 4).
PARAMETROS_FIJOS_RF = {"max_features": "sqrt", "class_weight": "balanced_subsample",
                       "random_state": SEMILLA_MODELO}
PARAMETROS_FIJOS_HGB = {"min_samples_leaf": 1000, "class_weight": "balanced", "early_stopping": False,
                        "random_state": SEMILLA_MODELO}

# Núcleos del Random Forest (paraleliza los árboles; no cambia el resultado, que depende de random_state)
N_JOBS_RF = 16

# Orden de simplicidad (fase 6 decisión 2 y fase 7 decisión 2): cada tupla es (hiperparámetro,
# ascendente). Más simple = primero en el orden: menos árboles o iteraciones, menos profundidad,
# hojas más grandes y learning_rate menor.
ORDEN_SIMPLICIDAD_ARBOL = [("max_depth", True), ("min_samples_leaf", False)]
ORDEN_SIMPLICIDAD_RF = [("n_estimators", True), ("max_depth", True), ("min_samples_leaf", False)]
ORDEN_SIMPLICIDAD_HGB = [("max_iter", True), ("max_depth", True), ("learning_rate", True)]

# Umbral de referencia con el que se comparan todas las combinaciones de una rejilla (precisión,
# recall y F1 no existen sin un umbral, y el elegido solo se calcula para la combinación ganadora).
UMBRAL_REFERENCIA = 0.5

# Una combinación está "prácticamente empatada" con la mejor si su PR-AUC media dista de la mejor
# esta cantidad o menos (en puntos absolutos de PR-AUC; la comparación es `>=`, extremo incluido).
# Tolerancia ratificada por el usuario (fase 6, decisión 5).
TOLERANCIA_EMPATE = 0.01

# Ajustes que se entrenan a la vez (el equipo tiene 16 núcleos): hilos en el árbol, procesos en el boosting
N_HILOS = 8

# Métricas calculadas en cada ajuste
METRICAS = ["pr_auc", "precision", "recall", "f1", "roc_auc"]

# Variables de clima cuyo peso se mide en la fase 7 (limitación aceptada de la fase 4: ventanas
# de avería simultáneas). Viento = las tres velocidades, el anemómetro 2 calculado y la dirección absoluta.
GRUPOS_CLIMA = {
    "viento": ["sensor_4_avg", "sensor_6_avg", "wind_speed_59_avg", "wind_speed_60_avg", "wind_speed_61_avg"],
    "temperatura_exterior": ["sensor_8_avg"],
}

# Filas de validación (muestra aleatoria, solo para medir importancias)
MAX_FILAS_IMPORTANCIA = 40000

# Columnas que quita la ablación del clima (decisión 3 del usuario, 2026-12-01): temperatura exterior y los 5 de viento
COLUMNAS_CLIMA = GRUPOS_CLIMA["temperatura_exterior"] + GRUPOS_CLIMA["viento"]

CLASES = ["normal (0)", "anomalía (1)"]
COLUMNA_DESCRIPCION = "description"
ARCHIVO_DESCRIPCION = "feature_description.csv"


# ---------------------------------------------------------------------------
# Modelos (árbol de la fase 6; Random Forest y HistGradientBoosting de la fase 7)
# ---------------------------------------------------------------------------

def construir_arbol(max_depth, min_samples_leaf, semilla=SEMILLA_MODELO):
    """DecisionTreeClassifier de la fase 6: Gini, `class_weight="balanced"` y la semilla fija."""
    return DecisionTreeClassifier(criterion=CRITERIO_ARBOL, class_weight=PESO_CLASES,
                                  max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  random_state=semilla)


def construir_random_forest(n_estimators, max_depth, min_samples_leaf):
    """RandomForestClassifier de la fase 7: `max_features="sqrt"`, `class_weight="balanced_subsample"` y semilla fija.

    `oob_score` queda desactivado (por defecto): con filas contiguas muy correlacionadas no es fiable.
    """
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, n_jobs=N_JOBS_RF,
                                  **PARAMETROS_FIJOS_RF)


def construir_hist_gradient_boosting(learning_rate, max_iter, max_depth):
    """HistGradientBoostingClassifier de la fase 7, con `class_weight="balanced"` y `early_stopping=False`."""
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=max_iter,
                                          max_depth=max_depth, **PARAMETROS_FIJOS_HGB)


# Un diccionario por modelo: cómo construirlo, su rejilla, lo que no cambia, el orden de
# simplicidad, el nombre de MLflow, cómo se nombran las combinaciones y cuántos ajustes se
# entrenan a la vez y con qué ("threads" o "processes"). El Random Forest ya usa todos los núcleos
# dentro de cada ajuste, así que sus ajustes van en serie. El boosting usa procesos: con
# class_weight="balanced", scikit-learn 1.9 calcula los cortes de los intervalos con percentiles
# ponderados de todas las filas cuando hay 200.000 o menos (unos 43 s por ajuste, medido); con hilos los
# ajustes no avanzaban a la vez (la causa exacta no se investigó). Con más de 200.000 filas usa una
# submuestra con reemplazo (`subsample` de `_BinMapper`, comprobado en binning.py de la versión instalada).
MODELOS = {
    "arbol": {"constructor": construir_arbol, "rejilla": REJILLA_ARBOL, "fijos": PARAMETROS_FIJOS_ARBOL,
              "orden": ORDEN_SIMPLICIDAD_ARBOL, "etiqueta": "arbol_decision", "prefijo": "arbol",
              "abreviaturas": [("d", "max_depth"), ("h", "min_samples_leaf")], "ajustes_a_la_vez": N_HILOS,
              "paralelo": "threads"},
    "random_forest": {"constructor": construir_random_forest, "rejilla": REJILLA_RF, "fijos": PARAMETROS_FIJOS_RF,
                      "orden": ORDEN_SIMPLICIDAD_RF, "etiqueta": "random_forest", "prefijo": "rf",
                      "abreviaturas": [("n", "n_estimators"), ("d", "max_depth"), ("h", "min_samples_leaf")],
                      "ajustes_a_la_vez": 1, "paralelo": "threads"},
    "hist_gradient_boosting": {"constructor": construir_hist_gradient_boosting, "rejilla": REJILLA_HGB,
                               "fijos": PARAMETROS_FIJOS_HGB, "orden": ORDEN_SIMPLICIDAD_HGB,
                               "etiqueta": "hist_gradient_boosting", "prefijo": "hgb",
                               "abreviaturas": [("lr", "learning_rate"), ("i", "max_iter"), ("d", "max_depth")],
                               "ajustes_a_la_vez": N_HILOS, "paralelo": "processes"},
}


def especificacion_modelo(modelo):
    """Devuelve el diccionario de `MODELOS` de `modelo`; falla con un mensaje claro si no existe."""
    if modelo not in MODELOS:
        raise ValueError(f"Modelo desconocido '{modelo}'; disponibles: {list(MODELOS)}")
    return MODELOS[modelo]


def construir_pipeline_modelo(modelo, params, con_estado=False, excluir=()):
    """Pipeline de la fase 5 (validador + preprocesador) con el estimador de `modelo` como último paso.

    La variante con estado se construye siempre con `con_estado=True` aquí, nunca con `set_params`.
    `excluir` (ablación del clima): columnas que se quitan DESPUÉS del preprocesador y antes del
    modelo. Imputar y escalar es columna a columna, así que el resto de columnas queda exactamente
    igual que sin la exclusión. El validador y el preprocesador no cambian (siguen los 63 sensores).
    """
    estimador = especificacion_modelo(modelo)["constructor"](**params)
    base = construir_pipeline(estimador, con_estado=con_estado)
    if not excluir:
        return base
    desconocidas = [c for c in excluir if c not in COLUMNAS_SENSORES]
    if desconocidas:
        raise ValueError(f"No se pueden excluir columnas que no son sensores: {desconocidas}")
    quitar = ColumnTransformer([("quitar", "drop", list(excluir))], remainder="passthrough",
                               verbose_feature_names_out=False)
    quitar.set_output(transform="pandas")
    pasos = base.steps[:-1] + [("sin_columnas", quitar), base.steps[-1]]
    return PipelineProyecto(pasos)


def construir_pipeline_arbol(max_depth, min_samples_leaf, con_estado=False):
    """Pipeline de la fase 5 con el árbol de la fase 6 como último paso."""
    return construir_pipeline_modelo("arbol", {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf},
                                     con_estado=con_estado)


def combinaciones_rejilla(rejilla=REJILLA_ARBOL, orden=ORDEN_SIMPLICIDAD_ARBOL):
    """Lista de las combinaciones (un dict por combinación), de la más simple a la más compleja según `orden`."""
    nombres = list(rejilla)
    todas = [dict(zip(nombres, valores)) for valores in itertools.product(*rejilla.values())]
    # Clave de orden: cada hiperparámetro de `orden`, con el signo cambiado si va descendente
    return sorted(todas, key=lambda c: tuple(c[p] if asc else -c[p] for p, asc in orden))


def nombre_combinacion_modelo(modelo, params):
    """Nombre corto de una combinación, por ejemplo `arbol_d5_h1000`, `rf_n100_d5_h1000` o `hgb_lr0.05_i100_d3`."""
    espec = especificacion_modelo(modelo)
    return espec["prefijo"] + "".join(f"_{abrev}{params[p]}" for abrev, p in espec["abreviaturas"])


def nombre_combinacion(max_depth, min_samples_leaf):
    """Nombre corto de una combinación del árbol, por ejemplo `arbol_d5_h1000`."""
    return nombre_combinacion_modelo("arbol", {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf})


def predecir_ajuste(pipeline_sin_ajustar, X, y, idx_train, idx_val):
    """Ajusta el pipeline SOLO con `idx_train` y devuelve la probabilidad de la clase 1 en `idx_val`.

    `X` e `y` son train_validacion completo; los índices son posicionales. Un error en
    el ajuste se propaga (equivale a `error_score="raise"`), nunca se sustituye por NaN.
    """
    pipeline_sin_ajustar.fit(X.iloc[idx_train], y.iloc[idx_train])
    return pipeline_sin_ajustar.predict_proba(X.iloc[idx_val])[:, 1]


def evaluar_combinacion(params, X, y, pares, con_estado=False, n_jobs=None, modelo="arbol", excluir=()):
    """Entrena la combinación en cada ajuste de `pares` y devuelve {id_ajuste: probabilidades de validación}.

    Los ajustes son independientes y se reparten entre hilos o procesos (`n_jobs`; por defecto, los de
    `MODELOS[modelo]["ajustes_a_la_vez"]`). Cada ajuste usa su propio pipeline sin ajustar.
    Un error en cualquier ajuste se propaga (como `error_score="raise"`). `excluir`: columnas que se
    quitan tras el preprocesador (ablación del clima).
    """
    espec = especificacion_modelo(modelo)
    n_jobs = espec["ajustes_a_la_vez"] if n_jobs is None else n_jobs
    resultados = Parallel(n_jobs=n_jobs, prefer=espec["paralelo"])(
        delayed(predecir_ajuste)(construir_pipeline_modelo(modelo, params, con_estado, excluir),
                                 X, y, p["idx_train"], p["idx_val"])
        for p in pares)
    return {p["id"]: proba for p, proba in zip(pares, resultados)}


def ejecutar_rejilla(X, y, pares, rejilla=None, con_estado=False, modelo="arbol", omitir=(), cache=None):
    """Evalúa todas las combinaciones de la rejilla (la del modelo, si no se pasa otra) en todos los ajustes.

    `omitir`: nombres de combinaciones que no se entrenan (ya evaluadas en otra rejilla, para no repetirlas).
    `cache`: carpeta donde se guardan (y de donde se leen, si ya están) las probabilidades de cada
    combinación (ver `probas_o_calcular`); sin ella se entrena siempre.
    Devuelve {nombre: {"params": dict, "probas": {id_ajuste: probabilidades de validación}}}.
    """
    espec = especificacion_modelo(modelo)
    resultados = {}
    for params in combinaciones_rejilla(rejilla or espec["rejilla"], espec["orden"]):
        nombre = nombre_combinacion_modelo(modelo, params)
        if nombre in omitir:
            continue
        def calcular(params=params):
            return evaluar_combinacion(params, X, y, pares, con_estado, modelo=modelo)
        probas = calcular() if cache is None else probas_o_calcular(f"{modelo}_{nombre}", calcular, cache)
        resultados[nombre] = {"params": params, "probas": probas}
    return resultados


def probas_o_calcular(nombre, calcular, carpeta):
    """Probabilidades de validación por ajuste: las lee de `carpeta/nombre.npz` si existen; si no, las calcula y las guarda.

    Sirve para no reentrenar al mostrar en el notebook lo ya calculado desde un script. `calcular` es una
    función sin argumentos que devuelve {id_ajuste: probabilidades}. Solo guarda probabilidades de
    validación (derivadas de train_validacion; nunca del test). Nunca escribe en datos originales.
    """
    carpeta = Path(carpeta)
    if "raw" in carpeta.resolve().parts:
        raise ValueError(f"No se escribe en datos originales: {carpeta.resolve()}")
    ruta = carpeta / f"{nombre}.npz"
    if ruta.exists():
        with np.load(ruta) as f:
            return {k: f[k] for k in f.files}
    probas = calcular()
    carpeta.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, **probas)
    return probas


def entrenar_modelo_final(params, X, y, con_estado=False, modelo="arbol", excluir=()):
    """Entrena la combinación con TODO `train_validacion` (X, y) y devuelve el pipeline ajustado."""
    return construir_pipeline_modelo(modelo, params, con_estado, excluir).fit(X, y)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def predecir_con_umbral(proba, umbral):
    """Clase predicha: 1 si la probabilidad es mayor o igual que el umbral."""
    return (np.asarray(proba) >= umbral).astype(int)


def matriz_confusion(y_real, proba, umbral):
    """Matriz 2x2 [[VN, FP], [FN, VP]] con las filas = real y las columnas = predicho."""
    return confusion_matrix(y_real, predecir_con_umbral(proba, umbral), labels=[0, 1])


def calcular_metricas(y_real, proba, umbral=UMBRAL_REFERENCIA):
    """PR-AUC (average_precision), precisión, recall, F1 y ROC-AUC. Las tres últimas con `umbral`.

    PR-AUC y ROC-AUC no dependen del umbral. Falla si `y_real` no tiene las dos clases.
    Precisión y F1 valen 0 (sin aviso) cuando no se predice ningún positivo.
    """
    if len(np.unique(y_real)) != 2:
        raise ValueError("y_real necesita positivos y negativos para calcular las métricas")
    pred = predecir_con_umbral(proba, umbral)
    return {
        "pr_auc": float(average_precision_score(y_real, proba)),
        "precision": float(precision_score(y_real, pred, zero_division=0)),
        "recall": float(recall_score(y_real, pred, zero_division=0)),
        "f1": float(f1_score(y_real, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_real, proba)),
    }


def metricas_por_ajuste(y_val, probas, umbral=UMBRAL_REFERENCIA):
    """Tabla (una fila por ajuste) con las 5 métricas. `y_val` y `probas`: dicts por id de ajuste."""
    filas = {a: calcular_metricas(y_val[a], probas[a], umbral) for a in probas}
    return pd.DataFrame.from_dict(filas, orient="index")[METRICAS]


def resumir_metricas(tabla):
    """Media y desviación entre ajustes (ddof=1) de cada métrica. Devuelve un dict `pr_auc_media`, `pr_auc_desv`, ..."""
    resumen = {}
    for m in tabla.columns:
        resumen[f"{m}_media"] = float(tabla[m].mean())
        resumen[f"{m}_desv"] = float(tabla[m].std(ddof=1))
    return resumen


# ---------------------------------------------------------------------------
# Elección de la combinación y del umbral
# ---------------------------------------------------------------------------

def resumen_rejilla(resultados, y_val, umbral=UMBRAL_REFERENCIA):
    """Tabla con una fila por combinación: hiperparámetros y media y desviación entre ajustes de las 5 métricas."""
    filas = []
    for nombre, r in resultados.items():
        tabla = metricas_por_ajuste(y_val, r["probas"], umbral)
        filas.append({"combinacion": nombre, **r["params"], **resumir_metricas(tabla)})
    return pd.DataFrame(filas).set_index("combinacion")


def elegir_combinacion(resumen, tolerancia=TOLERANCIA_EMPATE, orden=ORDEN_SIMPLICIDAD_ARBOL):
    """Elige por PR-AUC media; entre las empatadas con la mejor, la más simple según `orden`.

    `resumen`: DataFrame con las columnas de `orden` y `pr_auc_media`. Empatada = su PR-AUC
    media dista de la mejor `tolerancia` o menos (fase 6, decisión 5). La más simple es la
    primera según `orden`, lista de (hiperparámetro, ascendente) por prioridad; a igualdad
    total, la de mayor PR-AUC media. Devuelve (fila elegida como Series, DataFrame con las empatadas).
    """
    mejor = resumen["pr_auc_media"].max()
    empatadas = resumen[resumen["pr_auc_media"] >= mejor - tolerancia]
    columnas = [p for p, _ in orden] + ["pr_auc_media"]
    ascendente = [asc for _, asc in orden] + [False]
    ordenadas = empatadas.sort_values(columnas, ascending=ascendente)
    return ordenadas.iloc[0], ordenadas


def curva_f1(y_real, proba):
    """Devuelve (umbrales, precisión, recall, F1) de todos los umbrales posibles de `proba`."""
    precision, recall, umbrales = precision_recall_curve(y_real, proba)
    # El último punto de la curva (precisión 1, recall 0) no tiene umbral
    precision, recall = precision[:-1], recall[:-1]
    suma = precision + recall
    f1 = np.divide(2 * precision * recall, suma, out=np.zeros_like(suma), where=suma > 0)
    return umbrales, precision, recall, f1


def umbral_maximo_f1(y_val, probas):
    """Umbral que maximiza el F1 sobre las predicciones de validación de todos los ajustes, juntas.

    `y_val` y `probas`: dicts por id de ajuste. Devuelve (umbral, F1 conjunto). Cada turbina
    aparece en la validación de 4 de los 8 ajustes, así que pesa lo mismo que las demás.
    """
    ids = list(probas)
    y_junto = np.concatenate([np.asarray(y_val[a]) for a in ids])
    p_junto = np.concatenate([probas[a] for a in ids])
    umbrales, _, _, f1 = curva_f1(y_junto, p_junto)
    mejor = int(np.argmax(f1))
    return float(umbrales[mejor]), float(f1[mejor])


def metricas_con_umbral(y_val, probas, umbral):
    """Precisión, recall y F1 y matriz de confusión con `umbral`, por ajuste y con todos juntos.

    Devuelve (tabla por ajuste con una fila `conjunto` al final, dict de matrices por ajuste y `conjunto`).
    """
    ids = list(probas)
    filas, matrices = {}, {}
    for a in ids:
        filas[a] = calcular_metricas(y_val[a], probas[a], umbral)
        matrices[a] = matriz_confusion(y_val[a], probas[a], umbral)
    y_junto = np.concatenate([np.asarray(y_val[a]) for a in ids])
    p_junto = np.concatenate([probas[a] for a in ids])
    filas["conjunto"] = calcular_metricas(y_junto, p_junto, umbral)
    matrices["conjunto"] = matriz_confusion(y_junto, p_junto, umbral)
    tabla = pd.DataFrame.from_dict(filas, orient="index")[METRICAS]
    tn_fp_fn_tp = pd.DataFrame({k: m.ravel() for k, m in matrices.items()},
                               index=["VN", "FP", "FN", "VP"]).T
    return pd.concat([tabla, tn_fp_fn_tp], axis=1), matrices


def elegir_modelo(modelo, resultados, y_val, tolerancia=TOLERANCIA_EMPATE):
    """Elige la combinación de `modelo` (PR-AUC media, empates a `tolerancia`, la más simple) y su umbral de F1 máximo.

    `resultados`: salida de `ejecutar_rejilla`. Devuelve un dict con `resumen` (todas las
    combinaciones), `empatadas`, `nombre`, `params`, `probas` de la elegida, `umbral`,
    `f1_conjunto` y `sensibilidad` (combinación elegida con otras tolerancias). Solo usa validación.
    """
    espec = especificacion_modelo(modelo)
    resumen = resumen_rejilla(resultados, y_val)
    elegida, empatadas = elegir_combinacion(resumen, tolerancia, espec["orden"])
    nombre = elegida.name
    probas = resultados[nombre]["probas"]
    umbral, f1_conjunto = umbral_maximo_f1(y_val, probas)
    sensibilidad = {tol: elegir_combinacion(resumen, tol, espec["orden"])[0].name for tol in (0.0, 0.005, 0.01, 0.02, 0.05)}
    return {"resumen": resumen, "empatadas": empatadas, "nombre": nombre, "params": resultados[nombre]["params"],
            "probas": probas, "umbral": umbral, "f1_conjunto": f1_conjunto, "sensibilidad": sensibilidad}


# ---------------------------------------------------------------------------
# Comparación de modelos (mismos ajustes, mismas métricas)
# ---------------------------------------------------------------------------

def tabla_comparativa(modelos, y_val):
    """Tabla con una fila por modelo: PR-AUC y ROC-AUC (media y desviación entre ajustes) y, con el umbral propio, precisión, recall, F1 y matriz.

    `modelos`: {nombre: {"probas": {ajuste: probabilidades}, "umbral": float}}. La PR-AUC y la
    ROC-AUC no dependen del umbral. Precisión, recall y F1 se dan con los 8 ajustes juntos
    (`_conjunta`) y como media y desviación entre ajustes; la matriz (VN, FP, FN, VP) es la de los ajustes juntos.
    """
    filas = {}
    for nombre, m in modelos.items():
        por_ajuste = metricas_por_ajuste(y_val, m["probas"])
        con_umbral, _ = metricas_con_umbral(y_val, m["probas"], m["umbral"])
        ajustes = con_umbral.drop(index="conjunto")
        conjunta = con_umbral.loc["conjunto"]
        filas[nombre] = {
            "pr_auc_media": por_ajuste["pr_auc"].mean(), "pr_auc_desv": por_ajuste["pr_auc"].std(ddof=1),
            "roc_auc_media": por_ajuste["roc_auc"].mean(), "roc_auc_desv": por_ajuste["roc_auc"].std(ddof=1),
            "umbral": m["umbral"],
            "precision_conjunta": conjunta["precision"], "recall_conjunta": conjunta["recall"], "f1_conjunta": conjunta["f1"],
            "precision_media": ajustes["precision"].mean(), "recall_media": ajustes["recall"].mean(),
            "f1_media": ajustes["f1"].mean(), "f1_desv": ajustes["f1"].std(ddof=1),
            "VN": int(conjunta["VN"]), "FP": int(conjunta["FP"]), "FN": int(conjunta["FN"]), "VP": int(conjunta["VP"]),
        }
    return pd.DataFrame(filas).T


def tabla_pr_auc_por_ajuste(modelos, y_val):
    """PR-AUC de cada modelo en cada ajuste, con la prevalencia de la validación de cada ajuste (el nivel del azar)."""
    tabla = pd.DataFrame({nombre: {a: average_precision_score(y_val[a], p) for a, p in m["probas"].items()}
                          for nombre, m in modelos.items()})
    tabla["prevalencia"] = [float(np.mean(y_val[a])) for a in tabla.index]
    return tabla


def particion_del_ajuste(id_ajuste):
    """Número de partición de un id de ajuste: `p2_A->B` -> 2."""
    return int(id_ajuste.split("_")[0].removeprefix("p"))


def pr_auc_por_particiones(tabla_pr_auc, grupos=((0, 1), (2, 3))):
    """Media de cada columna de PR-AUC por grupos de particiones (por defecto 0 y 1 frente a 2 y 3).

    Las particiones 2 y 3 son las que separan las turbinas 12 y 13 en bloques distintos (fase 4).
    """
    particiones = tabla_pr_auc.index.map(particion_del_ajuste)
    return pd.DataFrame({f"particiones {' y '.join(map(str, g))}": tabla_pr_auc[particiones.isin(g)].mean() for g in grupos}).T


def comparar_emparejado(pr_auc_a, pr_auc_b, grupos=((0, 1), (2, 3))):
    """Diferencia de PR-AUC `a - b` ajuste a ajuste: media, desviación (ddof=1), ajustes a favor de `a` y por particiones.

    `pr_auc_a` y `pr_auc_b`: Series con la PR-AUC por ajuste (mismo índice). Devuelve (Series con la
    diferencia por ajuste, dict con `media`, `desv`, `a_favor`, `n` y `por_particiones`: la media de la
    diferencia en cada grupo de particiones, por defecto 0 y 1 frente a 2 y 3).
    """
    if list(pr_auc_a.index) != list(pr_auc_b.index):
        raise ValueError("Las dos PR-AUC deben tener los mismos ajustes en el mismo orden")
    dif = pr_auc_a - pr_auc_b
    particiones = dif.index.map(particion_del_ajuste)
    resumen = {"media": float(dif.mean()), "desv": float(dif.std(ddof=1)), "a_favor": int((dif > 0).sum()),
               "n": int(len(dif)),
               "por_particiones": {f"particiones {' y '.join(map(str, g))}": float(dif[particiones.isin(g)].mean())
                                   for g in grupos}}
    return dif, resumen


def comparar_ablacion(y_val, base, variante, nombre_base="base", nombre_variante="variante"):
    """Compara una variante (ablación) con su modelo de referencia, con los mismos ajustes y cada una con su umbral propio.

    `base` y `variante`: {"probas": {ajuste: probabilidades}, "umbral": float}. Devuelve un dict con
    `comparativa` (`tabla_comparativa` de las dos), `pr_auc_por_ajuste` (con la prevalencia y la columna
    `diferencia (variante - base)`), `por_particiones` (PR-AUC media de 0 y 1 frente a 2 y 3) y `emparejado`
    (media, desviación y ajustes a favor de la variante de esa diferencia, y su media por particiones).
    """
    modelos = {nombre_base: base, nombre_variante: variante}
    pr = tabla_pr_auc_por_ajuste(modelos, y_val)
    dif, emparejado = comparar_emparejado(pr[nombre_variante], pr[nombre_base])
    pr["diferencia (variante - base)"] = dif
    return {"comparativa": tabla_comparativa(modelos, y_val), "pr_auc_por_ajuste": pr,
            "por_particiones": pr_auc_por_particiones(pr[[nombre_base, nombre_variante]]), "emparejado": emparejado}


def resumir_importancias(tabla):
    """Resumen de una tabla grupos x ajustes de caídas de PR-AUC: media, desviación y ajustes con caída positiva."""
    return pd.DataFrame({"caida_media": tabla.mean(axis=1), "caida_desv": tabla.std(axis=1, ddof=1),
                         "ajustes_con_caida_positiva": (tabla > 0).sum(axis=1)}).sort_values("caida_media", ascending=False)


# ---------------------------------------------------------------------------
# Gráficas (Figure de matplotlib, sin pyplot: no abren ventanas)
# ---------------------------------------------------------------------------

def figura_curvas_pr(y_val, probas, titulo="Curvas Precision-Recall por ajuste"):
    """Una curva Precision-Recall por ajuste, con su PR-AUC en la leyenda y la prevalencia de cada uno."""
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    for a, p in probas.items():
        precision, recall, _ = precision_recall_curve(y_val[a], p)
        ax.plot(recall, precision, lw=1.2, label=f"{a} (PR-AUC {average_precision_score(y_val[a], p):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisión")
    ax.set_title(titulo)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def figura_curvas_roc(y_val, probas, titulo="Curvas ROC por ajuste"):
    """Una curva ROC por ajuste (complemento de la curva Precision-Recall)."""
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    for a, p in probas.items():
        fpr, tpr, _ = roc_curve(y_val[a], p)
        ax.plot(fpr, tpr, lw=1.2, label=f"{a} (ROC-AUC {roc_auc_score(y_val[a], p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Recall")
    ax.set_title(titulo)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def figura_pr_comparativa(modelos, y_val, titulo="Curva Precision-Recall, ajustes juntos"):
    """Una curva Precision-Recall por modelo con las predicciones de los 8 ajustes juntas, y la prevalencia como línea de azar.

    `modelos`: {nombre: {"probas": {ajuste: probabilidades}, "umbral": float}}. Cada modelo
    junta las probabilidades de sus propios 8 ajustes (modelos distintos, escalas distintas).
    """
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    prevalencia = None
    for nombre, m in modelos.items():
        ids = list(m["probas"])
        y_junto = np.concatenate([np.asarray(y_val[a]) for a in ids])
        p_junto = np.concatenate([m["probas"][a] for a in ids])
        precision, recall, _ = precision_recall_curve(y_junto, p_junto)
        ax.plot(recall, precision, lw=1.3, label=f"{nombre} (PR-AUC conjunta {average_precision_score(y_junto, p_junto):.3f})")
        prevalencia = float(y_junto.mean())
    ax.axhline(prevalencia, color="k", ls="--", lw=0.8, label=f"azar (prevalencia {prevalencia:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisión")
    ax.set_title(titulo)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def figura_matriz_confusion(matriz, titulo="Matriz de confusión"):
    """Dibuja una matriz de confusión 2x2 con los recuentos."""
    fig = Figure(figsize=(4.5, 4))
    ax = fig.subplots()
    ax.imshow(matriz, cmap="Blues")
    ax.set_xticks([0, 1], CLASES, fontsize=8)
    ax.set_yticks([0, 1], CLASES, fontsize=8)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontsize=9)
    maximo = matriz.max()
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(matriz[i, j]):,}".replace(",", "."), ha="center", va="center",
                    color="white" if matriz[i, j] > maximo / 2 else "black")
    fig.tight_layout()
    return fig


def figura_f1_umbral(y_val, probas, umbral, titulo="F1 según el umbral (ajustes juntos)"):
    """F1, precisión y recall según el umbral, con todos los ajustes juntos, y el umbral elegido."""
    y_junto = np.concatenate([np.asarray(y_val[a]) for a in probas])
    p_junto = np.concatenate([probas[a] for a in probas])
    umbrales, precision, recall, f1 = curva_f1(y_junto, p_junto)
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(umbrales, f1, label="F1")
    ax.plot(umbrales, precision, label="precisión", alpha=0.6)
    ax.plot(umbrales, recall, label="recall", alpha=0.6)
    ax.axvline(umbral, color="k", ls="--", lw=0.8, label=f"umbral elegido {umbral:.3f}")
    ax.set_xlabel("Umbral de decisión")
    ax.set_title(titulo)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Importancia de variables por permutación (solo con datos de validación)
# ---------------------------------------------------------------------------

def grupos_importancia(columnas_salida):
    """Grupos de columnas (del preprocesador) cuya importancia se mide: cada sensor, el estado y el clima.

    Devuelve {nombre: [columnas]}. El estado (si entra) agrupa todas sus columnas one-hot, que se
    permutan juntas. `viento`, `temperatura_exterior` y `clima` (los dos anteriores) son grupos extra.
    """
    grupos = {c: [c] for c in COLUMNAS_SENSORES}
    estado = [c for c in columnas_salida if c.startswith(COLUMNA_ESTADO)]
    if estado:
        grupos["status_type_id"] = estado
    grupos["viento"] = list(GRUPOS_CLIMA["viento"])
    grupos["temperatura_exterior"] = list(GRUPOS_CLIMA["temperatura_exterior"])
    grupos["clima"] = grupos["viento"] + grupos["temperatura_exterior"]
    return grupos


def importancia_permutacion_ajuste(pipeline, X_val, y_val, n_repeticiones=3, max_filas=MAX_FILAS_IMPORTANCIA,
                                   semilla=SEMILLA_MODELO):
    """Caída de la PR-AUC al permutar cada grupo de columnas, con un pipeline ya ajustado y datos de validación.

    El preprocesador se aplica una sola vez; se permuta cada grupo (todas sus columnas con la misma
    permutación de filas) en la matriz ya transformada y se vuelve a predecir con el estimador. Se
    usa una muestra aleatoria de `max_filas` filas de la validación, la misma para todos los grupos.
    Devuelve (Series con la caída media de PR-AUC por grupo, PR-AUC sin permutar en esa muestra).
    """
    rng = np.random.default_rng(semilla)
    Z = pipeline[:-1].transform(X_val)
    modelo = pipeline.named_steps["modelo"]
    y = np.asarray(y_val)
    if len(y) > max_filas:
        elegidas = np.sort(rng.choice(len(y), size=max_filas, replace=False))
        Z, y = Z.iloc[elegidas].reset_index(drop=True), y[elegidas]
    base = float(average_precision_score(y, modelo.predict_proba(Z)[:, 1]))
    caidas = {}
    for nombre, columnas in grupos_importancia(list(Z.columns)).items():
        original = Z[columnas].to_numpy().copy()
        valores = []
        for _ in range(n_repeticiones):
            Z[columnas] = original[rng.permutation(len(y))]
            valores.append(base - average_precision_score(y, modelo.predict_proba(Z)[:, 1]))
        Z[columnas] = original
        caidas[nombre] = float(np.mean(valores))
    return pd.Series(caidas), base


def _ajustar_y_medir_importancia(modelo, params, X, y, par, con_estado, n_repeticiones, max_filas):
    """Ajusta la combinación con el train de un ajuste y mide la importancia con su validación."""
    pipeline = construir_pipeline_modelo(modelo, params, con_estado).fit(X.iloc[par["idx_train"]], y.iloc[par["idx_train"]])
    return importancia_permutacion_ajuste(pipeline, X.iloc[par["idx_val"]], y.iloc[par["idx_val"]],
                                          n_repeticiones, max_filas)


def importancia_por_ajuste(modelo, params, X, y, pares, con_estado=False, n_repeticiones=3,
                           max_filas=MAX_FILAS_IMPORTANCIA, n_jobs=None):
    """Importancia por permutación en cada ajuste: ajusta con su train y permuta sobre su validación.

    Devuelve (DataFrame grupos x ajustes con la caída de PR-AUC, Series con la PR-AUC sin permutar de
    cada ajuste en la muestra). Solo usa train y validación de `pares`.
    """
    espec = especificacion_modelo(modelo)
    n_jobs = espec["ajustes_a_la_vez"] if n_jobs is None else n_jobs
    resultados = Parallel(n_jobs=n_jobs, prefer=espec["paralelo"])(
        delayed(_ajustar_y_medir_importancia)(modelo, params, X, y, p, con_estado, n_repeticiones, max_filas)
        for p in pares)
    tabla = pd.DataFrame({p["id"]: r[0] for p, r in zip(pares, resultados)})
    base = pd.Series({p["id"]: r[1] for p, r in zip(pares, resultados)})
    return tabla, base


def importancias_impureza(pipeline):
    """`feature_importances_` (impureza) de un Random Forest o árbol ya ajustado, por nombre de columna, ordenadas."""
    estimador = pipeline.named_steps["modelo"]
    if not hasattr(estimador, "feature_importances_"):
        raise ValueError(f"{type(estimador).__name__} no tiene feature_importances_")
    return pd.Series(estimador.feature_importances_, index=nombres_columnas_salida(pipeline)).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Leer el árbol en unidades reales
# ---------------------------------------------------------------------------

def leer_descripciones(carpeta_parque):
    """Dict `sensor_N_avg` -> "descripción (unidad)", leído de `feature_description.csv` (solo lectura)."""
    ruta = Path(carpeta_parque) / ARCHIVO_DESCRIPCION
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}")
    try:
        tabla = pd.read_csv(ruta, sep=";", encoding="utf-8")
    except UnicodeDecodeError:
        tabla = pd.read_csv(ruta, sep=";", encoding="latin-1")
    descripciones = {}
    for _, f in tabla.iterrows():
        # El CSV trae el símbolo de grado ya estropeado (U+FFFD): se muestra como "°" solo para leer
        unidad = str(f["unit"]).replace("�", "°")
        descripciones[f"{f['sensor_name']}_avg"] = f"{str(f[COLUMNA_DESCRIPCION]).strip()} ({unidad})"
    faltan = [c for c in COLUMNAS_SENSORES if c not in descripciones]
    if faltan:
        raise ValueError(f"Sin descripción para {faltan}")
    return descripciones


def _escalador_y_arbol(pipeline):
    """Devuelve (escalador, árbol) de un pipeline ajustado, comprobando que las columnas de salida son los 63 sensores en orden."""
    if nombres_columnas_salida(pipeline) != COLUMNAS_SENSORES:
        raise ValueError("El árbol no usa solo los 63 sensores en su orden: no se pueden deshacer los umbrales")
    escalador = pipeline.named_steps["preprocesador"].named_transformers_["sensores"]["escalador"]
    return escalador, pipeline.named_steps["modelo"]


def umbrales_reales(pipeline):
    """Umbral de cada nodo del árbol en unidades originales (deshaciendo el StandardScaler).

    Devuelve un array por nodo (NaN en las hojas). Solo para la lectura: el modelo no cambia.
    """
    escalador, arbol = _escalador_y_arbol(pipeline)
    t = arbol.tree_
    reales = np.full(t.node_count, np.nan)
    interno = t.children_left != -1
    f = t.feature[interno]
    reales[interno] = t.threshold[interno] * escalador.scale_[f] + escalador.mean_[f]
    return reales


def tabla_divisiones(pipeline, descripciones, niveles=3):
    """Tabla de las divisiones de los primeros `niveles` niveles del árbol, con umbral en unidades reales.

    Columnas: nodo, nivel, rama (camino desde la raíz), variable, descripción, umbral real y
    escalado, muestras del nodo y proporción ponderada de positivos (con `class_weight="balanced"`).
    """
    escalador, arbol = _escalador_y_arbol(pipeline)
    t = arbol.tree_
    reales = umbrales_reales(pipeline)
    filas = []

    def recorrer(nodo, nivel, rama):
        if t.children_left[nodo] == -1 or nivel >= niveles:
            return
        f = int(t.feature[nodo])
        nombre = COLUMNAS_SENSORES[f]
        filas.append({"nodo": nodo, "nivel": nivel, "rama": rama, "variable": nombre,
                      "descripcion": descripciones.get(nombre, nombre),
                      "regla": f"{nombre} <= {reales[nodo]:.4g}",
                      "umbral_real": float(reales[nodo]), "umbral_escalado": float(t.threshold[nodo]),
                      "muestras": int(t.n_node_samples[nodo]),
                      "positivos_ponderado": float(t.value[nodo][0, 1] / t.value[nodo][0].sum())})
        recorrer(t.children_left[nodo], nivel + 1, rama + " <=")
        recorrer(t.children_right[nodo], nivel + 1, rama + " >")

    recorrer(0, 0, "raíz")
    return pd.DataFrame(filas)


def texto_arbol(pipeline, descripciones, niveles=3):
    """Texto del árbol (hasta `niveles` niveles) con los umbrales en unidades reales, al estilo de `export_text`.

    Cada nodo muestra su número de muestras y la proporción ponderada de positivos
    (con `class_weight="balanced"` la raíz vale 0,5); las hojas, su clase.
    """
    escalador, arbol = _escalador_y_arbol(pipeline)
    t = arbol.tree_
    reales = umbrales_reales(pipeline)
    lineas = []

    def resumen(nodo):
        p1 = t.value[nodo][0, 1] / t.value[nodo][0].sum()
        return f"muestras={t.n_node_samples[nodo]}, positivos(ponderado)={p1:.2f}", p1

    def recorrer(nodo, nivel):
        sangria = "|   " * nivel
        texto, p1 = resumen(nodo)
        if t.children_left[nodo] == -1:
            lineas.append(f"{sangria}|--- hoja: clase {int(p1 > 0.5)} ({texto})")
        elif nivel >= niveles:
            lineas.append(f"{sangria}|--- ... el árbol sigue ({texto})")
        else:
            etiqueta = descripciones[COLUMNAS_SENSORES[int(t.feature[nodo])]]
            lineas.append(f"{sangria}|--- {etiqueta} <= {reales[nodo]:.4g}")
            recorrer(t.children_left[nodo], nivel + 1)
            lineas.append(f"{sangria}|--- {etiqueta} >  {reales[nodo]:.4g}")
            recorrer(t.children_right[nodo], nivel + 1)

    recorrer(0, 0)
    return "\n".join(lineas)


def figura_arbol(pipeline, descripciones, niveles=3):
    """Dibuja los primeros `niveles` niveles del árbol con los umbrales en unidades reales.

    Trabaja sobre una copia del árbol cuyos umbrales se pasan a unidades originales; el
    modelo del pipeline no se modifica.
    """
    _, arbol = _escalador_y_arbol(pipeline)
    copia = copy.deepcopy(arbol)
    reales = umbrales_reales(pipeline)
    interno = copia.tree_.children_left != -1
    copia.tree_.threshold[interno] = reales[interno]
    fig = Figure(figsize=(22, 9))
    FigureCanvasAgg(fig)   # plot_tree necesita un lienzo con renderizador (no usamos pyplot)
    ax = fig.subplots()
    plot_tree(copia, max_depth=niveles, feature_names=[descripciones[c] for c in COLUMNAS_SENSORES],
              class_names=["normal", "anomalía"], filled=True, impurity=False, proportion=False,
              fontsize=8, ax=ax, precision=3)
    ax.set_title("Árbol final (umbrales en unidades reales; verde/naranja = clase mayoritaria ponderada)", fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Guardar el modelo final con su umbral
# ---------------------------------------------------------------------------

def guardar_metadatos_modelo(metadatos, nombre, carpeta):
    """Guarda en JSON (umbral, hiperparámetros, criterio...) junto al modelo guardado en `carpeta`."""
    carpeta = Path(carpeta)
    if "raw" in carpeta.resolve().parts:
        raise ValueError(f"No se escribe en datos originales: {carpeta.resolve()}")
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / nombre
    ruta.write_text(json.dumps(metadatos, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


# ---------------------------------------------------------------------------
# Mostrar figuras en un notebook
# ---------------------------------------------------------------------------

def mostrar_figura(figura, dpi=100):
    """Muestra una Figure (creada sin pyplot) en un notebook, como imagen PNG.

    Las figuras sin pyplot no se pintan solas en Jupyter, así que se pasan a PNG en memoria.
    """
    from io import BytesIO

    from IPython.display import Image, display

    buffer = BytesIO()
    figura.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    display(Image(data=buffer.getvalue()))
