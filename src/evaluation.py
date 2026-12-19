"""Fase 8: evaluación final de los tres modelos de `models/`, importancia de variables, comprobación de sensibilidad y test.

Reglas que cumple este módulo:
- Todo lo de validación (métricas por turbina y por tipo de fallo, mejora relevante, importancia y
  sensibilidad) usa solo `train_validacion` y los 8 ajustes de la fase 4.
- Los umbrales de decisión son los de `models/*.json` (elegidos con validación en las fases 6 y 7);
  aquí no se elige ningún umbral ni se reentrena ningún modelo final.
- El test solo se toca en `evaluar_test`, que recibe el DataFrame ya cargado. La carga del test y
  la comprobación previa de que no existe ningún run de test se hacen en el notebook 04, con
  `src/tracking.py`, y una sola vez. Si ya existe el run de test, el notebook no carga el test y
  muestra lo registrado (`tablas_test_registrado`).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_validate

from src import tracking
from src.division import COLUMNA_TURBINA, GRUPOS_TURBINAS, comprobar_division, pares_validacion_cruzada
from src.modelos import (COLUMNAS_CLIMA, PARAMETROS_FIJOS_ARBOL, PARAMETROS_FIJOS_HGB, PARAMETROS_FIJOS_RF,
                         calcular_metricas, comparar_emparejado, construir_pipeline_modelo, especificacion_modelo,
                         figura_curvas_roc, figura_matriz_confusion, figura_pr_comparativa, matriz_confusion,
                         nombre_combinacion_modelo, predecir_con_umbral)
from src.pipelines import separar_x_y

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Los tres modelos que pasan al test (decisión del usuario, 2026-12-02): nombre del archivo en
# models/ -> clave del modelo en `src.modelos.MODELOS`, etiqueta `modelo` y fase de su registro en MLflow
# y parámetros fijos (los que no están en la rejilla).
MODELOS_FINALES = {
    "baseline_arbol": {"modelo": "arbol", "etiqueta": "arbol_decision", "fase": 6, "fijos": PARAMETROS_FIJOS_ARBOL},
    "random_forest": {"modelo": "random_forest", "etiqueta": "random_forest", "fase": 7, "fijos": PARAMETROS_FIJOS_RF},
    "hist_gradient_boosting": {"modelo": "hist_gradient_boosting", "etiqueta": "hist_gradient_boosting", "fase": 7,
                               "fijos": PARAMETROS_FIJOS_HGB},
}

# Combinaciones exactas que deben estar en models/ (decisión del usuario, 2026-12-02)
COMBINACIONES_ESPERADAS = {"baseline_arbol": "arbol_d3_h5000", "random_forest": "rf_n100_d5_h5000",
                           "hist_gradient_boosting": "hgb_lr0.02_i50_d2"}

# Tipo de cada turbina (fase 4): transformador, rodamiento o sana
TIPO_DE_TURBINA = {t: tipo for tipo, turbinas in GRUPOS_TURBINAS.items() for t in turbinas}
TIPOS_FALLO = ["transformador", "rodamiento"]

# Criterio de mejora relevante (decisión 2 del usuario, 2026-12-02): la diferencia emparejada media de
# PR-AUC debe ser mayor que su desviación entre ajustes y estar a favor en al menos 6 de los 8 ajustes.
MIN_AJUSTES_A_FAVOR = 6

# Grupos físicos para leer la importancia de variables (de feature_description.csv). Son las
# candidatas que cita la fase 8 y el clima de la limitación de las ventanas simultáneas.
GRUPOS_FISICOS = {
    "transformador": [f"sensor_{n}_avg" for n in range(40, 48)],
    "rodamiento_rotor": ["sensor_51_avg", "sensor_52_avg"],
    "clima": list(COLUMNAS_CLIMA),
}

# Columnas de la tabla larga de predicciones (una fila por fila de validación de cada ajuste, o del test)
COLUMNA_AJUSTE = "ajuste"
COLUMNA_REAL = "real"
COLUMNA_PROBA = "proba"
COLUMNA_DIA = "turbina_dia"   # ajuste, turbina y fecha: cada día de cada turbina cuenta por separado en cada ajuste (cada ajuste es un modelo distinto)
COLUMNA_TIPO = "tipo"
COLUMNA_TIEMPO = "time_stamp"
ID_TEST = "test"

# Comprobación de sensibilidad (fase 8, tarea 3)
COLUMNA_CONFLICTO = "conflicto_etiqueta"
TURBINA_POSTFALLO = 13                    # la única con datos posteriores al fallo (fase 3, decisión 11)
FILAS_POSTFALLO_ESPERADAS = 2618          # fase 3, decisión 11
INSTANTES_CONFLICTO_ESPERADOS = 9356      # fase 3 y fase 8, tarea 3

# Métricas que se calculan por grupo (turbina o tipo)
METRICAS_GRUPO = ["filas", "positivos", "negativos", "VP", "FN", "FP", "VN", "recall", "precision",
                  "tasa_falsas_alarmas", "pct_filas_marcadas", "pct_dias_con_falsa_alarma",
                  "pr_auc", "roc_auc"]
# Métricas del test que se registran en MLflow (run de test): por grupo y globales de cada modelo
METRICAS_GRUPO_TEST = ("recall", "precision", "tasa_falsas_alarmas", "pct_dias_con_falsa_alarma", "pr_auc", "roc_auc")
METRICAS_TEST_GLOBALES = ("pr_auc", "roc_auc", "precision", "recall", "f1", "VN", "FP", "FN", "VP")
SUFIJO_FRENTE_NEGATIVOS = "_frente_negativos_pr_auc"   # <modelo>_<tipo>_frente_negativos_pr_auc


# ---------------------------------------------------------------------------
# Carga y comprobación de los modelos finales
# ---------------------------------------------------------------------------

def parametros_rejilla(modelo, metadatos):
    """Hiperparámetros de la rejilla de `modelo` leídos del JSON de models/ (los que forman el nombre de la combinación)."""
    espec = especificacion_modelo(modelo)
    faltan = [p for _, p in espec["abreviaturas"] if p not in metadatos]
    if faltan:
        raise ValueError(f"Al JSON de {modelo} le faltan los hiperparámetros {faltan}")
    return {p: metadatos[p] for _, p in espec["abreviaturas"]}


def cargar_modelos_finales(carpeta, claves=tuple(MODELOS_FINALES)):
    """Carga los tres modelos de `models/` (`.joblib` y `.json`) y comprueba que son los esperados.

    Falla si falta un archivo, si la combinación no es la de `COMBINACIONES_ESPERADAS`, si el nombre
    no corresponde a los hiperparámetros del JSON o si el estimador cargado no tiene esos
    hiperparámetros. Devuelve {clave: {"pipeline", "metadatos", "params", "umbral", "modelo"}}.
    """
    carpeta = Path(carpeta)
    finales = {}
    for clave in claves:
        info = MODELOS_FINALES[clave]
        ruta_modelo, ruta_json = carpeta / f"{clave}.joblib", carpeta / f"{clave}.json"
        for ruta in (ruta_modelo, ruta_json):
            if not ruta.exists():
                raise FileNotFoundError(f"No existe {ruta}")
        metadatos = json.loads(ruta_json.read_text(encoding="utf-8"))
        params = parametros_rejilla(info["modelo"], metadatos)
        nombre = nombre_combinacion_modelo(info["modelo"], params)
        if nombre != metadatos["combinacion"] or nombre != COMBINACIONES_ESPERADAS[clave]:
            raise ValueError(f"{clave}: el JSON dice {metadatos['combinacion']}, sus parámetros dan {nombre} "
                             f"y se esperaba {COMBINACIONES_ESPERADAS[clave]}")
        pipeline = joblib.load(ruta_modelo)
        estimador = pipeline.named_steps["modelo"].get_params()
        distintos = {p: (estimador[p], v) for p, v in {**params, **info["fijos"]}.items() if estimador[p] != v}
        if distintos:
            raise ValueError(f"{clave}: el estimador cargado no tiene los hiperparámetros del JSON: {distintos}")
        if metadatos.get("con_estado"):
            raise ValueError(f"{clave}: el modelo final no debe llevar status_type_id")
        finales[clave] = {"pipeline": pipeline, "metadatos": metadatos, "params": params,
                          "umbral": float(metadatos["umbral_decision"]), "modelo": info["modelo"]}
    return finales


# ---------------------------------------------------------------------------
# Probabilidades de validación de los 8 ajustes (cross_validate con error_score="raise")
# ---------------------------------------------------------------------------

def probas_validacion(modelo, params, X, y, pares, n_jobs=None):
    """Entrena `modelo` con el train de cada ajuste y devuelve {id_ajuste: probabilidad de la clase 1 en su validación}.

    Usa `cross_validate` con los índices de `pares` como particiones y `error_score="raise"` (regla de
    las fases 7 y 8): un ajuste que falla muestra su error real. Los modelos de cada ajuste se piden con
    `return_estimator=True` y predicen después su propia validación. `n_jobs`: por defecto, los ajustes a
    la vez de `MODELOS[modelo]` (el Random Forest ya usa todos los núcleos dentro de cada ajuste).
    """
    espec = especificacion_modelo(modelo)
    n_jobs = espec["ajustes_a_la_vez"] if n_jobs is None else n_jobs
    particiones = [(p["idx_train"], p["idx_val"]) for p in pares]
    resultado = cross_validate(construir_pipeline_modelo(modelo, params), X, y, cv=particiones,
                               scoring="average_precision", error_score="raise", return_estimator=True,
                               n_jobs=n_jobs)
    probas = {}
    for p, estimador in zip(pares, resultado["estimator"]):
        probas[p["id"]] = estimador.predict_proba(X.iloc[p["idx_val"]])[:, 1]
    # La PR-AUC que calculó cross_validate debe ser la misma que la de las probabilidades devueltas
    recalculada = np.array([average_precision_score(y.iloc[p["idx_val"]], probas[p["id"]]) for p in pares])
    if not np.allclose(recalculada, resultado["test_score"], atol=1e-12):
        raise ValueError("La PR-AUC de cross_validate no coincide con la de las probabilidades devueltas")
    return probas


def reales_validacion(y, pares):
    """{id_ajuste: clase real de su validación} como arrays."""
    return {p["id"]: y.iloc[p["idx_val"]].to_numpy() for p in pares}


def comprobar_frente_a_registro(clave, probas, y_val, datos_ejecucion, umbral, raiz=tracking.RAIZ_PROYECTO):
    """Compara las probabilidades recalculadas de un modelo final con su registro de las fases 6 y 7 en MLflow.

    Llama a `tracking.comparar_con_registro` (solo lectura). Devuelve la lista de diferencias (vacía = coincide).
    """
    info = MODELOS_FINALES[clave]
    nombre = COMBINACIONES_ESPERADAS[clave]
    return tracking.comparar_con_registro({nombre: {"probas": probas}}, y_val, info["etiqueta"], info["fase"],
                                          nombre, {"umbral": umbral}, datos_ejecucion, raiz)


# ---------------------------------------------------------------------------
# Tabla larga de predicciones y métricas por grupo (turbina o tipo de fallo)
# ---------------------------------------------------------------------------

def tabla_larga(datos, pares, y_val, probas):
    """Una fila por fila de validación de cada ajuste: ajuste, turbina, tipo, turbina-día (por ajuste), clase real y probabilidad.

    `datos` es el DataFrame del que salen los índices de `pares` (train_validacion o el test). Cada
    turbina aparece en la validación de 4 ajustes, predicha cada vez por un modelo distinto.
    """
    partes = []
    turbinas = datos[COLUMNA_TURBINA].to_numpy()
    dias = pd.to_datetime(datos[COLUMNA_TIEMPO]).dt.strftime("%Y-%m-%d").to_numpy()
    for p in pares:
        if len(y_val[p["id"]]) != len(p["idx_val"]) or len(probas[p["id"]]) != len(p["idx_val"]):
            raise ValueError(f"Longitudes distintas en el ajuste {p['id']}")
        partes.append(pd.DataFrame({COLUMNA_AJUSTE: p["id"], COLUMNA_TURBINA: turbinas[p["idx_val"]],
                                    COLUMNA_DIA: p["id"] + "|" + turbinas[p["idx_val"]].astype(str) + "|" + dias[p["idx_val"]],
                                    COLUMNA_REAL: y_val[p["id"]],
                                    COLUMNA_PROBA: probas[p["id"]]}))
    larga = pd.concat(partes, ignore_index=True)
    larga[COLUMNA_TIPO] = larga[COLUMNA_TURBINA].map(TIPO_DE_TURBINA)
    if larga[COLUMNA_TIPO].isna().any():
        raise ValueError("Hay turbinas sin tipo en GRUPOS_TURBINAS")
    return larga


def metricas_grupo(real, proba, dia, umbral):
    """Métricas de un grupo de filas (una turbina o un tipo) con `umbral`.

    Algunas no existen en todos los grupos y se dejan como NaN a propósito (no es un fallo):
    `recall`, `pr_auc` y `roc_auc` sin positivos (turbinas sanas); `precision` si no se marca
    ninguna fila; `tasa_falsas_alarmas` sin negativos. `pct_dias_con_falsa_alarma`: de los días-turbina
    (`dia` = "ajuste|turbina|fecha") con alguna fila negativa, % con al menos un falso positivo (un día
    con alguna revisión innecesaria de esa turbina).
    """
    real, proba = np.asarray(real), np.asarray(proba)
    pred = predecir_con_umbral(proba, umbral)
    vp = int(((pred == 1) & (real == 1)).sum())
    fn = int(((pred == 0) & (real == 1)).sum())
    fp = int(((pred == 1) & (real == 0)).sum())
    vn = int(((pred == 0) & (real == 0)).sum())
    positivos, negativos = vp + fn, fp + vn
    dias_negativos = pd.Series(pred[real == 0] == 1).groupby(np.asarray(dia)[real == 0]).any()
    dos_clases = positivos > 0 and negativos > 0
    return {
        "filas": len(real), "positivos": positivos, "negativos": negativos, "VP": vp, "FN": fn, "FP": fp, "VN": vn,
        "recall": vp / positivos if positivos else np.nan,
        "precision": vp / (vp + fp) if vp + fp else np.nan,
        "tasa_falsas_alarmas": fp / negativos if negativos else np.nan,
        "pct_filas_marcadas": 100 * (vp + fp) / len(real),
        "pct_dias_con_falsa_alarma": 100 * float(dias_negativos.mean()) if len(dias_negativos) else np.nan,
        "pr_auc": float(average_precision_score(real, proba)) if dos_clases else np.nan,
        "roc_auc": float(roc_auc_score(real, proba)) if dos_clases else np.nan,
    }


def metricas_por_grupo(larga, columna, umbral):
    """Métricas por grupo (`columna` = turbina o tipo), con las filas de todos los ajustes juntas.

    Añade la PR-AUC media y su desviación entre los ajustes en que el grupo tiene las dos clases
    (`pr_auc_media_ajustes`, `pr_auc_desv_ajustes`, `n_ajustes`); con un solo ajuste (test) la desviación es NaN.
    """
    filas = {}
    for valor, g in larga.groupby(columna):
        fila = metricas_grupo(g[COLUMNA_REAL], g[COLUMNA_PROBA], g[COLUMNA_DIA], umbral)
        por_ajuste = [average_precision_score(a[COLUMNA_REAL], a[COLUMNA_PROBA])
                      for _, a in g.groupby(COLUMNA_AJUSTE) if a[COLUMNA_REAL].nunique() == 2]
        fila["n_ajustes"] = int(g[COLUMNA_AJUSTE].nunique())
        fila["pr_auc_media_ajustes"] = float(np.mean(por_ajuste)) if por_ajuste else np.nan
        fila["pr_auc_desv_ajustes"] = float(np.std(por_ajuste, ddof=1)) if len(por_ajuste) > 1 else np.nan
        if columna == COLUMNA_TURBINA:
            fila[COLUMNA_TIPO] = TIPO_DE_TURBINA[valor]
        filas[valor] = fila
    return pd.DataFrame.from_dict(filas, orient="index")


def pr_auc_tipo_frente_negativos(larga, tipo):
    """PR-AUC por ajuste de los positivos de `tipo` frente a TODOS los negativos de la validación del ajuste.

    Mide si el modelo ordena por encima los instantes previos a ese tipo de fallo respecto al
    funcionamiento normal de las tres turbinas del bloque (es lo que decide una alarma).
    Devuelve una Series por ajuste.
    """
    resultado = {}
    for ajuste, g in larga.groupby(COLUMNA_AJUSTE):
        sub = g[(g[COLUMNA_REAL] == 0) | (g[COLUMNA_TIPO] == tipo)]
        if sub[COLUMNA_REAL].nunique() == 2:
            resultado[ajuste] = float(average_precision_score(sub[COLUMNA_REAL], sub[COLUMNA_PROBA]))
    return pd.Series(resultado, dtype=float)


def resumen_por_grupos(larga, umbral):
    """Las tres agrupaciones de la decisión 1 del usuario: conjunto, por turbina y por tipo de fallo.

    Devuelve un dict con `conjunto` (una fila), `turbina` y `tipo` (DataFrames) y
    `tipo_frente_negativos` (PR-AUC media por tipo de sus positivos frente a todos los negativos).
    """
    conjunto = metricas_grupo(larga[COLUMNA_REAL], larga[COLUMNA_PROBA], larga[COLUMNA_DIA], umbral)
    frente = {t: pr_auc_tipo_frente_negativos(larga, t) for t in TIPOS_FALLO}
    return {"conjunto": pd.DataFrame([conjunto], index=["conjunto"]),
            "turbina": metricas_por_grupo(larga, COLUMNA_TURBINA, umbral),
            "tipo": metricas_por_grupo(larga, COLUMNA_TIPO, umbral),
            "tipo_frente_negativos": pd.DataFrame({t: {"pr_auc_media": s.mean(), "pr_auc_desv": s.std(ddof=1),
                                                       "n_ajustes": len(s)} for t, s in frente.items()}).T}


# ---------------------------------------------------------------------------
# Mejora relevante entre modelos (decisión 2 del usuario, 2026-12-02)
# ---------------------------------------------------------------------------

def veredicto_mejora(diferencia, minimo=MIN_AJUSTES_A_FAVOR):
    """Aplica el criterio de mejora relevante a la diferencia de PR-AUC `a - b` por ajuste.

    Gana `a` si la media es positiva, mayor que la desviación (ddof=1) y `a` va por delante en al
    menos `minimo` ajustes; gana `b` en el caso simétrico. Devuelve "a", "b" o "ninguno".
    """
    media, desv = float(diferencia.mean()), float(diferencia.std(ddof=1))
    if media > 0 and media > desv and int((diferencia > 0).sum()) >= minimo:
        return "a"
    if media < 0 and -media > desv and int((diferencia < 0).sum()) >= minimo:
        return "b"
    return "ninguno"


def tabla_mejoras(pr_auc_por_ajuste, modelos):
    """Comparación emparejada de cada par de modelos con el criterio de mejora relevante.

    `pr_auc_por_ajuste`: DataFrame ajustes x modelos. Devuelve un DataFrame con una fila por par
    (`a - b`): media, desviación, ajustes a favor de `a`, medias por particiones y el veredicto.
    """
    filas = []
    for i, a in enumerate(modelos):
        for b in modelos[i + 1:]:
            dif, res = comparar_emparejado(pr_auc_por_ajuste[a], pr_auc_por_ajuste[b])
            ganador = {"a": a, "b": b, "ninguno": "ninguno"}[veredicto_mejora(dif)]
            filas.append({"comparacion": f"{a} - {b}", "media": res["media"], "desv": res["desv"],
                          "a_favor_de_a": res["a_favor"], "n": res["n"],
                          **{f"media_{k.replace(' ', '_')}": v for k, v in res["por_particiones"].items()},
                          "mejora_relevante": ganador})
    return pd.DataFrame(filas).set_index("comparacion")


# ---------------------------------------------------------------------------
# Lectura de la importancia de variables
# ---------------------------------------------------------------------------

def grupo_fisico(variable):
    """Grupo físico de una variable (transformador, rodamiento_rotor, clima) u "otro"; los grupos extra se devuelven tal cual."""
    if variable in ("viento", "temperatura_exterior", "clima", "status_type_id"):
        return f"grupo {variable}"
    for nombre, columnas in GRUPOS_FISICOS.items():
        if variable in columnas:
            return nombre
    return "otro"


def anotar_importancias(resumen, descripciones):
    """Añade a una tabla de importancias (índice = variable o grupo) su descripción y su grupo físico."""
    anotada = resumen.copy()
    anotada.insert(0, "grupo_fisico", [grupo_fisico(v) for v in anotada.index])
    anotada.insert(0, "descripcion", [descripciones.get(v, "(grupo de variables)") for v in anotada.index])
    return anotada


def importancia_por_grupo_fisico(resumen_permutacion):
    """Puesto (1 = más importante, entre todas las filas) y caída media de cada variable de los grupos físicos."""
    puestos = {v: i + 1 for i, v in enumerate(resumen_permutacion.index)}
    filas = []
    for grupo, columnas in GRUPOS_FISICOS.items():
        for c in columnas:
            filas.append({"grupo_fisico": grupo, "variable": c, "puesto": puestos[c],
                          "caida_media": resumen_permutacion.loc[c, "caida_media"],
                          "ajustes_con_caida_positiva": resumen_permutacion.loc[c, "ajustes_con_caida_positiva"]})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Comprobación de sensibilidad (sobre la validación cruzada)
# ---------------------------------------------------------------------------

def mascara_conflictos(datos):
    """Filas con `conflicto_etiqueta = True`; falla si no son los 9.356 instantes de la fase 3."""
    mascara = datos[COLUMNA_CONFLICTO].to_numpy(dtype=bool)
    if int(mascara.sum()) != INSTANTES_CONFLICTO_ESPERADOS:
        raise ValueError(f"Se esperaban {INSTANTES_CONFLICTO_ESPERADOS} instantes con conflicto y hay {int(mascara.sum())}")
    return mascara


def mascara_postfallo(datos, eventos):
    """Filas de la turbina 13 posteriores al final de su evento `anomaly` (fase 3, decisión 11).

    El final se lee de `event_info.csv` (`eventos`, ya cargado). Falla si no salen las 2.618 filas
    esperadas o si alguna tiene `target = 1`.
    """
    anomalia = eventos[(eventos[COLUMNA_TURBINA] == TURBINA_POSTFALLO) & (eventos["event_label"] == "anomaly")]
    if len(anomalia) != 1:
        raise ValueError(f"Se esperaba un evento anomaly de la turbina {TURBINA_POSTFALLO} y hay {len(anomalia)}")
    fin = pd.Timestamp(anomalia["event_end"].iloc[0])
    mascara = ((datos[COLUMNA_TURBINA] == TURBINA_POSTFALLO) & (pd.to_datetime(datos[COLUMNA_TIEMPO]) > fin)).to_numpy()
    if int(mascara.sum()) != FILAS_POSTFALLO_ESPERADAS:
        raise ValueError(f"Se esperaban {FILAS_POSTFALLO_ESPERADAS} filas posteriores al fallo y hay {int(mascara.sum())}")
    if datos.loc[mascara, "target"].any():
        raise ValueError("Hay filas posteriores al fallo con target = 1")
    return mascara


def quitar_de_validacion(y_val, probas, pares, mascara):
    """Quita de la validación de cada ajuste las filas marcadas en `mascara` (posicional sobre los datos), sin reentrenar.

    Devuelve (y_val, probas) filtrados y el número de filas quitadas por ajuste.
    """
    y_f, p_f, quitadas = {}, {}, {}
    for p in pares:
        conservar = ~mascara[p["idx_val"]]
        y_f[p["id"]], p_f[p["id"]] = y_val[p["id"]][conservar], probas[p["id"]][conservar]
        quitadas[p["id"]] = int((~conservar).sum())
    return y_f, p_f, quitadas


def datos_sin(datos, mascara):
    """Datos sin las filas de `mascara`, con el índice reiniciado (los índices de los ajustes son posicionales)."""
    return datos[~mascara].reset_index(drop=True)


def probas_reentrenando_sin(modelo, params, datos, asignacion, mascara):
    """Repite los 8 ajustes sin las filas de `mascara` en train ni en validación (reentrenando).

    Devuelve (pares, y_val, probas) de los datos filtrados. Usa `probas_validacion` (error_score="raise").
    """
    filtrados = datos_sin(datos, mascara)
    X, y = separar_x_y(filtrados)
    pares = pares_validacion_cruzada(filtrados, asignacion)
    return pares, reales_validacion(y, pares), probas_validacion(modelo, params, X, y, pares)


def tabla_pr_auc(y_val, probas_por_modelo):
    """PR-AUC y ROC-AUC por ajuste de cada modelo, y la prevalencia de cada ajuste (nivel del azar de la PR-AUC)."""
    tabla = {}
    for clave, probas in probas_por_modelo.items():
        tabla[f"{clave}"] = {a: average_precision_score(y_val[a], p) for a, p in probas.items()}
    pr = pd.DataFrame(tabla)
    roc = pd.DataFrame({clave: {a: roc_auc_score(y_val[a], p) for a, p in probas.items()}
                        for clave, probas in probas_por_modelo.items()})
    pr["prevalencia"] = [float(np.mean(y_val[a])) for a in pr.index]
    return pr, roc


def comparar_variante(pr_base, pr_variante, roc_base, roc_variante, modelos):
    """Diferencia (variante - base) de PR-AUC y ROC-AUC por modelo: media, desviación y ajustes en que sube.

    También la PR-AUC dividida por la prevalencia (mejora sobre el azar), porque quitar positivos baja
    la prevalencia y con ella la PR-AUC aunque el modelo ordene igual.
    """
    filas = {}
    for m in modelos:
        d_pr = pr_variante[m] - pr_base[m]
        d_roc = roc_variante[m] - roc_base[m]
        lift_base = pr_base[m] / pr_base["prevalencia"]
        lift_var = pr_variante[m] / pr_variante["prevalencia"]
        filas[m] = {"pr_auc_base": pr_base[m].mean(), "pr_auc_variante": pr_variante[m].mean(),
                    "dif_pr_auc_media": d_pr.mean(), "dif_pr_auc_desv": d_pr.std(ddof=1),
                    "ajustes_sube_pr_auc": int((d_pr > 0).sum()),
                    "roc_auc_base": roc_base[m].mean(), "roc_auc_variante": roc_variante[m].mean(),
                    "dif_roc_auc_media": d_roc.mean(), "ajustes_sube_roc_auc": int((d_roc > 0).sum()),
                    "pr_auc_sobre_prevalencia_base": lift_base.mean(),
                    "pr_auc_sobre_prevalencia_variante": lift_var.mean()}
    return pd.DataFrame(filas).T


def tasa_alarmas_postfallo(datos, pares, probas, umbral, mascara_post):
    """% de filas marcadas como anomalía en las 2.618 filas posteriores al fallo y en el resto de negativos de la turbina 13.

    Usa las predicciones de los ajustes en que la turbina 13 está en validación. Devuelve un dict.
    """
    marcadas_post, total_post, marcadas_resto, total_resto = 0, 0, 0, 0
    turbina = datos[COLUMNA_TURBINA].to_numpy()
    target = datos["target"].to_numpy()
    for p in pares:
        idx = p["idx_val"]
        es_13 = turbina[idx] == TURBINA_POSTFALLO
        if not es_13.any():
            continue
        pred = predecir_con_umbral(probas[p["id"]], umbral)
        post = mascara_post[idx]
        resto = es_13 & ~post & (target[idx] == 0)
        marcadas_post += int(pred[post].sum())
        total_post += int(post.sum())
        marcadas_resto += int(pred[resto].sum())
        total_resto += int(resto.sum())
    return {"pct_marcadas_postfallo": 100 * marcadas_post / total_post,
            "pct_marcadas_resto_negativos_t13": 100 * marcadas_resto / total_resto,
            "filas_postfallo_evaluadas": total_post, "filas_resto_negativos_t13_evaluadas": total_resto}


def registrar_sensibilidad(clave, variante, finales, y_val, probas, datos_ejecucion, descripcion,
                           raiz=tracking.RAIZ_PROYECTO):
    """Registra en MLflow una variante de la comprobación de sensibilidad (fase "8", conjunto `validacion_cruzada`).

    Un run padre con un hijo por ajuste (`tracking.registrar_rejilla`, idempotente: si ya está
    registrada, compara y no duplica). Lleva el umbral de `models/` (no se vuelve a elegir), la etiqueta
    `elegida = no` y no guarda modelo. Devuelve los ids registrados o None si ya estaba.
    """
    info, f = MODELOS_FINALES[clave], finales[clave]
    nombre = f"{COMBINACIONES_ESPERADAS[clave]}_{variante}"
    eleccion = {"umbral": f["umbral"],
                "criterio_umbral": "el de models/ (elegido con validación en la fase 6 o 7); no se vuelve a elegir",
                "criterio_eleccion": "comprobación de sensibilidad de la fase 8; no elige nada"}
    return tracking.registrar_rejilla({nombre: {"params": f["params"], "probas": probas}}, y_val,
                                      f"{info['etiqueta']}_{variante}", 8, nombre, eleccion, None, None,
                                      datos_ejecucion, parametros_fijos={**info["fijos"], "variante": variante,
                                                                         "descripcion_variante": descripcion},
                                      raiz=raiz, marcar_elegida=False)


# ---------------------------------------------------------------------------
# Test final (una sola vez)
# ---------------------------------------------------------------------------

def evaluar_test(finales, test, train_validacion, asignacion):
    """Evalúa los modelos finales en el test ya cargado, con el umbral de cada uno. No ajusta nada.

    Antes comprueba que el test y train_validacion no comparten turbinas ni instantes físicos
    (`comprobar_division`). Devuelve {clave: {"proba", "real", "metricas", "matriz", "grupos"}} y
    el par "test" (índices) para las tablas.
    """
    comprobar_division(train_validacion, test, asignacion)
    X_test, y_test = separar_x_y(test)
    par_test = [{"id": ID_TEST, "idx_val": np.arange(len(test))}]
    resultados = {}
    for clave, f in finales.items():
        proba = f["pipeline"].predict_proba(X_test)[:, 1]
        real = y_test.to_numpy()
        larga = tabla_larga(test, par_test, {ID_TEST: real}, {ID_TEST: proba})
        resultados[clave] = {"proba": proba, "real": real, "umbral": f["umbral"],
                             "metricas": calcular_metricas(real, proba, f["umbral"]),
                             "matriz": matriz_confusion(real, proba, f["umbral"]),
                             "grupos": resumen_por_grupos(larga, f["umbral"])}
    return resultados


def metricas_test_planas(resultados):
    """Diccionario plano de métricas del test para MLflow (`<modelo>_<métrica>`, `<modelo>_t<turbina>_<métrica>`, ...).

    Las métricas NaN (no definidas, por ejemplo el recall de la turbina sana) no se registran.
    """
    planas = {}
    for clave, r in resultados.items():
        for m, v in r["metricas"].items():
            planas[f"{clave}_{m}"] = v
        for nombre, v in zip(("VN", "FP", "FN", "VP"), r["matriz"].ravel()):
            planas[f"{clave}_{nombre}"] = int(v)
        for agrupacion, prefijo in (("turbina", "t"), ("tipo", "")):
            for grupo, fila in r["grupos"][agrupacion].iterrows():
                for m in METRICAS_GRUPO_TEST:
                    if pd.notna(fila[m]):
                        planas[f"{clave}_{prefijo}{grupo}_{m}"] = float(fila[m])
        for tipo, fila in r["grupos"]["tipo_frente_negativos"].iterrows():
            if pd.notna(fila["pr_auc_media"]):
                planas[f"{clave}_{tipo}{SUFIJO_FRENTE_NEGATIVOS}"] = float(fila["pr_auc_media"])
    return planas


def tablas_test_registrado(run, finales, turbinas_test):
    """Rehace las tablas del test a partir del run de test de MLflow, sin cargar `test.parquet`.

    Comprueba antes que la combinación y el umbral de cada modelo del run son los de `models/` (`finales`).
    Después falla (ValueError) si falta alguna métrica global de un modelo o si las turbinas del run no son
    `turbinas_test` (las del test en la asignación).
    Devuelve {"resumen": modelo x métricas globales, "turbina" y "tipo": {modelo: tabla}, "tipo_frente_negativos":
    modelo x tipo}. Solo están las métricas que se registraron (las NaN, como el recall de la turbina sana, no).
    """
    metricas, parametros = run.data.metrics, run.data.params
    for clave, f in finales.items():
        combinacion = parametros.get(f"{clave}_combinacion")
        umbral = float(parametros.get(f"{clave}_umbral_decision", "nan"))
        if combinacion != f["metadatos"]["combinacion"] or not np.isclose(umbral, f["umbral"], rtol=0, atol=1e-12):
            raise ValueError(f"{clave}: el run de test ({combinacion}, umbral {umbral}) no coincide con models/ "
                             f"({f['metadatos']['combinacion']}, umbral {f['umbral']})")
    resumen, turbina, tipo, frente = {}, {}, {}, {}
    for clave, f in finales.items():
        propias = {k[len(clave) + 1:]: v for k, v in metricas.items() if k.startswith(f"{clave}_")}
        faltan = [m for m in METRICAS_TEST_GLOBALES if m not in propias]
        if faltan:
            raise ValueError(f"{clave}: faltan métricas globales en el run de test: {faltan}")
        resumen[clave] = {"umbral": f["umbral"], **{m: propias[m] for m in METRICAS_TEST_GLOBALES}}
        por_turbina, por_tipo = {}, {}
        for nombre, valor in propias.items():
            if nombre.endswith(SUFIJO_FRENTE_NEGATIVOS):
                frente.setdefault(clave, {})[nombre.removesuffix(SUFIJO_FRENTE_NEGATIVOS)] = valor
                continue
            metrica = next((m for m in METRICAS_GRUPO_TEST if nombre.endswith(f"_{m}")), None)
            if metrica is None:
                continue
            grupo = nombre[: -len(metrica) - 1]
            if grupo.startswith("t") and grupo[1:].isdigit():
                por_turbina.setdefault(int(grupo[1:]), {})[metrica] = valor
            elif grupo in GRUPOS_TURBINAS:
                por_tipo.setdefault(grupo, {})[metrica] = valor
        if sorted(por_turbina) != sorted(int(x) for x in turbinas_test):
            raise ValueError(f"{clave}: el run de test tiene las turbinas {sorted(por_turbina)} y la asignación "
                             f"{sorted(turbinas_test)}")
        turbina[clave] = pd.DataFrame(por_turbina).T.sort_index().reindex(columns=list(METRICAS_GRUPO_TEST))
        turbina[clave].insert(0, COLUMNA_TIPO, [TIPO_DE_TURBINA[t] for t in turbina[clave].index])
        tipo[clave] = pd.DataFrame(por_tipo).T.sort_index().reindex(columns=list(METRICAS_GRUPO_TEST))
    return {"resumen": pd.DataFrame(resumen).T, "turbina": turbina, "tipo": tipo,
            "tipo_frente_negativos": pd.DataFrame(frente).T}


def mostrar_png(ruta):
    """Muestra en el notebook un PNG guardado en disco (por ejemplo, una figura de un run de MLflow)."""
    from IPython.display import Image, display
    display(Image(filename=str(ruta)))


def figuras_test(resultados):
    """Figuras del test: curvas PR (principal) y ROC de los tres modelos y una matriz de confusión por modelo."""
    reales = {clave: r["real"] for clave, r in resultados.items()}
    probas = {clave: r["proba"] for clave, r in resultados.items()}
    modelos = {clave: {"probas": {ID_TEST: r["proba"]}, "umbral": r["umbral"]} for clave, r in resultados.items()}
    figuras = {"curvas_pr_test.png": figura_pr_comparativa(modelos, {ID_TEST: next(iter(reales.values()))},
                                                         "Test: curva Precision-Recall"),
               "curvas_roc_test.png": figura_curvas_roc(reales, probas, "Test: curvas ROC")}
    for clave, r in resultados.items():
        figuras[f"matriz_confusion_test_{clave}.png"] = figura_matriz_confusion(
            r["matriz"], f"Test, {clave}: umbral {r['umbral']:.3f}")
    return figuras


def parametros_test(finales):
    """Parámetros del run de test: combinación, umbral y criterio de cada modelo (todo elegido con validación)."""
    parametros = {"modelos": ", ".join(finales), "umbral_elegido_con": "validacion_cruzada (fases 6 y 7)"}
    for clave, f in finales.items():
        parametros[f"{clave}_combinacion"] = f["metadatos"]["combinacion"]
        parametros[f"{clave}_umbral_decision"] = f["umbral"]
    return parametros
