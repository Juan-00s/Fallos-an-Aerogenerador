"""Fases 6 y 7: modelos, métricas de validación, elección de combinación y umbral, y su lectura.

Las funciones de métricas y de gráficas son comunes a todos los modelos (mismas
métricas en las fases 6, 7 y 8). Todo se calcula solo con train y validación: este
módulo nunca carga el test.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.pipelines import COLUMNAS_SENSORES, construir_pipeline, nombres_columnas_salida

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

# Umbral de referencia con el que se comparan las 12 combinaciones (precisión, recall y F1
# no existen sin un umbral, y el elegido solo se calcula para la combinación ganadora).
UMBRAL_REFERENCIA = 0.5

# Dos combinaciones están "prácticamente empatadas" si su PR-AUC media dista de la mejor
# menos de esta cantidad (en puntos absolutos de PR-AUC). Elección del modelador (ver informe).
TOLERANCIA_EMPATE = 0.01

# Hilos para entrenar los ajustes en paralelo (el equipo tiene 16 núcleos)
N_HILOS = 8

# Métricas calculadas en cada ajuste
METRICAS = ["pr_auc", "precision", "recall", "f1", "roc_auc"]

CLASES = ["normal (0)", "anomalía (1)"]
COLUMNA_DESCRIPCION = "description"
ARCHIVO_DESCRIPCION = "feature_description.csv"


# ---------------------------------------------------------------------------
# Baseline: árbol de decisión
# ---------------------------------------------------------------------------

def construir_arbol(max_depth, min_samples_leaf, semilla=SEMILLA_MODELO):
    """DecisionTreeClassifier de la fase 6: Gini, `class_weight="balanced"` y la semilla fija."""
    return DecisionTreeClassifier(criterion=CRITERIO_ARBOL, class_weight=PESO_CLASES,
                                  max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  random_state=semilla)


def construir_pipeline_arbol(max_depth, min_samples_leaf, con_estado=False):
    """Pipeline de la fase 5 (validador + preprocesador) con el árbol como último paso."""
    return construir_pipeline(construir_arbol(max_depth, min_samples_leaf), con_estado=con_estado)


def combinaciones_rejilla(rejilla=REJILLA_ARBOL):
    """Lista de las combinaciones (dict con `max_depth` y `min_samples_leaf`), de la más simple a la más compleja."""
    return [{"max_depth": d, "min_samples_leaf": h}
            for d in sorted(rejilla["max_depth"]) for h in sorted(rejilla["min_samples_leaf"], reverse=True)]


def nombre_combinacion(max_depth, min_samples_leaf):
    """Nombre corto y legible de una combinación, por ejemplo `arbol_d5_h1000`."""
    return f"arbol_d{max_depth}_h{min_samples_leaf}"


def predecir_ajuste(pipeline_sin_ajustar, X, y, idx_train, idx_val):
    """Ajusta el pipeline SOLO con `idx_train` y devuelve la probabilidad de la clase 1 en `idx_val`.

    `X` e `y` son train_validacion completo; los índices son posicionales. Un error en
    el ajuste se propaga (equivale a `error_score="raise"`), nunca se sustituye por NaN.
    """
    pipeline_sin_ajustar.fit(X.iloc[idx_train], y.iloc[idx_train])
    return pipeline_sin_ajustar.predict_proba(X.iloc[idx_val])[:, 1]


def evaluar_combinacion(params, X, y, pares, con_estado=False, n_jobs=N_HILOS):
    """Entrena la combinación en cada ajuste de `pares` y devuelve {id_ajuste: probabilidades de validación}.

    Los ajustes son independientes y se reparten entre hilos (el árbol de scikit-learn
    libera el GIL, así que no hace falta lanzar procesos nuevos). Cada ajuste usa su propio
    pipeline sin ajustar. Un error en cualquier ajuste se propaga (como `error_score="raise"`).
    """
    resultados = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(predecir_ajuste)(construir_pipeline_arbol(con_estado=con_estado, **params),
                                 X, y, p["idx_train"], p["idx_val"])
        for p in pares)
    return {p["id"]: proba for p, proba in zip(pares, resultados)}


def ejecutar_rejilla(X, y, pares, rejilla=REJILLA_ARBOL, con_estado=False):
    """Evalúa todas las combinaciones de la rejilla en todos los ajustes.

    Devuelve {nombre: {"params": dict, "probas": {id_ajuste: probabilidades de validación}}}.
    """
    resultados = {}
    for params in combinaciones_rejilla(rejilla):
        nombre = nombre_combinacion(**params)
        resultados[nombre] = {"params": params, "probas": evaluar_combinacion(params, X, y, pares, con_estado)}
    return resultados


def entrenar_modelo_final(params, X, y, con_estado=False):
    """Entrena la combinación con TODO `train_validacion` (X, y) y devuelve el pipeline ajustado."""
    return construir_pipeline_arbol(con_estado=con_estado, **params).fit(X, y)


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


def elegir_combinacion(resumen, tolerancia=TOLERANCIA_EMPATE):
    """Elige por PR-AUC media; entre las empatadas con la mejor, la más simple.

    `resumen`: DataFrame con columnas `max_depth`, `min_samples_leaf` y `pr_auc_media`.
    Empatada = su PR-AUC media dista de la mejor `tolerancia` o menos. La más simple es la
    de menos profundidad y, si hay igualdad, la de hojas más grandes (fase 6, decisión 2).
    Devuelve (fila elegida como Series, DataFrame con las empatadas).
    """
    mejor = resumen["pr_auc_media"].max()
    empatadas = resumen[resumen["pr_auc_media"] >= mejor - tolerancia]
    ordenadas = empatadas.sort_values(["max_depth", "min_samples_leaf", "pr_auc_media"],
                                      ascending=[True, False, False])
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
