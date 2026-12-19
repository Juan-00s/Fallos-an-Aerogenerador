"""Fase 5: pipeline de preparación de variables (imputación, escalado) para los tres modelos."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.division import COLUMNA_TURBINA
from src.preprocessing import CARPETA_RAW, COLUMNAS_NO_VARIABLES, FEATURES

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Estado de la turbina (código SCADA). Por defecto NO entra (fase 5, decisión 2);
# solo se incluye con `con_estado=True`, para la ablación de la fase 7.
COLUMNA_ESTADO = "status_type_id"

# Columnas de entrada por defecto: los 63 sensores `_avg`, tomados de
# preprocessing.FEATURES (una sola fuente de verdad).
COLUMNAS_SENSORES = list(FEATURES)
COLUMNAS_ENTRADA = list(COLUMNAS_SENSORES)
COLUMNAS_ENTRADA_CON_ESTADO = COLUMNAS_SENSORES + [COLUMNA_ESTADO]

# Columnas que NO pueden entrar nunca: las no variables de la fase 3, salvo el estado,
# que es opcional.
COLUMNAS_PROHIBIDAS = [c for c in COLUMNAS_NO_VARIABLES if c != COLUMNA_ESTADO]

COLUMNA_TARGET = "target"
ESTRATEGIA_IMPUTACION = "median"

# Rutas relativas a la raíz del proyecto (desde un notebook: PROJECT_ROOT / CARPETA_MODELOS)
CARPETA_MODELOS = Path("models")


def comprobar_sin_identificadoras(columnas):
    """Falla si alguna columna prohibida (id, turbina, etiqueta...) está entre `columnas`."""
    coladas = [c for c in columnas if c in COLUMNAS_PROHIBIDAS]
    if coladas:
        raise ValueError(f"Columnas que no pueden ser variables: {coladas}")


# Comprobación al importar: ninguna columna de entrada puede ser una prohibida
comprobar_sin_identificadoras(COLUMNAS_ENTRADA_CON_ESTADO)


# ---------------------------------------------------------------------------
# Columnas y separación X / y
# ---------------------------------------------------------------------------

def columnas_entrada(con_estado=False):
    """Columnas de entrada, en orden: 63 sensores y, si `con_estado`, `status_type_id`."""
    return list(COLUMNAS_ENTRADA_CON_ESTADO if con_estado else COLUMNAS_ENTRADA)


def comprobar_columnas(datos, columnas=COLUMNAS_ENTRADA):
    """Falla con un mensaje claro si a `datos` le faltan columnas de entrada."""
    faltan = [c for c in columnas if c not in datos.columns]
    if faltan:
        raise ValueError(f"Faltan {len(faltan)} columnas de entrada: {faltan}")


def comprobar_estado_completo(datos):
    """Falla si `status_type_id` tiene NaN (el one-hot lo trataría como un código más)."""
    comprobar_columnas(datos, [COLUMNA_ESTADO])
    n = int(datos[COLUMNA_ESTADO].isna().sum())
    if n:
        raise ValueError(f"'{COLUMNA_ESTADO}' tiene {n} valores NaN")


def separar_x_y(datos, con_estado=False):
    """Devuelve (X, y): X con solo las columnas de entrada (en orden) e y con el target.

    Con `con_estado=True` X incluye `status_type_id` (que no puede tener NaN). Se
    copian las columnas de entrada y se descartan todas las demás, así ninguna
    identificadora (asset_id, time_stamp...) llega al modelo aunque esté en `datos`.
    """
    columnas = columnas_entrada(con_estado)
    comprobar_columnas(datos, columnas)
    if COLUMNA_TARGET not in datos.columns:
        raise ValueError(f"Falta la columna '{COLUMNA_TARGET}'")
    if con_estado:
        comprobar_estado_completo(datos)
    return datos[columnas].copy(), datos[COLUMNA_TARGET].astype(int)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def construir_preprocesador(con_estado=False):
    """ColumnTransformer: sensores -> mediana + StandardScaler; estado (opcional) -> one-hot.

    - Sin columna indicadora de NaN (decisión del usuario).
    - `status_type_id` (solo con `con_estado=True`) es categórica nominal: OneHotEncoder
      ajustado con el train, sin escalar; `handle_unknown="ignore"` deja a cero las
      columnas de un código no visto (se cuentan con `contar_codigos_no_vistos`).
    - Devuelve DataFrames con nombres de columna.
    """
    sensores = Pipeline([
        ("imputador", SimpleImputer(strategy=ESTRATEGIA_IMPUTACION)),
        ("escalador", StandardScaler()),
    ])
    transformadores = [("sensores", sensores, COLUMNAS_SENSORES)]
    if con_estado:
        transformadores.append(
            ("estado", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             [COLUMNA_ESTADO]))
    preprocesador = ColumnTransformer(
        transformadores,
        remainder="drop",              # cualquier otra columna se descarta
        verbose_feature_names_out=False,
    )
    preprocesador.set_output(transform="pandas")
    return preprocesador


def comprobar_datos_ajuste(X, con_estado=None):
    """Falla si algún sensor no tiene ningún valor observado en `X` (datos de ajuste).

    El SimpleImputer descartaría esa columna en silencio: la salida tendría una columna
    menos (con scikit-learn 1.9 no se desplazan los nombres, simplemente se pierde).
    Con `con_estado=True` falla también si `status_type_id` tiene NaN; con `False` no
    mira el estado; con `None` lo mira solo si `X` trae esa columna.
    """
    comprobar_columnas(X, COLUMNAS_SENSORES)
    vacios = [c for c in COLUMNAS_SENSORES if X[c].isna().all()]
    if vacios:
        raise ValueError(f"Sensores sin ningún valor observado en los datos de ajuste: {vacios}")
    if con_estado is None:
        con_estado = COLUMNA_ESTADO in X.columns
    if con_estado:
        comprobar_estado_completo(X)


class ValidadorDatosAjuste(BaseEstimator, TransformerMixin):
    """Primer paso del pipeline: su `fit` comprueba los datos de ajuste; `transform` no cambia nada.

    Falla (ValueError) si algún sensor no tiene ningún valor observado o, con
    `con_estado=True`, si `status_type_id` tiene NaN. Al ser un paso del pipeline,
    protege cualquier ajuste: `.fit` directo, `cross_validate` o `GridSearchCV`.
    Solo comprueba en `fit`, así que transformar validación o test no lo dispara.
    Tras el `fit` guarda `feature_names_in_` y `n_features_in_` (como el resto de
    transformadores de scikit-learn) y `get_feature_names_out` devuelve esos nombres.

    `con_estado` debe coincidir con el del preprocesador: lo comprueba `PipelineProyecto`
    al ajustar (con `construir_pipeline` siempre coinciden).
    """

    def __init__(self, con_estado=False):
        self.con_estado = con_estado

    def fit(self, X, y=None):
        """Comprueba los datos de ajuste (ValueError si no valen) y guarda los nombres de columna."""
        if not isinstance(X, pd.DataFrame):
            raise ValueError("El validador necesita un DataFrame con las columnas de entrada")
        comprobar_datos_ajuste(X, con_estado=self.con_estado)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        """Devuelve `X` sin cambios (no comprueba ni aprende nada)."""
        return X

    def get_feature_names_out(self, input_features=None):
        """Nombres de las columnas de salida: los mismos que los de entrada vistos en `fit`."""
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_.copy()


def comprobar_alineacion(pipeline):
    """Falla si `con_estado` del validador no coincide con el preprocesador del pipeline.

    En el validador `con_estado` es un parámetro, pero en el preprocesador es
    estructural (el one-hot se añade o no al construirlo). Si no coinciden (por
    ejemplo tras `set_params(validador__con_estado=...)`), un NaN en el estado pasaría
    sin error o fallaría de más. Un pipeline sin validador o sin preprocesador no se comprueba.
    """
    pasos = dict(pipeline.steps)
    validador, prep = pasos.get("validador"), pasos.get("preprocesador")
    if validador is None or prep is None:
        return
    prep_con_estado = any(nombre == "estado" for nombre, *_ in prep.transformers)
    if bool(validador.con_estado) != prep_con_estado:
        raise ValueError(
            f"El validador y el preprocesador no coinciden: validador.con_estado="
            f"{validador.con_estado} pero el preprocesador "
            f"{'lleva' if prep_con_estado else 'no lleva'} el transformador de estado. "
            "Usa construir_pipeline(con_estado=...) en vez de set_params.")


class PipelineProyecto(Pipeline):
    """Pipeline de scikit-learn que, antes de ajustar, comprueba la alineación validador-preprocesador.

    Se comporta igual que `Pipeline`; solo añade `comprobar_alineacion` al principio de
    `fit`, `fit_transform` y `fit_predict`, así que protege `.fit`, `cross_validate` y
    `GridSearchCV` (que clonan el pipeline y llaman a `fit`).
    """

    def fit(self, X, y=None, **params):
        """Comprueba la alineación y ajusta el pipeline (usar solo con train)."""
        comprobar_alineacion(self)
        return super().fit(X, y, **params)

    def fit_transform(self, X, y=None, **params):
        """Comprueba la alineación y ajusta y transforma."""
        comprobar_alineacion(self)
        return super().fit_transform(X, y, **params)

    def fit_predict(self, X, y=None, **params):
        """Comprueba la alineación y ajusta y predice."""
        comprobar_alineacion(self)
        return super().fit_predict(X, y, **params)


def construir_pipeline(estimador=None, con_estado=False):
    """PipelineProyecto: validador -> preprocesador (-> "modelo", si se pasa un `estimador`).

    El validador ("validador") es siempre el primer paso. Se crea uno nuevo (sin
    ajustar) en cada llamada: hay que ajustarlo con el train de cada ajuste, nunca
    reutilizar uno ya ajustado con otros datos.
    """
    pasos = [("validador", ValidadorDatosAjuste(con_estado=con_estado)),
             ("preprocesador", construir_preprocesador(con_estado))]
    if estimador is not None:
        pasos.append(("modelo", estimador))
    return PipelineProyecto(pasos)


def ajustar_pipeline(pipeline, X, y=None):
    """Ajusta el pipeline (usar siempre solo con train); la comprobación la hace su validador.

    Si el pipeline no tiene paso "validador", comprueba antes los datos aquí.
    """
    if "validador" not in pipeline.named_steps:
        comprobar_datos_ajuste(X)
    return pipeline.fit(X, y)


def nombres_columnas_salida(pipeline):
    """Nombres de las columnas que produce un pipeline ya ajustado, en orden."""
    return list(pipeline.named_steps["preprocesador"].get_feature_names_out())


def nombres_esperados(pipeline):
    """Nombres de salida que debe tener un pipeline ajustado: sensores y, si lo lleva, el one-hot."""
    prep = pipeline.named_steps["preprocesador"]
    nombres = list(COLUMNAS_SENSORES)
    if "estado" in prep.named_transformers_:
        categorias = prep.named_transformers_["estado"].categories_[0]
        nombres += [f"{COLUMNA_ESTADO}_{c}" for c in categorias]
    return nombres


def contar_codigos_no_vistos(pipeline, X):
    """Filas de `X` cuyo `status_type_id` no estaba en el ajuste (0 si el pipeline no lo usa)."""
    prep = pipeline.named_steps["preprocesador"]
    if "estado" not in prep.named_transformers_:
        return 0
    comprobar_estado_completo(X)
    vistos = prep.named_transformers_["estado"].categories_[0]
    return int((~X[COLUMNA_ESTADO].isin(vistos)).sum())


# ---------------------------------------------------------------------------
# Guardar y cargar
# ---------------------------------------------------------------------------

def guardar_pipeline(pipeline, nombre, carpeta=CARPETA_MODELOS):
    """Guarda el pipeline (con su modelo, si lo tiene) con joblib y devuelve la ruta.

    No admite rutas dentro de raw. Desde un notebook, pasar PROJECT_ROOT / CARPETA_MODELOS.
    """
    carpeta = Path(carpeta)
    if CARPETA_RAW in carpeta.resolve().parts:
        raise ValueError(f"No se escribe en datos originales: {carpeta.resolve()}")
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / nombre
    joblib.dump(pipeline, ruta)
    return ruta


def cargar_pipeline(nombre, carpeta=CARPETA_MODELOS):
    """Carga un pipeline guardado con `guardar_pipeline`."""
    ruta = Path(carpeta) / nombre
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}")
    return joblib.load(ruta)


# ---------------------------------------------------------------------------
# Comprobaciones del ajuste (sin entrenar ningún modelo)
# ---------------------------------------------------------------------------

def comprobar_indices(datos, idx_train, idx_val):
    """Falla si idx_train o idx_val no son enteros, se solapan o comparten turbinas."""
    for nombre, idx in (("idx_train", idx_train), ("idx_val", idx_val)):
        arr = np.asarray(idx)
        if arr.size == 0:
            raise ValueError(f"{nombre} está vacío")
        if arr.dtype.kind not in "iu":
            raise ValueError(f"{nombre} debe contener índices enteros (dtype {arr.dtype})")
    comunes = np.intersect1d(idx_train, idx_val)
    if len(comunes):
        raise ValueError(f"idx_train e idx_val comparten {len(comunes)} filas")
    turbinas = (set(datos[COLUMNA_TURBINA].iloc[idx_train])
                & set(datos[COLUMNA_TURBINA].iloc[idx_val]))
    if turbinas:
        raise ValueError(f"Train y validación comparten turbinas: {sorted(turbinas)}")


def comprobar_ajuste(datos, idx_train, idx_val=None, con_estado=False):
    """Ajusta el preprocesador solo con `idx_train` y devuelve un dict de comprobaciones.

    `datos` es train_validacion; los índices son posicionales (como en
    `division.pares_validacion_cruzada`). Falla si algo no es el esperado: índices
    solapados o con turbinas comunes, sensor vacío en train, NaN en el estado,
    columnas de salida distintas de las esperadas o fugas.
    """
    if idx_val is not None:
        comprobar_indices(datos, idx_train, idx_val)
    X, _ = separar_x_y(datos, con_estado)
    X_train = X.iloc[idx_train]
    prep = ajustar_pipeline(construir_pipeline(con_estado=con_estado), X_train)
    sensores = prep.named_steps["preprocesador"].named_transformers_["sensores"]

    # Lo aprendido debe coincidir con lo calculado a mano sobre el bloque de train
    medianas = pd.Series(sensores["imputador"].statistics_, index=COLUMNAS_SENSORES)
    medias = pd.Series(sensores["escalador"].mean_, index=COLUMNAS_SENSORES)
    X_tr_sens = X_train[COLUMNAS_SENSORES]
    salida_train = prep.transform(X_train)
    nombres = nombres_columnas_salida(prep)
    res = {
        "medianas_igual_train": bool((medianas - X_tr_sens.median()).abs().max() == 0),
        "n_columnas": len(nombres),
        "orden_ok": nombres == nombres_esperados(prep) and list(salida_train.columns) == nombres,
        "sin_identificadoras": None,
        "nan_train": int(salida_train.isna().sum().sum()),
    }
    comprobar_sin_identificadoras(nombres)
    res["sin_identificadoras"] = True
    # Medias del escalador: las calcula tras imputar, así que se comparan con ese cálculo
    imputado = X_tr_sens.fillna(medianas)
    res["medias_igual_train"] = bool((medias - imputado.mean()).abs().max() < 1e-9)
    if con_estado:
        # El one-hot aprende exactamente los códigos presentes en el train
        res["codigos_estado_train"] = sorted(np.unique(X_train[COLUMNA_ESTADO]).tolist())
        categorias = prep.named_steps["preprocesador"].named_transformers_["estado"].categories_[0]
        res["onehot_igual_train"] = list(categorias) == res["codigos_estado_train"]

    if idx_val is not None:
        X_val = X.iloc[idx_val]
        antes = (sensores["imputador"].statistics_.copy(), sensores["escalador"].mean_.copy(),
                 sensores["escalador"].scale_.copy())
        salida = prep.transform(X_val)
        despues = (sensores["imputador"].statistics_, sensores["escalador"].mean_,
                   sensores["escalador"].scale_)
        res["transformar_val_no_reajusta"] = all((a == b).all() for a, b in zip(antes, despues))
        res["nan_val"] = int(salida.isna().sum().sum())
        # Las medianas de la validación deben diferir de las aprendidas (si no, no se distingue)
        dif = (X_val[COLUMNAS_SENSORES].median() - medianas).abs()
        res["medianas_val_distintas_n"] = int((dif > 0).sum())
        res["nan_val_antes"] = int(X_val.isna().sum().sum())
        if con_estado:
            res["estado_no_visto_val"] = contar_codigos_no_vistos(prep, X_val)
    res["nan_train_antes"] = int(X_train.isna().sum().sum())
    obligatorias = ["medianas_igual_train", "medias_igual_train", "orden_ok", "sin_identificadoras"]
    if con_estado:
        obligatorias.append("onehot_igual_train")
    for k in obligatorias:
        if not res[k]:
            raise AssertionError(f"Falla la comprobación '{k}'")
    if res["nan_train"] or res.get("nan_val"):
        raise AssertionError("Quedan NaN tras transformar")
    return res
