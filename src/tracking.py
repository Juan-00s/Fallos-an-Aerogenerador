"""Registro de experimentos con MLflow (apartado 14 de las especificaciones).

Todo el código de MLflow del proyecto está aquí. Reglas que se cumplen:
- Almacén local: `mlflow.db` (SQLite) y `mlartifacts/` en la raíz del proyecto, derivada de
  `__file__` (nunca del directorio de trabajo). Un experimento propio con `artifact_location`;
  nunca "Default".
- Telemetría desactivada antes de importar MLflow.
- Sin `autolog`, sin `input_example` ni `signature`.
- Un run padre por configuración, con un run hijo por ajuste de la validación cruzada.
- El run de test (fase 8) es uno solo, y antes de crearlo se comprueba que no existe ninguno.

Las funciones aceptan `raiz` para poder probarlas en un almacén temporal fuera del proyecto.
"""

import os

# La telemetría y el aviso de MLflow se desactivan ANTES de importar mlflow
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import hashlib
import platform
import re
import shutil
import tempfile
from importlib import metadata
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient

from src.modelos import (METRICAS, UMBRAL_REFERENCIA, figura_curvas_pr, figura_curvas_roc,
                         figura_matriz_confusion, metricas_con_umbral, metricas_por_ajuste,
                         resumir_metricas)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# Raíz del proyecto: dos niveles por encima de este archivo (src/tracking.py)
RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
CARPETA_CODIGO = Path(__file__).resolve().parent

ARCHIVO_BASE_DATOS = "mlflow.db"
CARPETA_ARTEFACTOS = "mlartifacts"
NOMBRE_EXPERIMENTO = "deteccion_fallos_aerogeneradores"
EXPERIMENTO_PROHIBIDO = "Default"

# Etiquetas
ETIQUETA_FASE = "fase"
ETIQUETA_MODELO = "modelo"
ETIQUETA_CONJUNTO = "conjunto"
ETIQUETA_AJUSTE = "ajuste"
CONJUNTO_VALIDACION = "validacion_cruzada"
CONJUNTO_TEST = "test"
FASE_TEST = "8"

# Nombre admitido por MLflow para una métrica: letras, números, _ - . espacio y /
PATRON_NOMBRE_METRICA = re.compile(r"^[\w\-. /]+$")

# Modelo guardado en MLflow (decisión del usuario, 2026-11-28): formato skops con estos tipos
# de confianza. PipelineProyecto es la subclase de Pipeline de la fase 5 (revisión A1-1);
# sklearn.tree._tree.Tree es el almacén de nodos de los árboles (baseline y Random Forest) y
# TreePredictor el de los árboles del HistGradientBoostingClassifier (fase 7): ambos son clases
# de scikit-learn. Ampliación autorizada por el usuario el 2026-11-29 (apartado 14).
FORMATO_MODELO = "skops"
TIPOS_DE_CONFIANZA = ["src.pipelines.ValidadorDatosAjuste", "src.pipelines.PipelineProyecto",
                      "numpy.dtype", "sklearn.tree._tree.Tree",
                      "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]
NOMBRE_MODELO_MLFLOW = "pipeline"
LIBRERIAS_MODELO = ["mlflow", "scikit-learn", "pandas", "numpy", "skops"]
LIBRERIAS_VERSIONES = LIBRERIAS_MODELO + ["scipy", "joblib", "matplotlib"]

TAMANO_BLOQUE_HASH = 1 << 20

# Diferencia máxima admitida al comparar una métrica recalculada con la ya registrada
TOLERANCIA_METRICAS = 1e-9


# ---------------------------------------------------------------------------
# Configuración del almacén
# ---------------------------------------------------------------------------

def uri_almacen(raiz=RAIZ_PROYECTO):
    """URI de SQLite del registro: `sqlite:///<raíz>/mlflow.db`."""
    return "sqlite:///" + (Path(raiz).resolve() / ARCHIVO_BASE_DATOS).as_posix()


def ruta_artefactos(raiz=RAIZ_PROYECTO):
    """Carpeta de artefactos en forma de URI (`file:///.../mlartifacts`)."""
    return (Path(raiz).resolve() / CARPETA_ARTEFACTOS).as_uri()


def configurar_mlflow(raiz=RAIZ_PROYECTO, nombre=NOMBRE_EXPERIMENTO):
    """Apunta MLflow al almacén de `raiz`, crea el experimento si hace falta y lo fija. Devuelve el experimento.

    El experimento se crea con `artifact_location` dentro de `mlartifacts/` de `raiz`, y
    se fija siempre con `set_experiment`. Falla si se pide el experimento "Default" o si
    el experimento existente apunta a otra carpeta de artefactos.
    """
    if nombre == EXPERIMENTO_PROHIBIDO:
        raise ValueError("No se usa el experimento 'Default': guardaría en <directorio de trabajo>/mlruns")
    raiz = Path(raiz).resolve()
    if not raiz.is_dir():
        raise FileNotFoundError(f"No existe la raíz {raiz}")
    mlflow.set_tracking_uri(uri_almacen(raiz))
    cliente = MlflowClient()
    experimento = cliente.get_experiment_by_name(nombre)
    if experimento is None:
        cliente.create_experiment(nombre, artifact_location=ruta_artefactos(raiz))
    elif experimento.artifact_location != ruta_artefactos(raiz):
        raise ValueError(f"El experimento '{nombre}' guarda artefactos en {experimento.artifact_location}, "
                         f"no en {ruta_artefactos(raiz)}")
    return mlflow.set_experiment(nombre)


# ---------------------------------------------------------------------------
# Datos de la ejecución
# ---------------------------------------------------------------------------

def huella_sha256(ruta):
    """Huella SHA-256 de un archivo (se lee por bloques, sin cargarlo entero en memoria)."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}")
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(TAMANO_BLOQUE_HASH), b""):
            h.update(bloque)
    return h.hexdigest()


def versiones_librerias():
    """Versiones de Python y de las librerías usadas (las que no estén instaladas se omiten)."""
    versiones = {"python": platform.python_version()}
    for nombre in LIBRERIAS_VERSIONES:
        try:
            versiones[nombre] = metadata.version(nombre)
        except metadata.PackageNotFoundError:
            pass
    return versiones


def preparar_datos_ejecucion(semilla, ruta_asignacion, ruta_train_validacion):
    """Reúne los datos de la ejecución: semilla, asignación, versiones y huella de `train_validacion.parquet`.

    Solo calcula la huella del archivo de train_validacion (nunca del test). Se calcula una
    vez y se pasa a todas las configuraciones.
    """
    return {"semilla_division": semilla,
            "ruta_asignacion": str(Path(ruta_asignacion)),
            "sha256_train_validacion": huella_sha256(ruta_train_validacion),
            "versiones": versiones_librerias()}


def registrar_datos_ejecucion(datos):
    """En el run activo: parámetros (semilla, huella, versiones) y `asignacion_turbinas.json` como artefacto."""
    mlflow.log_param("semilla_division", datos["semilla_division"])
    mlflow.log_param("sha256_train_validacion", datos["sha256_train_validacion"])
    for nombre, version in datos["versiones"].items():
        mlflow.log_param(f"version_{nombre}", version)
    mlflow.log_artifact(datos["ruta_asignacion"], artifact_path="datos")


# ---------------------------------------------------------------------------
# Utilidades de registro
# ---------------------------------------------------------------------------

def comprobar_nombres_metricas(metricas):
    """Falla si algún nombre de métrica no es válido en MLflow (por ejemplo, lleva `>` o paréntesis)."""
    malos = [n for n in metricas if not PATRON_NOMBRE_METRICA.match(n)]
    if malos:
        raise ValueError(f"Nombres de métrica no válidos en MLflow: {malos}")


def _registrar_metricas(metricas):
    """Registra un dict de métricas en el run activo, tras comprobar los nombres."""
    comprobar_nombres_metricas(metricas)
    mlflow.log_metrics({k: float(v) for k, v in metricas.items()})


def _registrar_figura(figura, ruta):
    """Registra una figura de matplotlib como artefacto del run activo."""
    mlflow.log_figure(figura, ruta)


def requisitos_modelo():
    """Lista `pip_requirements` con las versiones instaladas (para que MLflow no lance un subproceso que importe src)."""
    return [f"{n}=={metadata.version(n)}" for n in LIBRERIAS_MODELO]


def registrar_modelo(pipeline, nombre=NOMBRE_MODELO_MLFLOW):
    """Registra el pipeline en el run activo con skops, tipos de confianza, `src/` como código y requisitos explícitos.

    Sin `input_example` ni `signature` (guardarían filas de datos). Como código se copia una
    carpeta temporal `src/` solo con los `.py` (sin `__pycache__` ni `.ipynb_checkpoints`).
    """
    with tempfile.TemporaryDirectory() as tmp:
        copia = Path(tmp) / CARPETA_CODIGO.name
        copia.mkdir()
        for archivo in CARPETA_CODIGO.glob("*.py"):
            shutil.copy2(archivo, copia / archivo.name)
        return mlflow.sklearn.log_model(
            pipeline, name=nombre, serialization_format=FORMATO_MODELO,
            skops_trusted_types=TIPOS_DE_CONFIANZA, code_paths=[str(copia)],
            pip_requirements=requisitos_modelo())


def _etiquetas(fase, modelo, conjunto, **extra):
    """Etiquetas comunes de un run (todas como texto)."""
    return {ETIQUETA_FASE: str(fase), ETIQUETA_MODELO: modelo, ETIQUETA_CONJUNTO: conjunto,
            **{k: str(v) for k, v in extra.items()}}


# ---------------------------------------------------------------------------
# Fases 6 y 7: una configuración (run padre) con un run hijo por ajuste
# ---------------------------------------------------------------------------

def registrar_configuracion(nombre, modelo, fase, parametros, y_val, probas, datos_ejecucion,
                            con_estado=False, umbral_referencia=UMBRAL_REFERENCIA, eleccion=None,
                            pipeline_final=None, metadatos_modelo=None, raiz=RAIZ_PROYECTO, elegida=None):
    """Registra una configuración evaluada en la validación cruzada. Devuelve el id del run padre.

    - `y_val` y `probas`: dicts por ajuste (por ejemplo `p0_A->B`) con la clase real y la
      probabilidad de la clase 1 en la validación de ese ajuste.
    - Hijos: `pr_auc`, `precision`, `recall`, `f1` y `roc_auc` (precisión, recall y F1 con
      `umbral_referencia`, igual para todas las configuraciones, para poder compararlas).
      El ajuste va en el nombre del run y en la etiqueta `ajuste`.
    - Padre: media y desviación (`pr_auc_media`, `pr_auc_desv`, ...), gráficas y datos de la ejecución.
    - `eleccion` (solo la configuración elegida): dict con `umbral`, `criterio_umbral` y
      `criterio_eleccion`. Se registran una sola vez como parámetros, junto con las métricas
      con ese umbral (`*_umbral` por ajuste y `*_umbral_conjunta` con los ajustes juntos).
    - `pipeline_final` (solo la elegida): pipeline entrenado con todo `train_validacion`.
    - `elegida`: valor de la etiqueta `elegida`; por defecto "si" si hay `eleccion`. La ablación de
      `status_type_id` lleva umbral (`eleccion`) pero no es "elegida" (no se guarda su modelo).
    """
    configurar_mlflow(raiz)
    if elegida is None:
        elegida = eleccion is not None
    tabla = metricas_por_ajuste(y_val, probas, umbral_referencia)
    tabla_umbral = None
    if eleccion is not None:
        tabla_umbral, matrices_umbral = metricas_con_umbral(y_val, probas, eleccion["umbral"])
    # Se comprueban los nombres antes de crear ningún run
    comprobar_nombres_metricas({**resumir_metricas(tabla), **{m: 0 for m in METRICAS}})

    etiquetas = _etiquetas(fase, modelo, CONJUNTO_VALIDACION, configuracion=nombre,
                           elegida="si" if elegida else "no")
    with mlflow.start_run(run_name=nombre) as padre:
        mlflow.set_tags(etiquetas)
        mlflow.log_params({"modelo": modelo, **parametros, "con_estado": con_estado,
                           "umbral_referencia": umbral_referencia})
        if eleccion is not None:
            mlflow.log_params({"umbral_decision": eleccion["umbral"],
                               "criterio_umbral": eleccion["criterio_umbral"],
                               "criterio_eleccion": eleccion["criterio_eleccion"]})
        registrar_datos_ejecucion(datos_ejecucion)

        for ajuste, fila in tabla.iterrows():
            with mlflow.start_run(run_name=f"{nombre} {ajuste}", nested=True):
                mlflow.set_tags({**etiquetas, ETIQUETA_AJUSTE: ajuste})
                _registrar_metricas(fila.to_dict())
                if tabla_umbral is not None:
                    _registrar_metricas({f"{m}_umbral": tabla_umbral.loc[ajuste, m]
                                         for m in ("precision", "recall", "f1")})

        _registrar_metricas(resumir_metricas(tabla))
        if tabla_umbral is not None:
            ajustes = tabla_umbral.drop(index="conjunto")
            for m in ("precision", "recall", "f1"):
                _registrar_metricas({f"{m}_umbral_media": ajustes[m].mean(),
                                     f"{m}_umbral_desv": ajustes[m].std(ddof=1),
                                     f"{m}_umbral_conjunta": tabla_umbral.loc["conjunto", m]})

        # Gráficas: PR (principal) y ROC por ajuste, y la matriz de confusión de los ajustes juntos
        _registrar_figura(figura_curvas_pr(y_val, probas, f"{nombre}: curvas Precision-Recall"),
                          "graficas/curvas_pr.png")
        _registrar_figura(figura_curvas_roc(y_val, probas, f"{nombre}: curvas ROC"),
                          "graficas/curvas_roc.png")
        if eleccion is not None:
            matriz, umbral = matrices_umbral["conjunto"], eleccion["umbral"]
        else:
            matriz = metricas_con_umbral(y_val, probas, umbral_referencia)[1]["conjunto"]
            umbral = umbral_referencia
        _registrar_figura(figura_matriz_confusion(matriz, f"{nombre}: ajustes juntos, umbral {umbral:.3f}"),
                          "graficas/matriz_confusion.png")

        if pipeline_final is not None:
            registrar_modelo(pipeline_final)
        if metadatos_modelo is not None:
            mlflow.log_dict(metadatos_modelo, "modelo/metadatos.json")
        return padre.info.run_id


def _comparar_numero(diferencias, descripcion, registrado, recalculado):
    """Añade a `diferencias` un texto si el valor registrado falta o difiere del recalculado."""
    if registrado is None:
        diferencias.append(f"{descripcion}: falta en el registro (recalculado {recalculado:.6g})")
    elif abs(registrado - recalculado) > TOLERANCIA_METRICAS:
        diferencias.append(f"{descripcion}: registrado {registrado:.12g}, recalculado {recalculado:.12g}")


def comparar_con_registro(resultados, y_val, modelo, fase, nombre_elegida, eleccion, datos_ejecucion,
                          raiz=RAIZ_PROYECTO, umbral_referencia=UMBRAL_REFERENCIA):
    """Compara lo ya registrado (fase y modelo) con los resultados actuales y devuelve la lista de diferencias.

    Solo mira las configuraciones de `resultados` (puede haber más de la misma fase y modelo, registradas
    en otra tanda: una rejilla ampliada). De ellas comprueba: que están todas (padre y un hijo por ajuste,
    todos FINISHED); la huella de `train_validacion.parquet` (parámetro del padre); si `eleccion` no es
    None, que la configuración `nombre_elegida` tiene registrado `umbral_decision` y que coincide, y sus
    `precision/recall/f1_umbral_conjunta`; las 5 métricas (`METRICAS`, con el umbral de referencia) de cada
    hijo; y sus medias y desviaciones en el padre (tolerancia `TOLERANCIA_METRICAS`).
    NO compara: `precision/recall/f1_umbral` de los hijos ni `*_umbral_media`/`*_umbral_desv` del padre,
    los parámetros (hiperparámetros y fijos), las etiquetas (como `elegida`), los artefactos (modelo y
    gráficas) ni `models/`. Solo lee el almacén. Lista vacía = lo comparado coincide.
    """
    diferencias = []
    padres, hijos = {}, {}
    for run in _runs_fase_modelo(fase, modelo, raiz, set(resultados)):
        etiquetas = run.data.tags
        if run.info.status != "FINISHED":
            diferencias.append(f"el run {run.info.run_name} está {run.info.status}")
        if "mlflow.parentRunId" in etiquetas:
            hijos[(etiquetas.get("configuracion"), etiquetas.get(ETIQUETA_AJUSTE))] = run
        else:
            padres[etiquetas.get("configuracion")] = run

    for nombre, r in resultados.items():
        padre = padres.get(nombre)
        if padre is None:
            diferencias.append(f"{nombre}: falta el run padre")
            continue
        parametros, metricas = padre.data.params, padre.data.metrics
        if parametros.get("sha256_train_validacion") != datos_ejecucion["sha256_train_validacion"]:
            diferencias.append(f"{nombre}: la huella de train_validacion registrada no coincide con la actual")

        tabla = metricas_por_ajuste(y_val, r["probas"], umbral_referencia)
        for metrica, valor in resumir_metricas(tabla).items():
            _comparar_numero(diferencias, f"{nombre} {metrica}", metricas.get(metrica), valor)
        if eleccion is not None and nombre == nombre_elegida:
            if "umbral_decision" not in parametros:
                diferencias.append(f"{nombre}: falta el umbral registrado")
            else:
                _comparar_numero(diferencias, f"{nombre} umbral_decision", float(parametros["umbral_decision"]),
                                 eleccion["umbral"])
            con_umbral, _ = metricas_con_umbral(y_val, r["probas"], eleccion["umbral"])
            for m in ("precision", "recall", "f1"):
                _comparar_numero(diferencias, f"{nombre} {m}_umbral_conjunta", metricas.get(f"{m}_umbral_conjunta"),
                                 float(con_umbral.loc["conjunto", m]))
        for ajuste, fila in tabla.iterrows():
            hijo = hijos.get((nombre, ajuste))
            if hijo is None:
                diferencias.append(f"{nombre} {ajuste}: falta el run hijo")
                continue
            for metrica, valor in fila.items():
                _comparar_numero(diferencias, f"{nombre} {ajuste} {metrica}", hijo.data.metrics.get(metrica), valor)
    return diferencias


def registrar_rejilla(resultados, y_val, modelo, fase, nombre_elegida, eleccion, pipeline_final,
                      metadatos_modelo, datos_ejecucion, con_estado=False, parametros_fijos=None,
                      raiz=RAIZ_PROYECTO, marcar_elegida=True):
    """Registra todas las configuraciones de una rejilla (también las descartadas) una sola vez.

    `resultados`: {nombre: {"params": dict, "probas": {ajuste: probabilidades}}}. Solo la
    configuración `nombre_elegida` lleva umbral (`eleccion`), modelo y metadatos. `marcar_elegida=False`
    (ablaciones) registra el umbral pero no etiqueta la configuración como elegida. `nombre_elegida=None`
    (tanda de una rejilla ampliada sin la elegida) registra todas sin umbral ni modelo.

    Idempotente para que reejecutar un notebook no duplique runs. Los runs ya registrados son los
    de la misma `fase` y el mismo `modelo` (etiquetas) cuya `configuracion` está en `resultados`:
    - Si hay exactamente los esperados, se COMPARAN con los resultados actuales mediante
      `comparar_con_registro` (huella, umbral de la elegida y las métricas que lista su docstring; no
      todas): si coinciden devuelve None; si hay diferencias lanza ValueError con la lista, sin tocar
      nada (puede que el código o los datos hayan cambiado desde el registro).
    - Si hay un número distinto y no cero, falla (registro incompleto: decide el usuario, no se borra).
    `parametros_fijos` (criterio, pesos, semilla del modelo...) se añade a los parámetros de cada run.
    Devuelve {nombre: id del run padre} si ha registrado.
    """
    esperados = sum(1 + len(r["probas"]) for r in resultados.values())
    existentes = len(_runs_fase_modelo(fase, modelo, raiz, set(resultados)))
    if existentes == esperados:
        diferencias = comparar_con_registro(resultados, y_val, modelo, fase, nombre_elegida, eleccion,
                                            datos_ejecucion, raiz)
        if diferencias:
            raise ValueError(f"Lo registrado (fase {fase}, modelo {modelo}) no coincide con los resultados actuales "
                             f"({len(diferencias)} diferencias); no se registra nada. Primeras: {diferencias[:5]}")
        return None
    if existentes:
        raise ValueError(f"La fase {fase} (modelo {modelo}) tiene {existentes} runs registrados y se esperaban "
                         f"{esperados}: registro incompleto, decide el usuario (no se borra ni se repite).")
    if nombre_elegida is not None and nombre_elegida not in resultados:
        raise ValueError(f"La configuración elegida '{nombre_elegida}' no está en los resultados")
    ids = {}
    for nombre, r in resultados.items():
        es_elegida = nombre == nombre_elegida
        ids[nombre] = registrar_configuracion(
            nombre, modelo, fase, {**r["params"], **(parametros_fijos or {})}, y_val, r["probas"], datos_ejecucion,
            con_estado=con_estado, eleccion=eleccion if es_elegida else None,
            pipeline_final=pipeline_final if es_elegida else None,
            metadatos_modelo=metadatos_modelo if es_elegida else None, raiz=raiz,
            elegida=(es_elegida and marcar_elegida))
    return ids


# ---------------------------------------------------------------------------
# Consultas (solo lectura)
# ---------------------------------------------------------------------------

def _runs_con_etiqueta(clave, valor, raiz=RAIZ_PROYECTO):
    """Runs de cualquier experimento (también borrados) y estado con la etiqueta `clave = valor`.

    Si el almacén no existe todavía devuelve [] sin crearlo.
    """
    if not (Path(raiz).resolve() / ARCHIVO_BASE_DATOS).exists():
        return []
    cliente = MlflowClient(tracking_uri=uri_almacen(raiz))
    experimentos = cliente.search_experiments(view_type=ViewType.ALL)
    if not experimentos:
        return []
    return cliente.search_runs([e.experiment_id for e in experimentos],
                               filter_string=f"tags.{clave} = '{valor}'",
                               run_view_type=ViewType.ALL, max_results=10000)


def _runs_fase_modelo(fase, modelo, raiz=RAIZ_PROYECTO, configuraciones=None):
    """Runs (de cualquier estado, también borrados) con las etiquetas `fase` y `modelo`. [] si no existe el almacén.

    Con `configuraciones` (un conjunto de nombres) solo devuelve los runs de esas configuraciones, padres e hijos.
    """
    return [r for r in _runs_con_etiqueta(ETIQUETA_FASE, str(fase), raiz)
            if r.data.tags.get(ETIQUETA_MODELO) == modelo
            and (configuraciones is None or r.data.tags.get("configuracion") in configuraciones)]


def marcar_no_elegida(fase, modelo, configuracion, sustituida_por, raiz=RAIZ_PROYECTO):
    """Cambia la etiqueta `elegida` de una configuración a "no" (padre e hijos) y anota la que la sustituye.

    Se usa cuando una rejilla ampliada cambia la combinación elegida de un modelo. Solo cambia etiquetas
    (`elegida` y `sustituida_por`, esta última solo en el padre): no toca métricas, parámetros ni artefactos
    (el modelo guardado en el run padre se queda ahí). Falla si no hay exactamente un padre. Es idempotente.
    Devuelve el número de runs cuya etiqueta se ha puesto.
    """
    runs = _runs_fase_modelo(fase, modelo, raiz, {configuracion})
    padres = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    if len(padres) != 1:
        raise ValueError(f"Se esperaba un run padre de {configuracion} (fase {fase}, {modelo}) y hay {len(padres)}")
    cliente = MlflowClient(tracking_uri=uri_almacen(raiz))
    for run in runs:
        cliente.set_tag(run.info.run_id, "elegida", "no")
    cliente.set_tag(padres[0].info.run_id, "sustituida_por", sustituida_por)
    return len(runs)


def contar_runs_fase(fase, raiz=RAIZ_PROYECTO):
    """Número de runs (de cualquier estado, también borrados) con la etiqueta `fase = fase`."""
    return len(_runs_con_etiqueta(ETIQUETA_FASE, str(fase), raiz))


# ---------------------------------------------------------------------------
# Fase 8: el run de test (se prueban solo en un almacén temporal con datos sintéticos)
# ---------------------------------------------------------------------------

def comprobar_sin_run_test(raiz=RAIZ_PROYECTO):
    """Falla (ValueError) si ya existe algún run de test, de cualquier estado, también borrado.

    Busca con `ViewType.ALL` en todos los experimentos. Debe llamarse ANTES de cargar `test.parquet`.
    """
    existentes = _runs_con_etiqueta(ETIQUETA_CONJUNTO, CONJUNTO_TEST, raiz)
    if existentes:
        detalle = [(r.info.run_id, r.info.status, r.info.lifecycle_stage) for r in existentes]
        raise ValueError(f"Ya existe(n) {len(existentes)} run(s) de test (id, estado, ciclo de vida): {detalle}. "
                         "Se para: decide el usuario, no se borra ni se repite.")


def run_test_existente(raiz=RAIZ_PROYECTO):
    """El run de test ya registrado, o None si todavía no hay ninguno. Solo lectura: no toca `test.parquet`.

    Sirve para reejecutar el notebook 04 después de usar el test (decisión del usuario, 2026-12-10): en vez de
    pararse, se muestran las métricas registradas. Falla (ValueError) si hay más de un run de test o si el que hay
    no terminó bien o está borrado, porque entonces decide el usuario.
    """
    existentes = _runs_con_etiqueta(ETIQUETA_CONJUNTO, CONJUNTO_TEST, raiz)
    if not existentes:
        return None
    detalle = [(r.info.run_id, r.info.status, r.info.lifecycle_stage) for r in existentes]
    if len(existentes) > 1:
        raise ValueError(f"Hay {len(existentes)} runs de test (id, estado, ciclo de vida): {detalle}. Decide el usuario.")
    run = existentes[0]
    if run.info.status != "FINISHED" or run.info.lifecycle_stage != "active":
        raise ValueError(f"El run de test no está terminado y activo (id, estado, ciclo de vida): {detalle}. "
                         "Decide el usuario.")
    return run


def figuras_run(run_id, carpeta="graficas", raiz=RAIZ_PROYECTO):
    """Rutas locales de los PNG guardados en `carpeta` de un run (solo lectura), ordenadas por nombre."""
    cliente = MlflowClient(tracking_uri=uri_almacen(raiz))
    local = Path(cliente.download_artifacts(run_id, carpeta, tempfile.mkdtemp(prefix="figuras_run_")))
    return sorted(local.glob("*.png"))


def registrar_run_test(nombre, modelo, parametros, metricas, figuras=None, datos_ejecucion=None,
                       huella_test=None, raiz=RAIZ_PROYECTO):
    """Registra el ÚNICO run de test: comprueba antes que no existe ninguno y devuelve su id.

    `metricas`: dict de métricas ya calculadas; `figuras`: dict nombre -> figura de matplotlib.
    Nada de este run se usa para elegir nada. Si falla a medias queda `FAILED`: se para y decide
    el usuario (la excepción se propaga y no se reintenta).
    """
    comprobar_sin_run_test(raiz)
    comprobar_nombres_metricas(metricas)
    configurar_mlflow(raiz)
    with mlflow.start_run(run_name=nombre) as run:
        mlflow.set_tags(_etiquetas(FASE_TEST, modelo, CONJUNTO_TEST))
        mlflow.log_params({"modelo": modelo, **parametros})
        if huella_test is not None:
            mlflow.log_param("sha256_test", huella_test)
        if datos_ejecucion is not None:
            registrar_datos_ejecucion(datos_ejecucion)
        _registrar_metricas(metricas)
        for ruta, figura in (figuras or {}).items():
            _registrar_figura(figura, f"graficas/{ruta}")
        return run.info.run_id
