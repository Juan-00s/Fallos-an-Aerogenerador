# Informe: fase 05, revisor, ejecución 03

*El revisor no tiene herramientas de escritura: este informe lo copia la conversación principal a partir de su respuesta final, sin cambios de contenido (se han compactado algunas listas de cifras).*

**Fecha:** 2026-11-28
**Especificaciones leídas:** `CLAUDE.md`; `docs/especificaciones.md` (apartados 3, 4, 6, 10 y 14); `docs/fases/fase_05_pipeline.md` (decisión 5 y tabla de funciones); `fase_06_baseline.md`, `fase_07_modelos.md` y `fase_08_evaluacion.md`; `.claude/agents/modelador.md` y `evaluador.md`; `docs/informes/fase_05_revisor_02.md` y `docs/informes/fase_05_modelador_03.md`.

**Material revisado:** `src/pipelines.py` (2026-11-28 20:32:21); `notebooks/03_modelos.ipynb` (20:35:00); `Data/processed/train_validacion.parquet` y `asignacion_turbinas.json`; la instalación de MLflow en el entorno `Curso_ML_DS`.

**Cómo lo ejecuté:** `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe -B` (Python 3.14.7), scripts `p1.py`, `p2.py`, `cmp.py`, `ver.py`, `ml1.py` a `ml4.py` en el directorio temporal de la sesión (`rev5c`), con `</dev/null`. De `test.parquet` solo miré la fecha (2026-11-23 18:59:32, sin cambios).

## Veredicto

**Parte 1 (validador): aprobada, con un aviso.** El validador es el primer paso y su `fit` falla con un mensaje claro por `.fit`, `cross_validate` y `GridSearchCV`. Los 8 ajustes con datos reales dan lo mismo que en la revisión 02, sin fugas. El notebook está bien ejecutado y al reejecutarlo da salidas idénticas. Aviso: `set_params` permite desalinear el validador y el preprocesador (A1-1).

**Parte 2 (MLflow): instalación correcta, pero el apartado 14 tiene huecos que conviene cerrar antes de la fase 6.** MLflow 3.18.0 funciona con SQLite, también con rutas con espacios. `mlflow.sklearn.log_model` falla por defecto con el pipeline del proyecto (A2-1). Hay riesgos de fuga del test y contradicciones de permisos sin cubrir.

**Incidencia del revisor:** al probar `log_model`, MLflow lanzó un subproceso sin `-B` que reescribió `src/__pycache__/pipelines.cpython-314.pyc` (20:57:05). Es caché regenerada del `pipelines.py` actual, sin efecto en los resultados, pero es una escritura en el proyecto que no debió provocar.

---

# PARTE 1. Validador como primer paso del pipeline

## 1. Críticos

Ninguno.

## 2. Avisos

**A1-1. `set_params(validador__con_estado=...)` puede dejar el validador y el preprocesador desalineados, y entonces el NaN del estado pasa sin error.**
- `con_estado` es un parámetro del validador, pero en el preprocesador es estructural (el *one-hot* se añade o no al construirlo).
- `construir_pipeline(DummyClassifier(), con_estado=True).set_params(validador__con_estado=False).fit(X_con_NaN_en_estado, y)` no falla, y el *one-hot* aprende `[0.0, 1.0, 4.0, 5.0, nan]`. El caso inverso falla de más.
- El informe del modelador presenta "`set_params(validador__con_estado=False)` funciona" como prueba de compatibilidad, y en realidad es la forma de saltarse la protección. Si en la fase 7 se mete `validador__con_estado` en una rejilla para la ablación, el error pasa sin aviso.
- Recomendación: la ablación siempre con `construir_pipeline(con_estado=...)`, nunca con `set_params`; o que el validador compruebe que coincide con el preprocesador.

## 3. Sugerencias

- La docstring de `comprobar_datos_ajuste` (líneas 127-128) dice que el imputador "desplazaría las demás"; con scikit-learn 1.9 se pierde la columna, no se desplazan los nombres.
- `ValidadorDatosAjuste.fit` y `.transform` no tienen docstring (apartado 6).
- El validador no deja atributos ajustados: `check_is_fitted(validador)` lanza `NotFittedError` tras `fit`; `pipeline.feature_names_in_` y `n_features_in_` dan `AttributeError`; `get_feature_names_out()` falla. Hoy no rompe nada. Bastaría guardar `feature_names_in_` y `n_features_in_` en `fit` y añadir `get_feature_names_out`.
- Tabla de funciones de `fase_05_pipeline.md`: `comprobar_datos_ajuste` también comprueba el estado (parámetro `con_estado=None`); solo `guardar_pipeline` rechaza rutas de `raw` (`cargar_pipeline` solo lee).
- Pendiente de la revisión 02: `comprobar_indices` sigue sin validar que los índices sean enteros.

## 4. Verificado sin problemas

- **Pasos:** `['validador', 'preprocesador']`, y con estimador `['validador', 'preprocesador', 'modelo']`.
- **El `fit` falla con `ValueError` y el mensaje del validador** (600 filas sintéticas y `DummyClassifier`): sensor vacío, con y sin estado ("Sensores sin ningún valor observado en los datos de ajuste: ['sensor_3_avg']"); NaN en el estado ("'status_type_id' tiene 3 valores NaN"); `fit_transform` sin modelo; con estado y sin la columna ("Faltan 1 columnas de entrada"); un array de numpy ("El validador necesita un DataFrame"). Con `cross_validate` y `GridSearchCV` con `error_score="raise"` sale el mensaje limpio cuando fallan todos los ajustes y también cuando solo falla un pliegue (`GroupKFold`).
- **Con el `error_score` por defecto el fallo parcial queda oculto:** `cross_validate` devuelve `[0.44, 0.465, nan]` con solo un `FitFailedWarning`; con NaN en el estado, `[0.5, nan, nan]`; `GridSearchCV` devuelve `mean_test_score` `[nan, nan]` y aun así elige `best_params_` y reajusta. Confirma que la regla `error_score="raise"` es necesaria.
- **Sin estado, el validador no oculta problemas:** no mira `status_type_id` y el preprocesador lo descarta; con NaN en esa columna salen 63 columnas sin NaN y el estado no llega al modelo.
- **`transform` no hace nada:** devuelve el mismo objeto, no aprende nada y no falla con un sensor vacío al transformar.
- **`clone`, `get_params` y joblib:** `clone` conserva los pasos; `get_params` da `validador__con_estado`; joblib en carpeta temporal da los mismos pasos, la misma salida y las mismas `predict_proba`; el pipeline cargado y su `clone` siguen fallando al reajustar con NaN en el estado o un sensor vacío.
- **Datos reales, verificación independiente:** `train_validacion` 367.487 × 72, 24.772 positivos, turbinas 2, 5, 7, 11, 12 y 13, sin duplicados, `status_type_id` int64 sin NaN. En los 8 ajustes y las dos variantes: índices disjuntos que cubren todo, sin turbinas ni instantes comunes; salida idéntica a la del `ColumnTransformer` solo; error 0,0 frente al cálculo a mano; *one-hot* `[0, 1, 4, 5]`; 63 y 67 columnas; 0 NaN tras transformar (antes: 259, 2.286, 2.285, 260, 263, 2.282, 2.289 y 256); medianas de validación distintas en 58 a 61 sensores; control negativo con salidas distintas. Ajuste con todo `train_validacion`: 63 y 67 columnas, 0 NaN, |media| máxima 6,2578e-15, desviación 1,0000013606. Todo igual que en la revisión 02.
- **Notebook:** `language_info.version` 3.14.7, `kernelspec` `python3`, 11 celdas (6 de código, contadores 1 a 6), sin errores; reejecutado en un directorio temporal, texto de salida idéntico; solo carga `train_validacion`.
- **Tabla de funciones de la fase 5:** las 16 entradas existen con lo que dicen, salvo las dos imprecisiones de "Sugerencias". Los avisos A2 de la revisión 02 quedan resueltos.
- **Lo que no se debía tocar:** `Data/raw` sin cambios desde el 2026-11-24; `models/` vacía; `preprocessing.py` sin cambios; no se entrenó ningún modelo del proyecto.

---

# PARTE 2. MLflow

## 1. Críticos

Ninguno todavía, porque no se ha registrado nada. A2-1 y A2-2 serían críticos si `tracking.py` se escribe sin tenerlos en cuenta.

## 2. Avisos

**A2-1. `mlflow.sklearn.log_model` falla por defecto con el pipeline del proyecto.**
- MLflow 3.18 usa por defecto `skops`, y `log_model(pipe, name="pipeline")` da `MlflowException: ... Untrusted types found in the file: ['numpy.dtype', 'src.pipelines.ValidadorDatosAjuste']`. El *run* padre se quedó en `FAILED`.
- Funciona con `skops_trusted_types=["src.pipelines.ValidadorDatosAjuste", "numpy.dtype"]` o con `serialization_format="cloudpickle"` (con un aviso de seguridad).
- Cargar el modelo exige que `src` sea importable: sin `src` en `sys.path`, `ModuleNotFoundError`. Hará falta `code_paths` o fijar el `sys.path`.
- Hay que decidir el formato y si `models/` (joblib) y MLflow usan el mismo.

**A2-2. Los artefactos acaban en `<directorio de trabajo>/mlruns` si el experimento no se crea con `artifact_location`.**
- El experimento "Default" (id 0), que MLflow crea siempre, apunta a `file:<cwd>/mlruns/0`; uno creado sin `artifact_location`, a `file:<cwd>/mlruns/<id>`. Si `mlflow.db` se crea desde `notebooks/`, se escribiría en `notebooks/mlruns/`.
- El apartado 14 debería fijar: crear el experimento con `artifact_location = (raíz / "mlartifacts").as_uri()`, fijarlo siempre con `set_experiment` y no usar nunca "Default".
- En MLflow 3 los modelos se guardan en `mlartifacts/models/m-<id>/artifacts/`, no dentro de la carpeta del *run*.

**A2-3. Riesgos de fuga del test que el apartado 14 no cubre.**
- `mlflow.sklearn.autolog()` registra métricas al llamar a `sklearn.metrics` sobre cualquier conjunto, también el test. Propuesta: prohibirlo.
- `input_example` y `signature` guardan filas de datos como artefacto; propuesta: no usarlos en ninguna fase.
- La comprobación de que no existe *run* de test debe hacerse **antes de cargar `test.parquet`**.
- La búsqueda del *run* de test debe usar `ViewType.ALL` y cualquier estado: con la búsqueda por defecto un *run* borrado no se ve (`ACTIVE_ONLY` encuentra 0 y `ALL` encuentra 1); un *run* que falla a medias queda como `FAILED`. Propuesta si el *run* de test falla a medias: se para y decide el usuario, sin borrarlo ni repetirlo.

**A2-4. Nombres de métricas.**
- No valen `pr_auc_p0_A->B` (`>`) ni `pr_auc(p0)`; sí valen `pr-auc p0_A.B/1`, `métrica_ñ` y `pr_auc`. El nombre de *run* `p0_A->B` y la etiqueta `ajuste = p0_A->B` funcionan.
- Propuesta: en cada *run* hijo `pr_auc`, `precision`, `recall`, `f1` y `roc_auc`; en el padre `pr_auc_media`, `pr_auc_desv`, etc.; el ajuste en la etiqueta y el nombre del *run*.
- Los parámetros no se pueden cambiar ("Changing param values is not allowed"): el umbral y el criterio se registran una sola vez, cuando ya estén elegidos.

**A2-5. Permisos y responsables.**
- El apartado 10 y `fase_08_evaluacion.md` limitan al `evaluador` a `evaluation.py`, el notebook 04 y MLflow; `evaluador.md` añade `docs/informes/`; el criterio de terminado de la fase 8 pide actualizar `README.md`, que no está en ninguna lista.
- `src/tracking.py` lo crea el `modelador` y el `evaluador` no puede editarlo. Propuesta: que la fase 6 exija en `tracking.py` la comprobación de que no existe *run* de test y el registro del *run* de test.
- Lectura de `mlflow.db` por el `revisor`: `MlflowClient` sobre un `mlflow.db` existente no lo cambia, pero sobre una ruta sin base de datos **la crea**. `sqlite3` con `?mode=ro` lee sin riesgo. Propuesta: `sqlite3` en solo lectura (o `MlflowClient` solo si el archivo existe) y nunca lanzar `mlflow ui`.
- La fase 8 no dice si la comprobación de sensibilidad (los 8 ajustes) se registra en MLflow ni con qué etiquetas, y `fase_08_evaluacion.md` no tiene la regla `error_score="raise"`.

**A2-6. ¿Qué pipeline se guarda en MLflow?** No está dicho si uno por ajuste en los hijos o uno con todo `train_validacion` en el padre, ni si también para las configuraciones descartadas. Con Random Forest, 8 modelos por configuración pueden ocupar mucho en `mlartifacts/`, que no se borra. Tampoco dónde se prueba `tracking.py`: propuesta, en un almacén temporal.

**A2-7. La instalación con pip sobrescribió un paquete de conda:** `certifi` pasó de 2026.7.22 (conda) a 2026.11.20 (pip). `pip check` no da conflictos.

## 3. Sugerencias

- Pasar `pip_requirements` en `log_model`, para que MLflow no lance un subproceso que importa `src` (más lento y escribe `__pycache__`).
- MLflow 3.18 envía telemetría por defecto; se desactiva con `MLFLOW_DISABLE_TELEMETRY=true` o `DO_NOT_TRACK=true`.
- `import mlflow` muestra un mensaje "mlflow.agent.hint"; se silencia con `MLFLOW_DISABLE_AGENT_HINT=1`.
- Fijar el formato de la etiqueta `fase` y si el *run* de test lleva la huella de `test.parquet`.
- El árbol del apartado 4 cita `.claude/settings.json` (permisos que protegen `Data/raw`) y `README.md`, que no existen: hoy no hay ninguna regla de permisos que proteja `Data/raw` ni `mlflow.db`.

## 4. Verificado sin problemas

- **Instalación:** MLflow, `mlflow-skinny` y `mlflow-tracing` 3.18.0; pandas 3.0.5, numpy 2.5.2 y scikit-learn 1.9.0 con fechas de instalación anteriores; `pip check` sin conflictos; `import mlflow, mlflow.sklearn` en 1,9 s.
- **Almacén SQLite** en carpeta temporal con espacios: se registró y leyó un *run* padre con un hijo, un parámetro, métricas, un artefacto `.txt` y el pipeline con `DummyClassifier` (en `skops` con tipos de confianza y en `cloudpickle`); `load_model` da las mismas `predict_proba`. El directorio de trabajo quedó vacío cuando el experimento tenía `artifact_location`.
- **El proyecto sin registros:** no existen `mlflow.db`, `mlartifacts/` ni `mlruns/`.

## 5. No pude verificar

- **Escritura involuntaria:** `src/__pycache__/pipelines.cpython-314.pyc` cambió el 2026-11-28 a las 20:57:05 por el subproceso de `log_model`. Es caché, no cambia ningún resultado. Ningún otro archivo del proyecto cambió después de las 20:51.
- `mlflow ui` (no lanzado); `autolog` (no probado); el fallo de un solo pliegue solo con datos sintéticos; el test (no mirado).
- **Procesos:** al terminar, 0 procesos `python.exe` abiertos.

## Decisiones para el usuario

1. **A1-1.** La ablación de la fase 7 solo con `construir_pipeline(con_estado=...)`, nunca con `set_params`, o que el validador compruebe que coincide con el preprocesador.
2. **A2-1.** Formato de los modelos en MLflow (`skops` con tipos de confianza o `cloudpickle`) y cómo se hace importable `src` al cargarlos.
3. **A2-2.** Experimento con `artifact_location` en `mlartifacts/`; nunca "Default".
4. **A2-3.** Prohibir `autolog`; sin `input_example` ni `signature`; comprobación del *run* de test antes de cargar `test.parquet`, con `ViewType.ALL`; qué hacer si el *run* de test falla a medias.
5. **A2-4.** Nombres de métricas en hijos y padre; el ajuste en una etiqueta.
6. **A2-5.** Permisos del `evaluador` (`docs/informes/`, `README.md`, `tracking.py`); funciones del *run* de test en `tracking.py`; lectura de `mlflow.db` por el `revisor`; registro y `error_score="raise"` en la comprobación de sensibilidad de la fase 8.
7. **A2-6.** Qué pipeline se registra por configuración, y pruebas de `tracking.py` en un almacén temporal.
8. **A2-7 y sugerencias.** Aceptar el cambio de `certifi`; desactivar la telemetría; crear `.claude/settings.json`.
