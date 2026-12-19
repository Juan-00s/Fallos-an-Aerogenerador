# Informe: fase 05, modelador, ejecución 04

**Fecha:** 2026-11-28
**Especificaciones leídas:** `CLAUDE.md`; `docs/especificaciones.md` (entero); `docs/fases/fase_04_division.md` a `fase_07_modelos.md`; `docs/informes/fase_05_revisor_03.md`.

## 1. Objetivo y alcance

Cerrar el aviso A1-1 de `fase_05_revisor_03.md` (el validador y el preprocesador podían quedar desalineados con `set_params`) y aplicar las sugerencias de esa revisión sobre `src/pipelines.py`. No se tocó el test ni `Data/`.

## 2. Qué hice

Cambios en `src/pipelines.py`:

- **`comprobar_alineacion(pipeline)`** (nueva): falla con `ValueError` si `validador.con_estado` no coincide con que el preprocesador tenga el transformador `estado` (se mira `preprocesador.transformers`, que existe antes de ajustar). Un pipeline sin validador o sin preprocesador no se comprueba.
- **`PipelineProyecto(Pipeline)`** (nueva): subclase de `Pipeline` que llama a `comprobar_alineacion` al principio de `fit`, `fit_transform` y `fit_predict`. `construir_pipeline` devuelve ahora un `PipelineProyecto`. Como `cross_validate` y `GridSearchCV` clonan el pipeline y llaman a `fit`, quedan protegidos igual que `.fit` directo.
- **`ValidadorDatosAjuste`**: docstrings de `fit` y `transform`; `fit` guarda `feature_names_in_` y `n_features_in_`; nuevo `get_feature_names_out`.
- **`comprobar_datos_ajuste`**: docstring corregida (con scikit-learn 1.9 el imputador pierde la columna; no se desplazan nombres).
- **`comprobar_indices`**: falla si los índices no son enteros (dtype distinto de entero con o sin signo, también booleanos) o están vacíos.

## 3. Decisiones y por qué

- **Subclase de `Pipeline` y no un parámetro enlazado.** El validador no puede ver el preprocesador desde su `fit`, y hacer que `con_estado` del preprocesador cuelgue del validador exigiría un transformador propio. Una subclase comprueba justo en el `fit` del pipeline (como propuso la tarea) y no cambia los pasos ni los nombres (`validador`, `preprocesador`, `modelo`).
- **Consecuencia para MLflow:** el nuevo tipo `src.pipelines.PipelineProyecto` hay que declararlo de confianza en `skops_trusted_types` (se hace en `src/tracking.py`, ver informe de la fase 6).
- **Elección propia (menor):** un array de índices vacío también falla en `comprobar_indices`, con mensaje propio, porque `np.asarray([])` es de tipo float y daría un mensaje engañoso.

## 4. Problemas

Ninguno. Primer intento correcto.

## 5. Desviaciones respecto a la especificación

La tabla de funciones de `fase_05_pipeline.md` no menciona `comprobar_alineacion` ni `PipelineProyecto` (ver propuestas).

## 6. Qué no pude comprobar

- `fit_predict` no se probó (ningún paso del proyecto lo usa); su código es idéntico al de `fit`.
- La alineación solo se comprueba al ajustar: un pipeline desalineado se puede construir y consultar sin error hasta que se llama a `fit`.

## 7. Cifras clave

Todas con Python 3.14.7 y scikit-learn 1.9.0 del entorno `Curso_ML_DS`, con datos sintéticos (600 filas, `DummyClassifier`) salvo el punto 1.

1. **Los 8 ajustes de `comprobar_ajuste` dan exactamente lo mismo.** Guardé el diccionario de resultados de los 8 ajustes, con y sin estado (16 llamadas), antes y después del cambio, y los dos JSON son idénticos byte a byte (`cmp`).
2. **Alineación.** `construir_pipeline(DummyClassifier(), con_estado=True).set_params(validador__con_estado=False).fit(X con NaN en el estado)` ahora falla con `ValueError: El validador y el preprocesador no coinciden: validador.con_estado=False pero el preprocesador lleva el transformador de estado. Usa construir_pipeline(con_estado=...) en vez de set_params.` El caso inverso (`con_estado=False` con el validador a `True`) también falla, con `.fit`, `fit_transform`, `cross_validate` y `GridSearchCV` (todos con `error_score="raise"`).
3. **Lo que sigue funcionando:** `fit` y `cross_validate` con `GroupKFold` con y sin estado; `clone` devuelve `PipelineProyecto`; joblib guarda y carga, y las `predict_proba` son idénticas.
4. **Validador:** tras `fit`, `pipeline.n_features_in_` = 64 (X de la prueba llevaba 63 sensores y el estado), `feature_names_in_` tiene 64 nombres y `get_feature_names_out()` termina en `status_type_id`; antes de `fit`, `get_feature_names_out()` lanza `NotFittedError`.
5. **`comprobar_indices`:** falla con índices float, lista con float, booleanos y vacío; pasa con enteros y con `int32`.

## 8. Propuestas de cambio en la especificación

- Tabla de funciones de `fase_05_pipeline.md`: añadir `comprobar_alineacion` y `PipelineProyecto`; decir que `construir_pipeline` devuelve un `PipelineProyecto`; que `comprobar_datos_ajuste` también comprueba el estado (parámetro `con_estado=None`); que solo `guardar_pipeline` rechaza rutas de `raw`.
- `fase_07_modelos.md`: la regla de no usar `set_params` para `validador__con_estado` sigue siendo buena práctica, pero ya no es la única protección: ahora falla con un error claro.

## 9. Preguntas para el usuario

Ninguna.
