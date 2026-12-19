# Fase 5: pipeline de preparación

**Estado:** hecha (2026-11-28). Decisión 5 aplicada (`docs/informes/fase_05_modelador_03.md`), pendiente de revisión.
**Subagente responsable:** `modelador`.
**Notebook:** `03_modelos.ipynb`.
**Lee primero:** `docs/especificaciones.md` y `docs/fases/fase_04_division.md`.

## Objetivo

Construir un pipeline reutilizable de preparación de variables que se ajuste **solo con train** y se aplique igual a validation y test.

## Entradas y salidas

| | |
|---|---|
| Entrada | Los conjuntos de la fase 4 |
| Salida | `src/pipelines.py`, con un pipeline de scikit-learn que se importa desde los notebooks |

## Lo que ya sabemos que afecta a esta fase

- Los 63 sensores `_avg` no tienen infinitos ni columnas constantes. Tras la decisión 8 de la fase 3 (valores imposibles a NaN) hay **2.263 filas con NaN**: 2.014 de la turbina 5, 244 de la 2, 1 de la 11, 1 de la 12 (todas en `train_validacion`) y 3 de la 14 (test).
- Los árboles, Random Forest y Gradient Boosting **no necesitan escalado**, porque no son sensibles a la escala de las variables. El plan original incluye imputación y escalado, y habrá que decidir qué se mantiene.
- Cualquier ajuste (medias, medianas, escaladores) se aprende con train y se aplica a los demás conjuntos. Ajustarlo con todos los datos es una fuga de información.
- **Con la validación cruzada de la fase 4 no hay un único train:** el pipeline se ajusta de nuevo con el bloque de entrenamiento de cada uno de los 8 ajustes, y al final con todo `train_validacion` antes del test.

## Decisiones tomadas (usuario, 2026-11-26)

1. **Variables de entrada:** los 63 sensores `_avg` (`FEATURES`). `status_type_id` solo entra de forma opcional, para la ablación de la fase 7 (decisión 2). Quedan fuera `time_stamp`, `id`, `asset_id` (identifica la turbina: el modelo podría aprender "esta turbina" en lugar de "este fallo"), `event_id`, `zona`, `train_test`, `conflicto_etiqueta` y `target`.
2. **`status_type_id` no entra en el baseline** (se mantiene la decisión 7 de la fase 3; corrección del usuario del 2026-11-26, que sustituye a la anterior). El pipeline lo incluye solo si se pide con un parámetro, para la ablación con y sin él de la fase 7. Por defecto no entra.
3. **Pasos del pipeline:** imputación por la mediana y escalado (`StandardScaler`) de los sensores, ajustados solo con el train de cada ajuste. Sin columna indicadora de NaN (funcionaría casi como "es la turbina 5"). Se aplica el mismo pipeline a los tres modelos, aunque los árboles no necesitan el escalado.
4. **Cuando entra, `status_type_id` se trata como categórica nominal** (decisión 7 de la fase 3): codificación *one-hot* ajustada con el train, sin escalar. No tiene NaN y en train toma los valores 0, 1, 4 y 5; un código no visto en train no debe hacer fallar la transformación (`handle_unknown="ignore"`), pero hay que contarlo.
5. **La comprobación de los datos de ajuste es el primer paso del pipeline** (usuario, 2026-11-28). Un paso validador al principio del pipeline, cuyo `fit` falla si un sensor no tiene ningún valor o si `status_type_id` (cuando se usa) tiene NaN. Así queda protegido cualquier ajuste, también los de `GridSearchCV`, `cross_validate` o un `.fit` directo, y no solo los que pasan por `ajustar_pipeline`.

## Reglas y avisos técnicos

- **Pendiente:** en la fase 8, comprobar que `status_type_id` no tiene en test códigos que no estén en train (por ejemplo 2 o 3). El pipeline los dejaría pasar sin error.

- Todo transformador se ajusta con `fit` solo sobre train.
- El pipeline debe poder guardarse junto con el modelo en `models/`.
- Funciones pequeñas y reutilizables, con nombres claros y manejo básico de errores.

## Funciones de `src/`

En `src/pipelines.py`:

| Función | Qué hace |
|---|---|
| `columnas_entrada(con_estado=False)` | Columnas de entrada: los 63 sensores, y `status_type_id` si `con_estado=True` |
| `comprobar_columnas` | Falla si faltan columnas de entrada |
| `comprobar_sin_identificadoras` | Falla si entra alguna columna prohibida (se comprueba también al importar) |
| `comprobar_estado_completo` | Falla si `status_type_id` tiene NaN |
| `separar_x_y(datos, con_estado=False)` | Devuelve X (63 columnas por defecto, 64 con estado, en orden) e y (`target`) |
| `construir_preprocesador(con_estado=False)` | Sensores: mediana y `StandardScaler`; con estado, `status_type_id` en *one-hot* (`handle_unknown="ignore"`), sin escalar. Salida: 63 columnas, o 67 con estado |
| `ValidadorDatosAjuste(con_estado=False)` | Transformador de scikit-learn: su `fit` falla si un sensor no tiene ningún valor o, con estado, si `status_type_id` tiene NaN; su `transform` no cambia los datos |
| `construir_pipeline(estimador=None, con_estado=False)` | Pasos: `validador`, `preprocesador` y, si se da, `modelo`. Cualquier ajuste queda protegido (`.fit`, `cross_validate`, `GridSearchCV`) |
| `comprobar_datos_ajuste` | Falla si algún sensor no tiene ningún valor en los datos de ajuste |
| `ajustar_pipeline` | Envoltorio de `fit`; si el pipeline no tiene validador, comprueba antes los datos |
| `nombres_columnas_salida` / `nombres_esperados` | Nombres de las columnas que produce el pipeline ajustado y los que debería producir |
| `contar_codigos_no_vistos` | Cuenta los códigos de `status_type_id` que no se vieron al ajustar |
| `guardar_pipeline` / `cargar_pipeline` | Guardan y cargan con joblib en `models/`; rechazan rutas dentro de `raw` |
| `comprobar_indices` | Falla si `idx_train` e `idx_val` se solapan o comparten turbinas |
| `comprobar_ajuste` | Ajusta solo con `idx_train` y devuelve las comprobaciones de que no hay fugas |

## Criterios de terminado

- El pipeline se ajusta solo con train.
- Se aplica a validation y test sin reajustarse.
- Está documentado qué columnas entran como variables y por qué.
- El informe del subagente está redactado.
