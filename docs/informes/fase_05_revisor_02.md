# Informe: fase 05, revisor, ejecución 02

*El revisor no tiene herramientas de escritura: este informe lo copia la conversación principal a partir de su respuesta final, sin cambios de contenido.*

**Fecha:** 2026-11-26
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md` (apartados 3 y 6), `docs/fases/fase_03_limpieza.md` (decisión 7), `docs/fases/fase_05_pipeline.md` (decisiones 1 a 4 corregidas el 2026-11-26), `docs/fases/fase_07_modelos.md` (ablación). Además, mi revisión anterior (`docs/informes/fase_05_revisor_01.md`) y el informe nuevo del modelador (`docs/informes/fase_05_modelador_02.md`).

**Material revisado:**
- `src/pipelines.py`, reescrito.
- `notebooks/03_modelos.ipynb`: 9 celdas, 5 de código, con sus salidas guardadas.
- `src/preprocessing.py`, para confirmar que no ha cambiado.
- `src/division.py` (`pares_validacion_cruzada`, `COLUMNA_TURBINA`).
- `Data/processed/train_validacion.parquet` y `Data/processed/asignacion_turbinas.json`.

**Criterio de referencia:** las decisiones corregidas de la fase 5.
1. Por defecto entran solo los 63 sensores `_avg`.
2. `status_type_id` no entra en el baseline. Solo entra si se pide con un parámetro, para la ablación de la fase 7.
3. Los sensores se imputan con la mediana y se escalan con `StandardScaler`, ajustados solo con el train de cada ajuste y sin indicador de NaN.
4. Cuando entra, `status_type_id` pasa por un *one-hot* ajustado con el train, sin escalar y con `handle_unknown="ignore"`. Los códigos no vistos se cuentan.

**Cómo lo ejecuté:**
- Intérprete: `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe -B` (Python 3.14.7, scikit-learn 1.9.0, pandas 3.0.5).
- Scripts `v.py`, `v2.py`, `v3.py`, `v4.py`, `cmp.py` y `nb.py` en el directorio temporal de la sesión (`rev5b`), todos lanzados con `</dev/null`.
- Reejecuté una copia del notebook con el comando del apartado 3 (con `--output-dir` hacia el directorio temporal y `PYTHONDONTWRITEBYTECODE=1`).
- No escribí nada en el proyecto. De `test.parquet` solo miré la fecha.

## Veredicto

**Aprobado.** No hay críticos y quedan dos avisos menores.
- Por defecto entran 63 columnas y `status_type_id` no está.
- Con `con_estado=True` entra como *one-hot* ajustado solo con el train, sin escalar y con `handle_unknown="ignore"`. Salen 67 columnas.
- En los 8 ajustes y en las dos variantes no hay fugas. Lo verifiqué de forma independiente.
- Se resolvieron A3 y todas las sugerencias de mi revisión anterior, salvo `src/__init__.py` (el modelador lo descarta de forma explícita).
- Las cifras del informe coinciden con las mías.
- El notebook se ejecutó con el Python 3.14.7 del entorno, y al reejecutarlo da salidas idénticas.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1. La protección contra un sensor vacío (y contra NaN en el estado) solo actúa a través de `ajustar_pipeline`.**

Qué comprobé, con `v3.py` y 3.000 filas, poniendo `sensor_3_avg` a NaN:
- **`construir_pipeline().fit(v)` no falla.** Lanza un `UserWarning` ("Skipping features without any observed values") y la salida tiene 62 columnas. Los nombres son correctos: `sensor_3_avg` desaparece y `sensor_4_avg` es de verdad el sensor 4.
  - **Esto corrige mi revisión anterior:** con scikit-learn 1.9 los nombres no se desplazan. El daño es perder una variable sin que nada falle, no que las columnas queden mal etiquetadas.
- **`ajustar_pipeline(...)` lanza `ValueError`** con el nombre del sensor.
- **NaN en el estado.** `construir_pipeline(con_estado=True).fit(nn)` con NaN en `status_type_id` aprende las categorías `[0, 1, 4, 5, nan]` sin error. Por `ajustar_pipeline` y `separar_x_y` sí falla.

**¿Basta con proteger solo `ajustar_pipeline`?** Basta con los datos actuales, pero no es estructural.
- **Por qué basta hoy.**
  - En los 8 bloques de train hay como mucho 2.289 celdas NaN, en bloques de 175.750 a 191.737 filas. Ningún sensor está vacío: lo confirma `comprobar_ajuste` en los 8 ajustes y en las dos variantes.
  - El ajuste con todo `train_validacion` tampoco tiene ningún sensor vacío.
  - `status_type_id` no tiene NaN (0 en `train_validacion`).
- **Por qué no es estructural.** En las fases 6 y 7, cualquier `GridSearchCV`, `cross_validate` o `.fit` directo sobre el pipeline salta la comprobación.
- **Recomendación.**
  - Que la fase 6 y la 7 obliguen a usar `ajustar_pipeline`, o a llamar antes a `comprobar_datos_ajuste` en cada bloque.
  - O mover la comprobación dentro del pipeline, con un primer paso validador cuyo `fit` falle. Así queda protegida cualquier ruta de ajuste.

**A2. La especificación de la fase 5 está desactualizada respecto al código.** En `docs/fases/fase_05_pipeline.md`:
- La línea 3 sigue diciendo "pendiente de ajustar el código".
- La línea 49 dice que `separar_x_y` "Devuelve X (las 64 columnas de entrada...)". Hoy son 63 por defecto y 64 con estado.
- La línea 50 aún dice "(pendiente de ajustar)".
- La tabla no incluye las 7 funciones nuevas.

No afecta a los resultados, pero quien lea la especificación esperará 64 columnas. Lo tiene que cambiar el usuario (lo propone también el informe del modelador, apartado 8).

## 3. Sugerencias

- **Ablación de la fase 7.** `fase_07_modelos.md` (línea 44) debería indicar `con_estado=True` junto con `ajustar_pipeline`.
- **Prueba de nombres con estado.** En `comprobar_ajuste`, `orden_ok` compara los nombres con `nombres_esperados(prep)`, que en la parte *one-hot* se deriva de las propias categorías aprendidas, así que esa parte es circular. Queda cubierta por `onehot_igual_train`, por lo que no es un fallo.
- **`comprobar_indices`.** Da por hecho que los índices son posiciones enteras, como los que devuelve `pares_validacion_cruzada`. Una máscara booleana daría un resultado erróneo con `np.intersect1d`. Se podría validar el tipo (`dtype` entero).
- **Pendiente para la fase 8.** Sigue abierto comprobar si el test tiene códigos de estado no vistos. `contar_codigos_no_vistos` funciona también con códigos `float`: 5 filas con 3.0 se cuentan como 5, con el *one-hot* a cero.
- **Kernel con nombre propio.** Sigue siendo opcional.

## 4. Verificado sin problemas

**Datos de entrada**
- `train_validacion`: 367.487 × 72 y 24.772 positivos; turbinas 2, 5, 7, 11, 12 y 13; 0 duplicados por (`asset_id`, `time_stamp`).
- `status_type_id`: int64, sin NaN, con recuentos {0: 336.034, 1: 16.111, 4: 1.555, 5: 13.787}.
- El JSON de asignación es igual a `sortear_asignacion()`.

**Columnas**
- `COLUMNAS_ENTRADA` son las 63 de `FEATURES`, iguales y en el mismo orden que las `_avg` del parquet.
- `COLUMNAS_ENTRADA_CON_ESTADO` tiene 64 columnas y termina en `status_type_id`.
- `COLUMNAS_PROHIBIDAS` es {`asset_id`, `conflicto_etiqueta`, `event_id`, `id`, `target`, `time_stamp`, `train_test`, `zona`}, sin intersección con las de entrada; se comprueba al importar con `comprobar_sin_identificadoras`.
- `separar_x_y` da 63 columnas sin estado y 64 con él.
- Un pipeline por defecto que reciba la columna de estado, o las 72 columnas, sigue sacando 63 (`remainder="drop"`).

**Sin fugas en los 8 ajustes, en las dos variantes** (`v.py` y `v2.py`, cálculo independiente)
- Índices disjuntos que juntos cubren las 367.487 filas; turbinas disjuntas e iguales a las del notebook; ningún par (turbina, `time_stamp`) en train y validación a la vez.
- **Sensores:** la salida de validación coincide exactamente (error 0,0) con (x imputada con la mediana del train − media del train) / desviación del train (ddof=0) calculado en pandas; medianas, medias y escalas aprendidas iguales a las del train. Con numpy puro la diferencia es como mucho 8,5e-7, por el orden de las sumas; no es una fuga.
- ***One-hot*:** categorías exactamente [0, 1, 4, 5] en los 8 ajustes; la matriz de validación es igual a la construida a mano; orden sensores + `status_type_id_0`, `_1`, `_4`, `_5`, las 67 en float64; `contar_codigos_no_vistos` da 0, que es el recuento real.
- Transformar dos veces la validación da lo mismo, y no queda ningún NaN.
- **Control negativo:** un pipeline ajustado con la validación da salidas distintas en los 8 ajustes.
- Ajustar con `warnings` convertidos en error no lanzó ningún aviso.

**Cifras del notebook y del informe:** filas de train de 175.750 a 191.737; NaN antes de transformar de 256 a 2.289 celdas; medianas de validación distintas en 58, 61, 60 y 58 sensores; 0 códigos no vistos; ajuste con todo `train_validacion` con 67 columnas, los mismos recuentos por código, |media| máxima 6,2578e-15 y desviación 1,0000013606. Todo coincide.

**A3 y sugerencias anteriores, resueltas**
- `ValueError` claros: sensor vacío (vía `ajustar_pipeline`); NaN en el estado (vía `separar_x_y`, `contar_codigos_no_vistos` y `comprobar_datos_ajuste`); índices solapados ("comparten 50 filas"); turbina compartida ("[2]"); `idx_train` vacío; pipeline con estado sin la columna de estado.
- `guardar_pipeline` rechaza rutas dentro de `raw` antes del `mkdir`, también `Data/RAW`, `Data/Raw`, `notebooks/../Data/raw` y `Data/raw` relativa.
- joblib compara las 367.487 filas y `statistics_`, `mean_` y `scale_`, en las dos variantes.
- El mensaje de `comprobar_columnas` ya no lleva "...".
- El notebook usa `PROJECT_ROOT / CARPETA_MODELOS`.

**Notebook:** `language_info.version` = 3.14.7 y `kernelspec` = `python3`; contadores 1 a 5, sin salidas de error ni stderr; reejecutado con el comando del apartado 3, el texto de las 5 celdas de código es idéntico; solo carga `train_validacion`.

**Lo que no se debía tocar:** `src/preprocessing.py` sin cambios (2026-11-23 18:25:57); `test.parquet` sin cambios (2026-11-23 18:59:32); `models/` vacío; nada en `Data/raw` posterior al 2026-11-24; no se entrenó ningún modelo.

**Convenciones (apartado 6):** docstrings en todas las funciones; constantes al principio; nombres en español y `snake_case`; se reutilizan `FEATURES`, `COLUMNAS_NO_VARIABLES`, `CARPETA_RAW` y `COLUMNA_TURBINA`; la dependencia `pipelines` → `division` no crea un ciclo.

**Informe del modelador:** sigue la plantilla y cuenta los problemas.

## 5. No pude verificar

- **Procesos abiertos.** Hay un servidor `jupyter-notebook` del entorno (PID 13072, 22:36:50) y un kernel (PID 24428, 22:39:10), que coinciden con la fecha de `notebooks/.ipynb_checkpoints` (22:37); no sé si son del usuario o del modelador. Además, dejé por error un intérprete mío colgado (PID 2960, `python.exe -B -`, 22:52); intenté cerrarlo con `taskkill` y el sistema de permisos lo denegó. No escribe nada, pero conviene cerrarlo.
- **Caché de bytecode.** `src/__pycache__/pipelines.cpython-314.pyc` es anterior a la última versión de `pipelines.py`. No importa: mi reejecución con el código actual da las mismas salidas.
- **El pipeline con un estimador** y su guardado en `models/` (fases 6 y 7).
- **Códigos de estado del test.** No miré el test, a propósito (fase 8).

## Decisiones para el usuario

1. **A1.** Dónde va la protección: fijar en las fases 6 y 7 que todo ajuste (también dentro de una búsqueda de hiperparámetros) pase por `ajustar_pipeline` o `comprobar_datos_ajuste`, o pedir al `modelador` que meta la validación como primer paso del pipeline.
2. **A2.** Actualizar `fase_05_pipeline.md` (estado, 63/64 columnas, quitar "(pendiente de ajustar)", 7 funciones nuevas) e indicar en `fase_07_modelos.md` que la ablación usa `con_estado=True`.
3. **Procesos.** Cerrar el intérprete PID 2960, y el servidor Jupyter (PID 13072) y su kernel (PID 24428) si no son del usuario.
4. **Kernel con nombre propio.** Opcional.
