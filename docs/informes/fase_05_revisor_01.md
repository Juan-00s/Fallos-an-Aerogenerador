# Informe: fase 05, revisor, ejecución 01

*El revisor no tiene herramientas de escritura: este informe lo ha copiado la conversación principal a partir de su respuesta final, sin cambios de contenido.*

**Fecha:** 2026-11-26
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_04_division.md`, `docs/fases/fase_05_pipeline.md` (decisiones del usuario del 2026-11-26) y, para contrastar, `docs/fases/fase_03_limpieza.md` (decisión 7). Como contexto: `docs/informes/fase_05_modelador_01.md` y `docs/informes/fase_04_revisor_01.md`.

**Material revisado:**
- `src/pipelines.py`
- `src/division.py` (`pares_validacion_cruzada`)
- `src/preprocessing.py` (`FEATURES`, `COLUMNAS_NO_VARIABLES`)
- `notebooks/03_modelos.ipynb`, con sus 7 celdas y las salidas guardadas
- `Data/processed/train_validacion.parquet` y `Data/processed/asignacion_turbinas.json`

**Criterio de referencia:** las 4 decisiones del usuario de la fase 5:
1. Entran los 63 sensores `_avg` y `status_type_id`.
2. `status_type_id` entra como variable.
3. Mediana + `StandardScaler` en los sensores, ajustados solo con el train de cada ajuste, sin indicador de NaN y con el mismo pipeline para los tres modelos.
4. `status_type_id` pasa tal cual.

**Cómo lo ejecuté:**
- Con `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe -B` (Python 3.14.7, scikit-learn 1.9.0, pandas 3.0.5, numpy 2.5.2, joblib 1.6.0) y `</dev/null`.
- Comprobaciones en el script `rev5.py`, en el directorio temporal de la sesión.
- Ejecuté una copia del notebook con el kernel del entorno, con `PYTHONDONTWRITEBYTECODE=1`, con salida en el directorio temporal (`rev5/nbout/03_env.ipynb`).
- No escribí nada en el proyecto. No abrí `test.parquet`: solo miré su fecha.

## Veredicto

**Aprobado, con cambios menores.**
- El pipeline se ajusta solo con `idx_train` en los 8 ajustes, y transformar la validación no reajusta nada. Lo verifiqué con un cálculo independiente: la salida coincide exactamente con la que da numpy usando las estadísticas del train.
- Entran exactamente las 64 columnas esperadas, en orden, y ninguna identificadora.
- No quedan NaN tras transformar, y la ida y vuelta con joblib reproduce el resultado completo.
- Todas las cifras del informe coinciden con las mías.
- Las salidas guardadas del notebook son idénticas a las que da el entorno correcto.

Los avisos son tres: el kernel del notebook, una contradicción entre las especificaciones de las fases 3 y 5 sobre `status_type_id`, y algunos casos que fallan en silencio.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1. El notebook no guarda un kernel y se ejecutó con el Python del sistema. Las salidas, aun así, son correctas.**

Qué comprobé:
- `notebooks/03_modelos.ipynb` no tiene `kernelspec` en `metadata`, y `language_info.version` es `3.13.5`. Lo ejecutó, por tanto, el Python del sistema, en contra del apartado 3 de la especificación.
- **Por qué pasa.** `python -m jupyter kernelspec list`, lanzado con el Python del entorno, no consulta el entorno. El despachador de `jupyter_core` busca el ejecutable `jupyter-kernelspec` en el PATH.
  - `which -a` da `C:\Users\Usuario\AppData\Local\Programs\Python\Python313\Scripts\jupyter-kernelspec` (y lo mismo para `jupyter` y `jupyter-nbconvert`).
  - En el PATH están las carpetas de Python313 y no la carpeta `Scripts` del entorno, porque el entorno no está activado.
  - Así se ejecuta el `kernelspec` del sistema, que muestra su propio kernel `python3`, en `Python313\share\jupyter\kernels\python3`, con `argv` `"python"`, que el PATH resuelve al Python 3.13 del sistema. Lo mismo le pasó a `jupyter nbconvert`.
- **El entorno sí tiene su kernel.** `KernelSpecManager().find_kernel_specs()`, desde el Python del entorno, devuelve `python3` en `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\share\jupyter\kernels\python3`, y su `kernel.json` apunta al `python.exe` del entorno. El entorno tiene ipykernel 7.3.0 y nbconvert 7.17.1.
- **El problema de fondo es el nombre.** Los dos kernels se llaman `python3` y se muestran como "Python 3 (ipykernel)". Los notebooks 01 y 02 guardan `kernelspec.name = "python3"`, así que cuál se usa depende de qué Jupyter lo abra: desde JupyterLab del entorno (Navigator), el correcto; con `jupyter nbconvert` en un terminal sin activar, el del sistema.
- **Las salidas guardadas son correctas.** Ejecuté una copia con `"<entorno>\python.exe" -m nbconvert --execute --ExecutePreprocessor.kernel_name=python3` hacia el directorio temporal (`language_info` 3.14.7). La salida de texto de las 4 celdas de código es idéntica, carácter a carácter, a la guardada. No hubo errores.
- No cambié ninguna configuración.

**A2. Las especificaciones se contradicen sobre `status_type_id`.**
- `docs/fases/fase_03_limpieza.md`, decisión 7: "`status_type_id` no entra en el baseline. Se probará como ablación (con y sin) en la fase 7, tratado como categórica nominal."
- `docs/fases/fase_05_pipeline.md`, decisiones 2 y 4: entra en el pipeline común de los tres modelos, también en el baseline, y pasa sin codificar, como número.
- El comentario de `src/preprocessing.py`, línea 44, sigue diciendo "no entra en el baseline (decisión 7)".
- `fase_06_baseline.md` y `fase_07_modelos.md` no mencionan `status_type_id`, así que la ablación de la fase 7 queda sin definir.
- El código cumple la fase 5, la más reciente, pero las dos especificaciones no coinciden: lo tiene que resolver el usuario.

**A3. Algunos casos pasan sin error, en contra de la regla "fallar pronto" (apartado 6).** Ninguno afecta a los datos actuales:
- **Una columna sin ningún valor en el train de un ajuste.** `SimpleImputer` la descarta con un aviso y la salida tiene 63 columnas, con los nombres desplazados. Solo lo detecta `comprobar_ajuste`; con `construir_pipeline().fit(...)` no hay error. Hoy ningún sensor está entero a NaN en ningún bloque de train.
- **Un NaN en `status_type_id`.** Pasa sin error, y la salida conserva el NaN. `separar_x_y` no comprueba que el estado esté completo.
- **Un código de estado no visto** (por ejemplo, 3). Pasa sin error. Ya está apuntado como pendiente para la fase 8.
- **`comprobar_ajuste` con índices solapados.** No comprueba que `idx_train` e `idx_val` sean disjuntos ni de turbinas distintas.

## 3. Sugerencias

- **Ruta de `models/`.** `CARPETA_MODELOS = Path("models")` es relativa al directorio de trabajo. Desde `notebooks/`, `guardar_pipeline(pipe, nombre)` sin carpeta crearía `notebooks/models`. En las fases 6 y 7 hay que pasar `PROJECT_ROOT / CARPETA_MODELOS`, o derivar la ruta de `__file__`.
- **Protección de `Data/raw`.** `guardar_pipeline` no se protege contra una ruta dentro de `raw`, a diferencia de `guardar_parquet` y `guardar_asignacion`.
- **Prueba de joblib.** El notebook compara solo `X.head(1000)`. Comparadas las 367.487 filas, es `equals`. Conviene compararlas todas, o comparar también `statistics_`, `mean_` y `scale_`.
- **Comprobación al importar.** Validar que `COLUMNAS_ENTRADA` y `COLUMNAS_PROHIBIDAS` no comparten columnas, por ejemplo con `comprobar_sin_identificadoras(COLUMNAS_ENTRADA)`.
- **Detalles menores:** el mensaje de `comprobar_columnas` siempre añade "..."; `src/__init__.py` no existe aunque la tabla de `src/` lo incluye (`import src` funciona como paquete de espacio de nombres).
- **Especificación:** el apartado 9 de `especificaciones.md` sigue dando la fase 5 como "Plan", y la tabla de notebooks dice que el 03 es de las fases 6 y 7.

## 4. Verificado sin problemas

- **Datos de entrada.** `train_validacion`: 367.487 × 72, 24.772 positivos, turbinas 2, 5, 7, 11, 12 y 13, 0 duplicados por (`asset_id`, `time_stamp`).
- **Asignación.** El JSON es igual a `sortear_asignacion()`, con test {0, 6, 14}.
- **Columnas de entrada.** `COLUMNAS_ENTRADA` son las 63 `_avg` del parquet, en su orden, más `status_type_id`: 64, todas distintas. `COLUMNAS_PROHIBIDAS` es exactamente {`asset_id`, `id`, `event_id`, `time_stamp`, `zona`, `train_test`, `conflicto_etiqueta`, `target`}, sin intersección con las de entrada. Con las 72 columnas, la salida tiene las mismas 64 en orden (`remainder="drop"`).
- **Sin fugas en los 8 ajustes** (comprobación independiente): turbinas de `idx_train` e `idx_val` disjuntas e iguales a las declaradas; la salida coincide con `(x imputada con la mediana del train − media del train) / desviación del train (ddof=0)` calculado con numpy, con error máximo 0,0; como control negativo, un pipeline ajustado con la validación da salidas distintas; transformar dos veces la validación da lo mismo; `status_type_id` sale idéntico.
- **Tamaños de los ajustes.** Coinciden con el notebook y el informe, de 175.750 a 191.737 filas.
- **NaN.** Antes de transformar, entre 256 y 2.289 celdas por bloque (2.545 celdas en 2.260 filas: 2.014 de la turbina 5, 244 de la 2, 1 de la 11 y 1 de la 12), coherente con las 2.263 filas de la especificación contando las 3 del test. Después de transformar, 0 en train y validación en los 8 ajustes.
- **`comprobar_ajuste`**, con el entorno correcto, coincide en los 8 ajustes con el notebook (`medianas_val_distintas_n` de 58, 61, 60 y 58, y `True` en todas las comprobaciones).
- **Ajuste con todo `train_validacion`.** 64 columnas, 0 NaN, |media| máxima de los sensores 6,2578e-15, desviación con ddof=1 de 1,0000013606 (= √(n/(n−1))), 63 columnas float64 y `status_type_id` int64.
- **joblib.** Guardar y cargar en una carpeta temporal reproduce exactamente las 367.487 filas. `cargar_pipeline` lanza `FileNotFoundError` si no existe el archivo.
- **Con un estimador**, los pasos son `["preprocesador", "modelo"]`.
- **Errores que sí se detectan.** `separar_x_y` lanza `ValueError` si falta un sensor o el `target`; `comprobar_sin_identificadoras` lanza `ValueError` con `asset_id`.
- **Convenciones.** Las 9 funciones de la tabla de la fase 5 existen y tienen docstring; constantes al principio; se reutilizan `FEATURES` y `COLUMNAS_NO_VARIABLES`; nombres en español y `snake_case`; el notebook solo llama a `src/`.
- **No se tocó lo que no se debía.** `test.parquet` sin cambios (2026-11-23 18:59:32) y no se carga en el notebook; `models/` vacío; `Data/raw` sin cambios desde el 2026-11-24; no se entrenó ningún modelo.
- **Procesos.** No queda ningún intérprete colgado.
- **Informe del modelador.** Sigue la plantilla y cuenta los problemas.

## 5. No pude verificar

- **El "script equivalente con el entorno" del modelador.** No queda rastro; lo sustituí por mi propia ejecución, que da lo mismo.
- **Cambios previos a la fase 5.** `src/division.py`, `notebooks/02_limpieza_y_target.ipynb` y `asignacion_turbinas.json` tienen la misma fecha de modificación (2026-11-26 22:00:03), anterior a la fase 5; ya no aparece `indice_principal` y el JSON sigue siendo igual a `sortear_asignacion()`. *(Nota de la conversación principal: son los cambios hechos a petición del usuario para quitar `indice_principal`, aplicados con un único script.)*
- **El kernel en JupyterLab.** No sé con qué kernel trabaja el usuario.
- **El pipeline con un modelo entrenado** (fases 6 y 7).

## Decisiones para el usuario

1. **Kernel (A1).** Registrar un kernel con nombre propio (`"<entorno>\python.exe" -m ipykernel install --user --name curso_ml_ds --display-name "Python (Curso_ML_DS)"`) y guardarlo en los tres notebooks, o fijar en la especificación que los subagentes ejecuten `"<entorno>\python.exe" -m nbconvert ... --ExecutePreprocessor.kernel_name=python3`, nunca `jupyter nbconvert`. Conviene reejecutar el 03 con el kernel correcto.
2. **`status_type_id` (A2).** Armonizar la decisión 7 de la fase 3 con las decisiones 2 y 4 de la fase 5: ¿entra en el baseline? ¿Habrá ablación con y sin él en la fase 7, y como categórica o numérica? Corregir también el comentario de `preprocessing.py`, línea 44.
3. **Fallar pronto (A3).** ¿Pedir al `modelador` que compruebe NaN en el estado, una columna vacía en el train e índices disjuntos en `comprobar_ajuste`?
4. **Especificación.** Marcar la fase 5 como hecha y actualizar la tabla de notebooks (el 03 cubre las fases 5, 6 y 7).
5. **Preguntas del modelador.** La 1 ya está contestada (decisión 4 de la fase 5). La 2 (desescalar umbrales para dibujar) *ya la contestó el usuario: sí, solo para el dibujo (anotado en `fase_06_baseline.md`).*
