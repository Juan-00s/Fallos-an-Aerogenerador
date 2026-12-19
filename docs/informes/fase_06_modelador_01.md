# Informe: fase 06, modelador, ejecución 01

**Fecha:** 2026-11-28
**Especificaciones leídas:** `CLAUDE.md`; `docs/especificaciones.md` (entero, con atención a los apartados 3, 5, 6, 10 y 14); `docs/fases/fase_04_division.md` a `fase_07_modelos.md`; `docs/informes/fase_05_revisor_03.md`.

## 1. Objetivo y alcance

Crear `src/tracking.py` (apartado 14), entrenar el baseline (árbol de decisión) con la rejilla de la fase 6 en los 8 ajustes de la validación cruzada, elegir combinación y umbral, reentrenar con todo `train_validacion`, guardarlo con su umbral, registrarlo todo en MLflow y leer el árbol en unidades reales. **No se cargó, transformó ni miró `test.parquet`** (solo su fecha de modificación, que sigue siendo 2026-11-23 18:59:32) y no se registró nada del test.

## 2. Qué hice

**Archivos nuevos**
- `src/tracking.py`: configuración de MLflow y registro (ver apartado 3).
- `src/modelos.py`: baseline, métricas, elección de combinación y umbral, gráficas y lectura del árbol.
- `models/baseline_arbol.joblib` (pipeline completo: validador, preprocesador y árbol) y `models/baseline_arbol.json` (umbral, hiperparámetros, criterios y semilla).
- `mlflow.db` y `mlartifacts/` en la raíz (experimento `deteccion_fallos_aerogeneradores`).

**Archivos cambiados**
- `notebooks/03_modelos.ipynb`: sección de la fase 6 (7 celdas de código y 2 de texto), más una celda de la alineación del validador en la sección de la fase 5. Reejecutado entero con el Python del entorno (`nbconvert`); `language_info.version` = 3.14.7, 21 celdas, 0 errores, 5 imágenes. La parte 1 (`src/pipelines.py`) está en `fase_05_modelador_04.md`.

**Funciones de `src/modelos.py`:** `construir_arbol`, `construir_pipeline_arbol`, `combinaciones_rejilla`, `nombre_combinacion`, `predecir_ajuste`, `evaluar_combinacion`, `ejecutar_rejilla`, `entrenar_modelo_final`, `calcular_metricas`, `metricas_por_ajuste`, `resumir_metricas`, `resumen_rejilla`, `elegir_combinacion`, `curva_f1`, `umbral_maximo_f1`, `metricas_con_umbral`, `matriz_confusion`, `figura_curvas_pr`, `figura_curvas_roc`, `figura_matriz_confusion`, `figura_f1_umbral`, `leer_descripciones`, `umbrales_reales`, `tabla_divisiones`, `texto_arbol`, `figura_arbol`, `mostrar_figura`, `guardar_metadatos_modelo`.

**Funciones de `src/tracking.py`:** `configurar_mlflow`, `uri_almacen`, `ruta_artefactos`, `huella_sha256`, `versiones_librerias`, `preparar_datos_ejecucion`, `registrar_datos_ejecucion`, `comprobar_nombres_metricas`, `registrar_modelo`, `registrar_configuracion` (padre y un hijo por ajuste), `registrar_rejilla` (todas las configuraciones, idempotente), `contar_runs_fase`, y para la fase 8 `comprobar_sin_run_test` y `registrar_run_test`.

## 3. Decisiones y por qué

Las del usuario (rejilla, criterio, umbral, modelo final, dibujo en unidades reales, `error_score="raise"`, configuración de MLflow) se aplicaron tal cual. **Elecciones propias**, todas menores y reversibles:

1. **Archivo nuevo `src/modelos.py`** (y no dentro de `pipelines.py`): separa el modelado de la preparación, y las métricas y gráficas servirán igual en las fases 7 y 8. Propuesta de cambio en la tabla de `src/` en el apartado 8.
2. **"Prácticamente empatadas" = PR-AUC media a 0,01 o menos de la mejor** (puntos absolutos; constante `TOLERANCIA_EMPATE`). Motivo: la desviación entre ajustes de cada combinación es de 0,012 a 0,045, así que una diferencia menor que 0,01 no se distingue del ruido. Entre las empatadas se elige la de menos `max_depth` y, a igualdad, la de más `min_samples_leaf`. Lo fijé antes de ver el resultado y registré la sensibilidad (apartado 7): con 0,005, 0,01, 0,02 y 0,05 sale la misma combinación; solo con tolerancia 0 saldría otra.
3. **Precisión, recall y F1 de las 12 combinaciones, con umbral 0,5.** Esas tres métricas no existen sin umbral, y el decidido (decisión 3) se calcula solo para la combinación elegida. Para poder comparar las 12 en MLflow, los runs hijos llevan `precision`, `recall` y `f1` con el mismo umbral de referencia 0,5 (parámetro `umbral_referencia`); el run de la elegida añade además `precision_umbral`, `recall_umbral` y `f1_umbral` (por ajuste, y `_media`, `_desv` y `_conjunta` en el padre) con su umbral, y los parámetros `umbral_decision`, `criterio_umbral` y `criterio_eleccion`, registrados una sola vez. Pregunta 1.
4. **Bucle propio con hilos, no `GridSearchCV`.** `evaluar_combinacion` ajusta un pipeline nuevo por ajuste con `predict_proba` sobre la validación y reparte los 8 ajustes entre 8 hilos (`joblib`, sin procesos nuevos). Una excepción en cualquier ajuste se propaga (equivale a `error_score="raise"`).
5. **Desviación entre ajustes con `ddof=1`.**
6. **Umbral:** se predice positivo si la probabilidad es mayor o igual que el umbral; se busca el máximo F1 entre todos los umbrales de la curva Precision-Recall de los 8 ajustes concatenados. Cada turbina está en la validación de 4 de los 8 ajustes, así que pesa igual que las demás.
7. **Modelo guardado:** `baseline_arbol.joblib` (el pipeline, sin cambios) y `baseline_arbol.json` aparte con el umbral, para no inventar un contenedor nuevo. También va en MLflow, como `metadatos.json`.
8. **MLflow:** nombres de runs `arbol_d3_h5000` (padre) y `arbol_d3_h5000 p0_A->B` (hijo); etiquetas extra `configuracion` y `elegida` (`si` o `no`); versiones de las librerías y huella como parámetros; modelo con `serialization_format="skops"`, `pip_requirements` explícitos, y como código una copia temporal de `src/*.py` (sin `__pycache__` ni `.ipynb_checkpoints`, que de otro modo MLflow copiaba).
9. **`skops_trusted_types`:** además de `src.pipelines.ValidadorDatosAjuste` y `numpy.dtype`, hubo que añadir `src.pipelines.PipelineProyecto` (nueva clase de la parte 1) y `sklearn.tree._tree.Tree` (sin él MLflow se negó a guardar el árbol: "Untrusted types found"). Son tipos propios o el almacén de nodos del árbol que acabamos de entrenar. Para Random Forest y boosting hará falta revisar de nuevo la lista. Pregunta 3.
10. **Idempotencia:** `registrar_rejilla` cuenta los runs con `fase = 6`; si ya hay 108 no registra nada, y si hay un número distinto falla. Así reejecutar el notebook no duplica runs.
11. **Texto de las unidades:** `feature_description.csv` trae el símbolo de grado ya estropeado (U+FFFD); `leer_descripciones` lo muestra como "°" solo para leer.
12. **Figuras con `matplotlib.figure.Figure`**, sin `pyplot`, para que no abran ventanas; `mostrar_figura` las pasa a PNG en el notebook.

## 4. Problemas

- **`log_model` rechazó el árbol** por `sklearn.tree._tree.Tree` no confiable (ver 3.9). Se corrigió en el almacén temporal.
- **`code_paths=[src]` copiaba `.ipynb_checkpoints` y cachés** al artefacto del modelo. Se cambió a una copia temporal limpia.
- **Las figuras creadas sin `pyplot` no se pintaban en el notebook** (salían como texto `<Figure size ...>`), y `plot_tree` falló sin lienzo (`FigureCanvasBase` sin `get_renderer`). Se arregló con `FigureCanvasAgg` y `mostrar_figura`.
- **Un error propio** al escribir `texto_arbol` (un salto de línea literal en un `return`) dejó un `SyntaxError`; se vio al importar y se corrigió.
- **Tiempo:** un ajuste tarda de 8 a 16 s (4 s son del preprocesado con salida *pandas*); en serie, unos 13 a 26 min (estimado a partir de 8-16 s por ajuste). Con 8 hilos la rejilla tarda de 270 a 410 s. El notebook completo, unos 8-10 min.
- **El experimento "Default" existe en `mlflow.db`** (MLflow lo crea siempre al crear la base) con `artifact_location` en `notebooks/mlruns/0`, porque la base se creó con el notebook desde `notebooks/`. Nunca se usa y no se ha creado ninguna carpeta `mlruns`. Pregunta 4.

## 5. Desviaciones respecto a la especificación

- `skops_trusted_types` lleva dos tipos más de los que decía el apartado 14 (3.9).
- Las 12 combinaciones se comparan en precisión, recall y F1 con el umbral de referencia 0,5 y no con un umbral propio (3.3).
- `tracking.py` importa `src.modelos` (métricas y gráficas): la tabla de `src/` lo describe como "configuración de MLflow y funciones de registro".

## 6. Qué no pude comprobar

- **El test:** no se tocó; las funciones `comprobar_sin_run_test` y `registrar_run_test` solo se probaron en almacenes temporales con datos sintéticos.
- **`mlflow ui`:** no se lanzó, así que no he visto cómo se ven los runs ni las gráficas en la interfaz; solo leí `mlflow.db` en modo lectura (`sqlite3`, `?mode=ro`) y con `MlflowClient` en los almacenes temporales.
- **`fit_predict` y la rejilla con `con_estado=True`** (fase 7): no se probaron.
- **Por qué el baseline generaliza tan mal:** solo tengo la evidencia del apartado 7, no un diagnóstico (ver pregunta 2).
- La carga del modelo desde MLflow se comprobó en un almacén temporal, con un proceso nuevo y sin `src` en el `sys.path` (carga bien); no se cargó el modelo del almacén real.

## 7. Cifras clave

Todas salen del notebook ejecutado (o de scripts con los mismos datos y funciones, en el directorio temporal de la sesión).

**Datos.** `train_validacion`: 367.487 filas, 24.772 positivos. Positivos en la validación de cada ajuste: 13.106, 11.666, 13.106, 11.666, 13.250, 11.522, 13.250 y 11.522 (`p0_A->B` ... `p3_B->A`). Prevalencia en la validación: 0,060 a 0,075 (media 0,0675).

**Las 12 combinaciones** (8 ajustes; precisión, recall y F1 con umbral 0,5):

| Combinación | PR-AUC media | PR-AUC desv. | ROC-AUC media | Precisión | Recall | F1 |
|---|---|---|---|---|---|---|
| d3, hoja 5000 (**elegida**) | **0,1018** | 0,0338 | 0,5729 | 0,1021 | 0,1985 | 0,1179 |
| d3, hoja 1000 | 0,0972 | 0,0289 | 0,5666 | 0,0776 | 0,2164 | 0,1004 |
| d3, hoja 200 | 0,0986 | 0,0260 | 0,5806 | 0,0895 | 0,2772 | 0,1207 |
| d5, hoja 5000 | 0,1018 | 0,0420 | 0,5672 | 0,0885 | 0,1584 | 0,1087 |
| d5, hoja 1000 | 0,0890 | 0,0300 | 0,5374 | 0,0949 | 0,1855 | 0,0975 |
| d5, hoja 200 | 0,0909 | 0,0238 | 0,5484 | 0,1057 | 0,2436 | 0,1106 |
| d7, hoja 5000 | 0,1012 | 0,0445 | 0,5693 | 0,0874 | 0,1684 | 0,1083 |
| d7, hoja 1000 | 0,0928 | 0,0300 | 0,5556 | 0,1163 | 0,1387 | 0,0940 |
| d7, hoja 200 | 0,0861 | 0,0164 | 0,5371 | 0,1088 | 0,1730 | 0,0926 |
| d10, hoja 5000 | **0,1023** | 0,0438 | 0,5719 | 0,0874 | 0,1684 | 0,1083 |
| d10, hoja 1000 | 0,0921 | 0,0284 | 0,5619 | 0,1129 | 0,1263 | 0,0899 |
| d10, hoja 200 | 0,0818 | 0,0120 | 0,5283 | 0,1206 | 0,1782 | 0,1035 |

- **Mejor PR-AUC media:** `arbol_d10_h5000` (0,1023). **Empatadas** (a 0,01 o menos): `d3_h5000`, `d3_h1000`, `d3_h200`, `d5_h5000`, `d7_h5000`, `d7_h1000` y `d10_h5000`. **Elegida:** `max_depth=3`, `min_samples_leaf=5000` (la más simple). Sensibilidad a la tolerancia (0; 0,005; 0,01; 0,02; 0,05): `d10_h5000`, y `d3_h5000` en las otras cuatro.
- **Elegida, por ajuste** (precisión, recall y F1 con umbral 0,5):

| Ajuste | PR-AUC | Prevalencia | ROC-AUC | Precisión | Recall | F1 |
|---|---|---|---|---|---|---|
| p0_A->B | 0,0665 | 0,0727 | 0,4301 | 0,0189 | 0,0138 | 0,0160 |
| p0_B->A | 0,1408 | 0,0623 | 0,6609 | 0,1048 | 0,6155 | 0,1791 |
| p1_A->B | 0,0642 | 0,0684 | 0,4393 | 0,0283 | 0,0120 | 0,0168 |
| p1_B->A | 0,1233 | 0,0663 | 0,6640 | 0,1837 | 0,4625 | 0,2629 |
| p2_A->B | 0,1336 | 0,0754 | 0,6620 | 0,1684 | 0,2193 | 0,1905 |
| p2_B->A | 0,0718 | 0,0601 | 0,5611 | 0,0267 | 0,0528 | 0,0355 |
| p3_A->B | 0,1333 | 0,0709 | 0,6252 | 0,2839 | 0,2080 | 0,2401 |
| p3_B->A | 0,0810 | 0,0638 | 0,5408 | 0,0017 | 0,0045 | 0,0025 |

- **Umbral:** 0,3669 (F1 de los 8 ajustes juntos: 0,1585). Con ese umbral, ajustes juntos: precisión 0,0967, recall 0,4391, F1 0,1585, ROC-AUC 0,5816, PR-AUC 0,0994. Matriz de confusión juntos: VN 964.345, FP 406.515, FN 55.578, VP 43.510 (unas 9,3 falsas alarmas por acierto). Por ajuste (VN, FP, FN, VP, precisión, recall, F1): `p0_A->B` 146.704, 20.527, 11.938, 1.168, 0,054, 0,089, 0,067; `p0_B->A` 114.154, 61.330, 4.486, 7.180, 0,105, 0,616, 0,179; `p1_A->B` 159.551, 18.842, 11.920, 1.186, 0,059, 0,091, 0,072; `p1_B->A` 113.408, 50.914, 4.412, 7.254, 0,125, 0,622, 0,208; `p2_A->B` 148.146, 14.354, 10.344, 2.906, 0,168, 0,219, 0,191; `p2_B->A` 93.873, 86.342, 3.829, 7.693, 0,082, 0,668, 0,146; `p3_A->B` 98.711, 74.951, 4.931, 8.319, 0,100, 0,628, 0,172; `p3_B->A` 89.798, 79.255, 3.718, 7.804, 0,090, 0,677, 0,158. Entre ajustes: precisión 0,0978 (desv. 0,0368), recall 0,4511 (0,2673), F1 0,1491 (0,0527).
- **El baseline generaliza poco a turbinas nuevas.** PR-AUC media de la elegida 0,1018 frente a una prevalencia de 0,0675 (1,5 veces); ROC-AUC media 0,5729. En 2 ajustes (`p0_A->B`, `p1_A->B`) la PR-AUC queda por debajo de la prevalencia y la ROC-AUC es menor que 0,5. Comprobación aparte (script temporal, ajustes `p0_A->B` y `p0_B->A`): en el propio train el mismo árbol tiene PR-AUC 0,3773 y 0,4408, y ROC-AUC 0,9144 y 0,8986, frente a 0,0665/0,4301 y 0,1408/0,6609 en la validación. Por turbina (misma comprobación): en `p0_A->B` la turbina 12 da PR-AUC 0,126 con prevalencia 0,131 y la 13, 0,068 con 0,075; en `p0_B->A` la 7 da 0,346 con prevalencia 0,144 y la 11, 0,048 con 0,048. Las turbinas 2 y 5 no tienen positivos.
- **Modelo final** (`arbol_d3_h5000` con todo `train_validacion`): profundidad 3, 8 hojas, 15 nodos. Sus probabilidades de hoja son 0,0236; 0,068; 0,417; 0,4386; 0,4579; 0,5; 0,8098 y 0,9123, así que con el umbral 0,3669 predice positivo en 6 de las 8 hojas, el 48,6 % de las filas de `train_validacion` (en muestra: recall 0,9643, precisión 0,1338; no es una métrica de validación). Al cargar `baseline_arbol.joblib` da exactamente las mismas probabilidades.
- **Primeras divisiones del árbol final** (umbral en unidades reales; izquierda = "menor o igual"; "positivos" = proporción ponderada con `class_weight="balanced"`, 0,5 en la raíz):
  1. Raíz: `Outside temperature` (sensor_8, °C) <= 13,68 (367.487 filas).
  2. Rama izquierda (196.246 filas, positivos 0,25): `Reactive power` (kvar) <= -0,0101. Si sí (29.356 filas, 0,64): `Temperature internal consumption transformer` <= 30,18 °C (hoja clase 1, 5.008 filas, 0,91). Si no (166.890, 0,10): `Inverter torque` (Nm) <= 25,65 (hoja clase 0 con 158.491 filas y 0,07 en el lado "mayor").
  3. Rama derecha (171.241 filas, 0,65): `Transformer cell temperature` <= 78,7 °C. Si sí (130.064, 0,71): `Rotor bearing temperature 2` <= 49,16 °C (a la derecha, hoja clase 1 con 63.757 filas y 0,81). Si no (41.177, 0,19): `Estimated tower natural frequency` <= 221,8 mHz (a la izquierda, hoja clase 0 con 30.420 filas y 0,02).
  - **Lectura con `feature_description.csv`:** la raíz es la temperatura exterior, una variable de clima y no del estado de la máquina; las demás son potencia reactiva, par del inversor y temperaturas del transformador y de los rodamientos, que son variables físicamente razonables para esas averías (transformador y rodamiento). Que la división principal sea la temperatura exterior es coherente con la limitación aceptada en la fase 4 (ventanas de avería simultáneas): el árbol puede estar usando la época del año.
- **MLflow** (lectura de `mlflow.db` con `sqlite3` y `?mode=ro`): experimento `deteccion_fallos_aerogeneradores` (id 1), 108 runs, todos `FINISHED`: 12 padres (uno por combinación) y 96 hijos (uno por ajuste), todos con `fase = 6` y `conjunto = validacion_cruzada`; 0 runs con `conjunto = test`; 1 modelo registrado (el de `arbol_d3_h5000`, en `mlartifacts/models/m-.../`); `mlartifacts/` ocupa 2.499 KB. Sin `input_example` ni `signature` (comprobado en el `MLmodel` de un almacén temporal). La reejecución del notebook no añadió runs (siguen 108).

**Pruebas de `tracking.py` en almacenes temporales** (datos sintéticos, fuera del proyecto, con el directorio de trabajo vacío; el directorio de trabajo quedó sin `mlruns`): nombre `pr_auc_p0_A->B` rechazado antes de crear runs; experimento "Default" rechazado; con la base de datos sin crear, `comprobar_sin_run_test` no falla ni la crea; con un run de test ya existente, un segundo registro se rechaza con `ValueError`; un run de test borrado (`delete_run`) se detecta (`ViewType.ALL`); un run que falla a medias queda `FAILED` y también se detecta; el modelo se carga en un proceso nuevo sin `src` en el `sys.path` (usa el código del artefacto).

## 8. Propuestas de cambio en la especificación

- **Tabla de `src/` (apartado 4):** añadir `modelos.py` (fases 6 y 7: modelos, métricas, elección de combinación y umbral, gráficas y lectura del árbol); aclarar que `tracking.py` importa de `modelos.py`; que `evaluation.py` (fase 8) reutilice las métricas de `modelos.py`.
- **Apartado 14:** `skops_trusted_types` debe incluir también `src.pipelines.PipelineProyecto` y `sklearn.tree._tree.Tree` (y los que pidan RF y boosting); `code_paths` se pasa como una copia limpia de `src/*.py`.
- **Fase 6:** documentar el umbral de referencia 0,5 de las métricas comparativas y la tolerancia de empate 0,01; la sección "Funciones de `src/`" ("Por definir") se rellena con las de `modelos.py`.
- **Fase 8:** si se quiere el modelo con su umbral, está en `models/baseline_arbol.joblib` y `models/baseline_arbol.json`; el umbral fue elegido sobre las probabilidades de validación de los ajustes (árboles distintos del final), así que conviene recordar que las probabilidades de hoja del modelo final no son las mismas.

## 9. Preguntas para el usuario

1. **Métricas de comparación de las 12 combinaciones.** ¿Vale comparar precisión, recall y F1 con un umbral común de 0,5 (la PR-AUC y la ROC-AUC no lo necesitan) y calcular el umbral solo para la elegida, o prefieres otra opción (por ejemplo, un umbral F1-máximo para cada una)? Con la opción actual, `f1` de los runs no se puede comparar entre la elegida con su umbral y las demás, por eso la elegida lleva `f1_umbral` aparte.
2. **El baseline apenas supera al azar con turbinas nuevas** (apartado 7: PR-AUC media 0,10 frente a 0,0675, ROC-AUC 0,57; en 2 de 8 ajustes, por debajo del azar), mientras que en el propio train llega a ROC-AUC 0,90-0,91. Las 12 combinaciones son indistinguibles entre sí. ¿Cómo quieres seguir antes de la fase 7? Opciones, sin que yo haya tomado ninguna: seguir con la fase 7 y ver si Random Forest y boosting mejoran; revisar antes qué pesa la temperatura exterior y el resto de variables de clima (la raíz del árbol); o estudiar por turbina y por tipo de avería (transformador y rodamiento), dado que cada ajuste entrena con solo una avería de cada tipo.
3. **Tipos de confianza de `skops`.** ¿Aceptas añadir `src.pipelines.PipelineProyecto` y `sklearn.tree._tree.Tree` a la lista de confianza (apartado 14)? Son necesarios para guardar el modelo en MLflow.
4. **Experimento "Default".** MLflow lo creó al crear la base de datos, con `artifact_location` en `notebooks/mlruns/0`. No se usa y no existe esa carpeta. ¿Se deja así? (No se puede borrar ni editar a mano `mlflow.db`; si algún día se usa por error, escribiría en `notebooks/mlruns`.)
5. **Modelo guardado con el umbral.** ¿Te vale `baseline_arbol.joblib` más `baseline_arbol.json`, o prefieres un solo archivo (por ejemplo un diccionario con pipeline y umbral)?

## Procesos abiertos

Al terminar, `Get-CimInstance Win32_Process` filtrado por `python` no devuelve ningún proceso. No se lanzó `mlflow ui` ni ningún servidor.
