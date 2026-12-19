# Informe: fase 07, revisor, ejecución 01

**Fecha:** 2026-11-29
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_06_baseline.md` (con la decisión 5), `docs/fases/fase_07_modelos.md` (con "Decisiones tomadas (usuario, 2026-11-29)"), `docs/informes/fase_07_modelador_01.md` y `docs/informes/fase_06_revisor_01.md`.

> Nota: el revisor no tiene herramientas de escritura. Este informe lo guardó la conversación principal a partir de su respuesta final, sin cambiar el contenido.

**Cómo lo comprobé:** escribí scripts propios de solo lectura en el scratchpad de la sesión y los ejecuté con `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe -I`. Leí `mlflow.db` con `sqlite3` y `?mode=ro`. Volví a entrenar desde cero, con estimadores de scikit-learn construidos a mano y no con `src.modelos`, la combinación elegida del RF (8 ajustes), la del HGB (8 ajustes, con procesos) y la ablación del RF con estado (8 ajustes). También reentrené los dos modelos finales. El umbral de F1 máximo lo calculé con una implementación propia, sin usar `precision_recall_curve`. No lancé `mlflow ui`, no cargué `test.parquet` y no creé nada en el proyecto. Al terminar no quedaba ningún proceso de Python abierto (`tasklist`).

---

## Resumen

**No hay nada bloqueante.** No encontré fugas. Las rejillas, los parámetros fijos, `early_stopping=False`, el orden de simplicidad, la elección con tolerancia 0,01, el umbral propio de cada modelo y la ablación cumplen la especificación. Todo lo que reproduje coincide con MLflow y con `models/`: diferencia 0 en las métricas y en el umbral, y como mucho 4,4e-16 en las probabilidades del RF. Los 108 runs de la fase 6 están intactos y hay 261 runs en total. Las cifras del informe cuadran. Los avisos son de precisión del informe y de los comentarios, y hay un riesgo de método (el umbral aplicado al modelo final) que conviene decidir antes de la fase 8.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1. El umbral elegido con los modelos de los ajustes se aplica al modelo final, y allí cambia mucho cuántas filas marca.** Es el aviso A2 de la fase 6, ahora en los tres modelos. Lo he reproducido:
- RF final con umbral 0,3463, sobre `train_validacion`: marca positivo el 50,2 % de las filas (recall 0,994, precisión 0,133). En la validación de los ajustes marcaba el 31,9 %.
- HGB final con umbral 0,0904: marca el 67,1 % (recall 1,0, precisión 0,101). En la validación marcaba el 38,2 %.

Parte de la diferencia se debe a que es en muestra. Aun así, indica que la escala de las probabilidades del modelo final, entrenado con el doble de turbinas, puede no ser la de los modelos de los ajustes. El procedimiento es el que fijan las decisiones 3 y 4, así que no es un incumplimiento. Pero el punto de trabajo que se medirá en el test no está validado. Lo tiene que decidir el usuario antes de abrir el test (es la pregunta 4 del modelador).

**A2. El HGB final no se entrena con el mismo procedimiento de cortes que los HGB evaluados.** Lo comprobé en `sklearn/ensemble/_hist_gradient_boosting/binning.py` (líneas 240 a 256). Con más de 200.000 filas, `_BinMapper` toma una submuestra con reemplazo, con probabilidades proporcionales a los pesos, y después calcula los cortes sin pesos. Con 200.000 filas o menos usa percentiles ponderados de todas las filas. Los train de los ajustes tienen entre 175.000 y 192.000 filas (cortes ponderados con todas las filas) y el final tiene 367.487 (submuestra). Esto confirma la hipótesis del modelador sobre los 44 s frente a 6 s, que él dejó sin verificar. El impacto es probablemente pequeño, pero conviene anotarlo como limitación. Una opción, si el usuario lo quiere, es fijar `max_bins`/`subsample` del binning. La especificación no lo cubre: es decisión del usuario.

**A3. El informe dice más de lo que compara el nuevo control de idempotencia.** El apartado 3.6 afirma que `comparar_con_registro` (`src/tracking.py`, líneas 305 a 356) compara "todas las métricas de los hijos y las medias y desviaciones de los padres". En el código no compara:
- `precision_umbral`, `recall_umbral` y `f1_umbral` de los hijos;
- `*_umbral_media` y `*_umbral_desv` del padre;
- los parámetros (hiperparámetros y fijos, por ejemplo `early_stopping`);
- la etiqueta `elegida`.

Si cambiara un parámetro fijo sin cambiar las métricas, no lo detectaría. Lo que sí cubre está bien. Si la elegida cambia, falla porque falta `umbral_decision`. Si cambia el número de runs, falla por el recuento. Y solo lee, no escribe. Hay que corregir la frase del informe o ampliar la comparación.

**A4. Comentarios desactualizados en `src/modelos.py`** (apartado 6 de las convenciones: los comentarios deben explicar bien qué hace el código):
- Línea 72-74, `TOLERANCIA_EMPATE`: dice "menos de esta cantidad" y "Elección del modelador". El código usa "0,01 o menos" (`>=`), y la tolerancia la ratificó el usuario (fase 6, decisión 5).
- Línea 68, `UMBRAL_REFERENCIA`: habla de "las 12 combinaciones", que es la cifra de la fase 6.
- Línea 76, `N_HILOS`: lo llama "hilos", pero el HGB lo usa como número de procesos.
- Los comentarios de la línea 128 y de la celda 24 del notebook dan la submuestra de más de 200.000 filas como un hecho. Lo es (ver A2), pero el informe la presenta como hipótesis: hay que unificarlo.

**A5. Interpretación de las importancias: es correcta en lo esencial, con dos matices.**
- Compara la impureza del RF **final** (entrenado con 6 turbinas) con la permutación de los RF de los **ajustes** (entrenados con 3). Son modelos distintos. La frase "el bosque final la usa más que ninguna otra y en turbinas nuevas no le sirve" mezcla los dos. Sería más limpio dar también la impureza media de los modelos de los ajustes.
- "Temperatura exterior, puesto 3 en el boosting" cuenta los grupos extra. Entre variables individuales es la 2.ª: por delante solo están `sensor_52_avg` y el grupo `clima`, que la contiene.

El resto de la lectura es prudente y correcta:
- en el RF, la caída media de permutación de `sensor_8_avg` es negativa (−0,0060), con caída positiva en solo 1 de 8 ajustes;
- la dispersión es del orden de las caídas;
- el informe no afirma que haya un atajo, y dice que las cifras no lo demuestran.

Las importancias se calculan solo con train y validación: el pipeline se ajusta con `idx_train` y se permuta sobre una muestra de `idx_val` ya transformada con el preprocesador de ese train (`src/modelos.py`, líneas 553 a 586). Reproduje la impureza del RF final: `sensor_8_avg` 0,1126, `reactive_power_11_avg` 0,0924, `sensor_0_avg` 0,0781, `sensor_53_avg` 0,0722, `sensor_50_avg` 0,0600, viento 0,0081.

## 3. Sugerencias

- **S1. Comparación emparejada entre modelos.** Las diferencias de PR-AUC ajuste a ajuste, calculadas desde MLflow, son:

  | Comparación | Media | Desviación | Ajustes a favor |
  |---|---|---|---|
  | RF − baseline | 0,0177 | 0,0318 | 6 de 8 |
  | HGB − baseline | 0,0090 | 0,0392 | 6 de 8 |
  | RF − HGB | 0,0087 | 0,0347 | 5 de 8 |

  Confirman la conclusión del informe (es una tendencia, no una diferencia demostrada). Comparar ajuste a ajuste es más adecuado que comparar con la desviación de cada modelo por separado, y convendría añadirlo a la tabla comparativa.
- **S2.** El grupo `temperatura_exterior` es la misma columna que `sensor_8_avg`, así que se mide dos veces con permutaciones distintas (−0,0057 y −0,0060 en el RF). Es redundante: basta con uno, o conviene explicarlo.
- **S3.** La fase 7 avisa de que "un modelo puede ser bueno en transformador y flojo en rodamiento". Ese desglose por tipo de avería o por turbina no se ha hecho. Va con la pregunta 6 del modelador.
- **S4.** En el modelo HGB guardado, `_use_validation_data` vale `True`. No tiene efecto: en scikit-learn 1.9 (`gradient_boosting.py`, líneas 539 a 585) la separación de validación solo se hace si `do_early_stopping_` es verdadero, y el modelo guardado tiene `do_early_stopping_ = False` y `n_iter_ = 100`. Lo anoto para que no confunda a quien lo inspeccione.
- **S5.** La tabla de particiones del informe dice "prevalencia 0,0675 en ambas". El notebook da 0,0674 y 0,0675: es solo redondeo.

## 4. Verificado sin problemas

- **El test no se toca.**
  - Ni el notebook ni `src/modelos.py` / `src/tracking.py` cargan `test.parquet`. Se buscó `test.parquet`, `ARCHIVO_TEST` y `separar_test` en el código del notebook: no aparecen.
  - `test.parquet` tiene fecha de modificación 2026-11-23 18:59:32.
  - En MLflow hay 0 runs con `conjunto` distinto de `validacion_cruzada`, y 0 métricas o parámetros con "test" en el nombre.
- **`Data/raw/` no se ha escrito:** `find Data/raw -newermt 2026-11-27` no devuelve nada.
- **Datos:**
  - `train_validacion`: 367.487 filas, 24.772 positivos, turbinas 2, 5, 7, 11, 12 y 13, 0 duplicados por (`asset_id`, `time_stamp`).
  - X tiene 63 columnas (64 con estado), sin `asset_id` ni identificadores.
  - Los 8 ajustes no comparten turbinas, no incluyen turbinas de test (0, 6, 14) y cada uno cubre todas las filas. Las particiones 2 y 3 separan las turbinas 12 y 13.
  - Prevalencias de la validación: de 0,0601 a 0,0754.
- **Sin fugas en el ajuste:** el validador, la imputación y el escalado van dentro del pipeline, que se ajusta solo con `idx_train` de cada ajuste (`predecir_ajuste`). La elección y el umbral usan solo las probabilidades de validación.
- **Rejillas, fijos y orden de simplicidad** (constantes, celda 22 del notebook, parámetros de MLflow y los modelos guardados):
  - RF: {100, 300} × {5, 10} × {1.000, 5.000}, con `max_features="sqrt"`, `class_weight="balanced_subsample"`, `random_state=42`, `n_jobs=16` y `oob_score=False`.
  - HGB: {0,05; 0,1} × {100, 300} × {3, 5}, con `min_samples_leaf=1000`, `class_weight="balanced"`, `early_stopping=False` y `random_state=42`. `n_iter_` vale 100 en los 8 ajustes y en el final.
  - `class_weight` existe en el HGB de scikit-learn 1.9.0.
  - Los órdenes son los de la especificación. Probé el desempate con un caso límite: elige la más simple aunque tenga menor PR-AUC dentro de la tolerancia.
- **Elección reproducida desde MLflow:**
  - Medias de los hijos frente a `pr_auc_media` del padre: diferencia ≤ 1,4e-17.
  - RF: las 8 combinaciones quedan empatadas (la peor está a 0,0025 de la frontera) y la elegida es `rf_n100_d5_h5000`.
  - HGB: empatadas `hgb_lr0.05_i100_d3`, `hgb_lr0.1_i100_d3` y `hgb_lr0.05_i100_d5`; la elegida es `hgb_lr0.05_i100_d3`. La mejor no empatada queda a 0,0036 de la frontera, así que la elección no depende del redondeo.
  - La etiqueta `elegida = si` está solo en esas dos combinaciones, más `arbol_d3_h5000` de la fase 6.
- **Reentrenamiento independiente de las elegidas** (métricas por ajuste frente a los hijos de MLflow: diferencia 0,0):
  - RF: PR-AUC media 0,1195. Umbral 0,34632343500969365, idéntico al de MLflow y al del `.json`. Con ese umbral, precisión 0,1128, recall 0,5345 y F1 0,1863; matriz 954.279 / 416.581 / 46.121 / 52.967.
  - HGB: PR-AUC media 0,1108. Umbral 0,0904376372501386, idéntico. Precisión 0,0910, recall 0,5155 y F1 0,1547; matriz 860.810 / 510.050 / 48.007 / 51.081.
  - En ambos el máximo de F1 es único (sin empates).
- **Ablación:**
  - Se construye con `construir_pipeline(con_estado=True)` dentro de `evaluar_combinacion`/`construir_pipeline_modelo`. No hay `set_params` en `src/` ni en la fase 7 del notebook; la única aparición, en la celda 11, es la prueba de la fase 5 que comprueba que falla.
  - Reproducida: PR-AUC media 0,1178, umbral 0,3126392714837774 (diferencia de 5,6e-17 con MLflow), matriz 910.922 / 459.938 / 42.207 / 56.881.
  - En MLflow: `modelo = random_forest_con_estado`, `con_estado = True`, `elegida = no`, sin modelo registrado.
  - Positivos por código de estado: 23.331/336.034, 892/16.111, 76/1.555 y 473/13.787, igual que en el informe.
- **Modelos finales:**
  - `models/*.joblib` son `PipelineProyecto` con 63 variables.
  - Reentrenados desde cero: diferencia 4,4e-16 (RF) y 0 (HGB).
  - Los `.json` son iguales a `modelo/metadatos.json` de MLflow.
  - Los `model.skops` de MLflow (árbol, RF y HGB) dan las mismas probabilidades que los `.joblib` en las 367.487 filas: 0, 4,4e-16 y 0. No piden ningún tipo fuera de `TIPOS_DE_CONFIANZA`.
  - El único tipo añadido, `TreePredictor`, es de scikit-learn.
  - Los `MLmodel` no llevan `signature` ni `input_example`.
  - El código guardado con el RF y el HGB es idéntico a `src/` actual.
- **MLflow:**
  - 261 runs, todos `FINISHED` y activos, en el experimento `deteccion_fallos_aerogeneradores`.
  - Por fase y modelo: fase 6 / `arbol_decision` 108 (12 padres); fase 7 / `random_forest` 72 (8 padres), `hist_gradient_boosting` 72 (8 padres) y `random_forest_con_estado` 9 (1 padre). Cada configuración tiene 8 hijos.
  - Los 17 padres de la fase 7 tienen las 3 gráficas y `asignacion_turbinas.json`.
  - 3 `logged_models`.
- **Fase 6 intacta:**
  - Todos sus runs empiezan y terminan el 2026-11-28 entre 22:04:22 y 22:06:32, y su última métrica es de las 22:06:26.
  - `umbral_decision` sigue siendo 0,3669229780997418, igual que `baseline_arbol.json`.
  - No hay historial de métricas duplicado (0 pares run–métrica con más de un valor).
- **El control de idempotencia no ha modificado nada:**
  - Todos los runs de la fase 7 se crearon entre las 21:30:36 y las 21:32:19 (primera ejecución).
  - La segunda ejecución (los `models/` son de las 22:11) no añadió runs; el notebook imprime "ya estaba registrado y coincide".
  - `comparar_con_registro` solo lee.
- **Cifras del informe** (tabla comparativa, PR-AUC por ajuste, particiones, ablación, importancias, falsas alarmas por acierto 9,3 / 7,9 / 10,0, suma de las matrices 1.469.948 = 4 × 367.487, "el RF supera al baseline en 6 de 8"): todas cuadran con el notebook, con MLflow y con mi reproducción.
- **Notebook:** 31 celdas (22 de código), ejecución 1 a 22 sin errores, 9 imágenes, `language_info.version` 3.14.7.
- **Informe:** sigue la plantilla y cuenta los problemas, los intentos fallidos y los restos que quedan fuera del proyecto.

## 5. No pude verificar

- **No reentrené las 14 combinaciones no elegidas.** Verifiqué su coherencia interna (hijos frente a padre) y que la elección es correcta a partir de sus métricas registradas, pero no que esas métricas salgan de reentrenarlas.
- **No reproduje las importancias por permutación** (cerca de 10 minutos más). Revisé el código y comprobé que son coherentes con el notebook. Tampoco comprobé que ninguna división de los 100 árboles use el estado en `p0_A->B`.
- **No cargué los modelos con `mlflow.sklearn.load_model`**, solo con `skops.io.load`.
- **Que la fase 6 está intacta lo deduzco de las marcas de tiempo, del recuento y del umbral.** Las etiquetas y los parámetros de SQLite no tienen marca de tiempo, así que no puedo descartar del todo una edición sin cambio de recuento. Nada en el código lo haría.
- **No comprobé las gráficas** (los PNG) a simple vista.
- **No vi la carpeta temporal** que el modelador dice haber dejado en `%TEMP%`.

## Decisiones para el usuario

1. **Umbral del modelo final (A1):** se acepta aplicar al modelo reentrenado el umbral elegido con los modelos de los ajustes (marca el 50 % en el RF y el 67 % en el HGB, en muestra), o se cambia el procedimiento antes de la fase 8.
2. **Cortes del HGB final distintos de los de la validación (A2):** se anota como limitación o se fija el binning.
3. **Qué modelos pasan a la fase 8.** La diferencia ajuste a ajuste RF − HGB es 0,0087 ± 0,0347 y RF − baseline 0,0177 ± 0,0318 (S1).
4. **Ampliar la rejilla del boosting.** La elegida está en el extremo más simple (es la pregunta 1 del modelador). Hay que decidirlo antes de abrir el test.
5. **Ablación también con el HGB.** El RF y el HGB están dentro de la tolerancia de 0,01 entre sí (pregunta 2 del modelador).
6. **Ablación del clima y análisis por tipo de avería o turbina** (preguntas 3 y 6 del modelador; S3).
7. **Propuestas de especificación del modelador:** añadir `TreePredictor` al apartado 14, rellenar "Funciones de `src/`" y anotar la idempotencia. Para esto último, que use la descripción corregida según A3.
8. **Correcciones menores para el `modelador`:** los comentarios de A4 y la frase del informe de A3.
