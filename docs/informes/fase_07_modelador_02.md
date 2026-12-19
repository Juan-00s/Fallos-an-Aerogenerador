# Informe: fase 07, modelador, ejecución 02

**Fecha:** 2026-12-02
**Especificaciones leídas:** `CLAUDE.md`; `docs/especificaciones.md`; `docs/fases/fase_07_modelos.md` (con "Decisiones tomadas (usuario, 2026-12-01)", puntos 1 a 7); `docs/informes/fase_07_modelador_01.md` y `docs/informes/fase_07_revisor_01.md` (como contexto).

## 1. Objetivo y alcance

Retomar la ejecución interrumpida el 2026-12-01 y aplicar las decisiones de ese día: rejilla ampliada del boosting y elección entre las dos rejillas, ablación de `status_type_id` con el boosting, ablación del clima en el Random Forest (RF) y en el boosting, correcciones menores A3/A4, y comprobar que `models/` coincide con MLflow.

**No se cargó ni miró `test.parquet`** (fecha de modificación sin cambio: 2026-11-23 18:59:32). En MLflow hay 0 runs con `conjunto` distinto de `validacion_cruzada` y 0 métricas o parámetros con "test" en el nombre (`sqlite3` en modo `ro`). No se escribió en `Data/raw/`. No se lanzó `mlflow ui` (los servidores que hay en marcha son del usuario).

**Lo que NO se hizo:** no se reejecutó el notebook entero (decisión pendiente del usuario; un intento de hacerlo fue denegado por el sistema de permisos y no se sorteó). **Falta ejecutar `notebooks/03_modelos.ipynb` entero**: sus celdas 0 a 31 siguen sin salidas (la ejecución interrumpida las había borrado) y solo las celdas 32 a 38 tienen salidas (copiadas de una ejecución de esas celdas, ver apartado 2).

## 2. Qué hice

**Revisión del estado a medias**
- `src/modelos.py` y `src/tracking.py` ya traían lo de las decisiones de 2026-12-01: `REJILLA_HGB_AMPLIADA`, `COLUMNAS_CLIMA`, argumento `excluir` (quita columnas tras el preprocesador, dentro del pipeline), `comparar_ablacion`, `comparar_emparejado`, `marcar_no_elegida`, `registrar_rejilla` con `nombre_elegida=None` y `marcar_elegida`, y la docstring corregida de `comparar_con_registro` (A3: dice qué compara y qué no). Los comentarios del aviso A4 (`TOLERANCIA_EMPATE`, `UMBRAL_REFERENCIA`, `N_HILOS`, submuestra de más de 200.000 filas) están corregidos. No encontré errores en ese código.
- `notebooks/03_modelos.ipynb`: ya estaban escritas las celdas 31 a 39. La celda 39 era un texto provisional ("pendiente de escribir"); la sustituí por la lectura real.

**Cambios míos**
- `src/modelos.py`: `probas_o_calcular(nombre, calcular, carpeta)` (lee o calcula y guarda en `.npz` las probabilidades de validación; rechaza escribir bajo una ruta con `raw`) y argumento `cache` en `ejecutar_rejilla`.
- Caché: `Data/processed/fase7_probas/` (15 combinaciones del boosting, 72 MB en total; más las ablaciones). Solo probabilidades de validación derivadas de `train_validacion`.
- Notebook, celdas 23, 24, 27, 32, 35 y 36: usan la caché. Las edité con `nbformat` (API de notebooks), no con la herramienta de notebooks, porque `Read` rechaza este archivo por tamaño (más de 25.000 tokens) y `NotebookEdit` exige leerlo antes. Copia previa en el scratchpad de la sesión.
- Para no reejecutar el notebook entero, ejecuté un notebook temporal (fuera del proyecto) con las celdas necesarias (preparación, rejilla del baseline, RF y boosting leídos de caché o calculados, y las celdas 32 a 38) y copié las salidas de las celdas 32 a 38 al notebook real. La rejilla del RF (8 combinaciones) se recalculó en esa ejecución (no estaba en caché).
- Antes de sustituir el boosting guardé copia de los actuales en `models/anterior_hgb_lr0.05_i100_d3/` (`.joblib` y `.json`).

## 3. Decisiones y por qué

- Se aplicaron las decisiones del usuario tal cual (misma metodología: 8 ajustes, PR-AUC media, tolerancia 0,01, orden de simplicidad, umbral propio de F1 máximo, `error_score` equivalente: un fallo en cualquier ajuste se propaga).
- La ablación del clima quita las columnas después del preprocesador: imputar y escalar es columna a columna, así que las 57 restantes son idénticas a las del pipeline normal. Comprobado: el modelo ve 57 columnas, son las 63 menos las 6 y los valores coinciden (`True`).
- La ablación del estado con el boosting usa `construir_pipeline(con_estado=True)` (dentro de `evaluar_combinacion`), nunca `set_params`.
- Registro en MLflow de las ablaciones: `elegida = no`, con umbral propio, sin modelo guardado. La ablación del clima lleva el parámetro `variables_excluidas`.

## 4. Problemas

- **Reejecución del notebook entero:** el sistema denegó el comando (iba contra la indicación de no reejecutarlo). No lo sorteé. El notebook queda sin salidas en las celdas 0 a 31.
- **Nombres de la caché:** mi primer script (`parteA`) guardó los archivos con un prefijo repetido (`hist_gradient_boosting_hgb_hgb_...`); los renombré a los que usa `ejecutar_rejilla(cache=...)` (`hist_gradient_boosting_hgb_...`). La segunda ejecución los leyó con "lista en 0 s".
- **`Read` del notebook** supera el límite de lectura aun con `offset`/`limit` y `allow_large`; de ahí el uso de `nbformat`.
- **Error de cierre en la ejecución del notebook temporal:** al terminar, loky imprimió un `KeyError` en `resource_tracker` (limpieza de carpetas temporales de `joblib`); la ejecución terminó y escribió el notebook (todas las celdas ejecutadas, sin error de celda). No afecta a resultados.
- **Mi primer script de construcción del notebook temporal falló** por un escape de ruta de Windows en la cadena; lo corregí (con barras `/`) y se repitió.
- **Importancia por permutación (celda 28) y registro de la celda 29** siguen siendo los de la primera ejecución (con el boosting antiguo `hgb_lr0.05_i100_d3`); no se han recalculado. La importancia del estado con el boosting nuevo sí se calculó (celda 35).

## 5. Desviaciones respecto a la especificación

- Edición del notebook con `nbformat` y no con la herramienta de notebooks (motivo: apartado 4).
- Notebook temporal para ejecutar solo las celdas nuevas; las salidas de las celdas 32 a 38 se copiaron al notebook real. Mismo código fuente (comprobado con `assert` de igualdad de texto celda a celda).
- Nueva carpeta `Data/processed/fase7_probas/` y nueva carpeta `models/anterior_hgb_lr0.05_i100_d3/` (copia de seguridad pedida). Ninguna está en la lista de la especificación.

## 6. Qué no pude comprobar

- Que el notebook entero se ejecute de principio a fin con los cambios de hoy (celdas 23, 24, 27, 32, 35 y 36 con caché): solo se ejecutaron las celdas de este apartado en el notebook temporal. Al ejecutarlo entero, la celda 26 guardará primero el boosting antiguo y la celda 34 lo sustituirá por el nuevo, y la celda 29 recomparará lo registrado; no lo he probado.
- No reproduje las 7 combinaciones nuevas con una implementación independiente (el revisor sí lo hizo para las elegidas de la primera ejecución).
- Que el boosting final con 367.487 filas use cortes distintos (submuestra) a los de los ajustes: lo comprobó el revisor en el código de scikit-learn; no lo medí.
- No miré las gráficas a simple vista; no cargué los modelos con `mlflow.sklearn.load_model` (solo `skops.io.load`).

## 7. Cifras clave

### 7.1 Verificación de `models/` frente a MLflow (antes de cambiar nada)

Comprobado con `skops.io.load` de los modelos registrados y con reentrenamiento de las elegidas (8 ajustes cada una):

| Modelo | Misma combinación e hiperparámetros (JSON, run, estimador) | Dif. máx. de probabilidad MLflow vs `models/` en 367.487 filas | Dif. de métricas por ajuste al reentrenar vs hijos de MLflow |
|---|---|---|---|
| Baseline `arbol_d3_h5000` | Sí | 0 | 0 |
| RF `rf_n100_d5_h5000` | Sí | 4,4e-16 (árboles idénticos nodo a nodo) | 0 |
| Boosting `hgb_lr0.05_i100_d3` (entonces) | Sí | 0 | 0 |

- `baseline_arbol.json` y el boosting: idénticos al `modelo/metadatos.json` de MLflow.
- **Diferencia de bytes del `random_forest.json` (726 frente a 727):** el único campo distinto es `umbral_decision`: 0,3463234350096937 en `models/` y 0,34632343500969365 en MLflow. Difieren exactamente 1 ulp (5,55e-17). El RF suma las probabilidades de sus árboles en paralelo y el orden de la suma cambia la última cifra, así que cada reejecución puede dar un umbral distinto en 1 ulp (mi reentrenamiento de verificación dio 0,34632343500969365, igual que MLflow). Ninguna fila cambia de clase con uno u otro. `models/random_forest.json` no se ha tocado hoy.
- **Conclusión: son equivalentes.** Ninguna discrepancia más.

### 7.2 Rejilla ampliada y elección (15 combinaciones, 8 ajustes; PR-AUC media, desviación)

Mejor y elegida: **`hgb_lr0.02_i50_d2`: 0,1155 (0,0442)**, umbral propio 0,4108 (F1 conjunto 0,1786). Empatadas a 0,01 o menos (8): `lr0.02_i50_d2`, `lr0.05_i50_d2` (0,1102), `lr0.02_i50_d3` (0,1073), `lr0.05_i50_d3` (0,1132), `lr0.02_i100_d2` (0,1099), `lr0.05_i100_d2` (0,1100), `lr0.02_i100_d3` (0,1144) y la antigua `lr0.05_i100_d3` (0,1108). Las 7 originales restantes van de 0,0874 a 0,1051. La elegida es la misma con tolerancia 0; 0,005; 0,01; 0,02 y 0,05. **Cambió la elegida** (antes `hgb_lr0.05_i100_d3`).

**Está otra vez en el borde de la rejilla:** `learning_rate` 0,02, `max_iter` 50 y `max_depth` 2 son los mínimos de la rejilla ampliada.

Comparación actualizada (umbral propio de cada modelo, ajustes juntos; matriz VN / FP / FN / VP):

| | Baseline | RF | Boosting nuevo |
|---|---|---|---|
| PR-AUC media (desv.) | 0,1018 (0,0338) | 0,1195 (0,0229) | 0,1155 (0,0442) |
| ROC-AUC media (desv.) | 0,5729 (0,0972) | 0,6683 (0,0390) | 0,6418 (0,0390) |
| Umbral | 0,3669 | 0,3463 | 0,4108 |
| Precisión / recall / F1 (conjunta) | 0,0967 / 0,4391 / 0,1585 | 0,1128 / 0,5345 / 0,1863 | 0,1058 / 0,5722 / 0,1786 |
| F1 medio entre ajustes (desv.) | 0,1491 (0,0527) | 0,1830 (0,0231) | 0,1887 (0,0492) |
| Matriz | 964.345 / 406.515 / 55.578 / 43.510 | 954.279 / 416.581 / 46.121 / 52.967 | 891.726 / 479.134 / 42.393 / 56.695 |

PR-AUC por ajuste (baseline / RF / boosting nuevo; prevalencia): `p0_A->B` 0,0665 / 0,1262 / 0,1030 (0,0727); `p0_B->A` 0,1408 / 0,1349 / 0,1066 (0,0623); `p1_A->B` 0,0642 / 0,1283 / 0,1022 (0,0684); `p1_B->A` 0,1233 / 0,1260 / 0,1210 (0,0663); `p2_A->B` 0,1336 / 0,1557 / 0,2170 (0,0754); `p2_B->A` 0,0718 / 0,0869 / 0,0748 (0,0601); `p3_A->B` 0,1333 / 0,1027 / 0,1199 (0,0709); `p3_B->A` 0,0810 / 0,0949 / 0,0800 (0,0638). El boosting nuevo queda por encima de la prevalencia en los 8.

Diferencias emparejadas de PR-AUC (media, desv., ajustes a favor; particiones 0 y 1 / 2 y 3):

| Comparación | Media | Desv. | A favor | 0 y 1 | 2 y 3 |
|---|---|---|---|---|---|
| RF - baseline | 0,0177 | 0,0318 | 6 de 8 | 0,0302 | 0,0051 |
| Boosting nuevo - baseline | 0,0138 | 0,0370 | 4 de 8 | 0,0095 | 0,0180 |
| RF - boosting nuevo | 0,0039 | 0,0301 | 6 de 8 | 0,0207 | -0,0129 |
| Boosting nuevo - boosting antiguo | 0,0048 | 0,0395 | 6 de 8 | -0,0189 | 0,0285 |

PR-AUC media por particiones (0 y 1 / 2 y 3): baseline 0,0987 / 0,1049; RF 0,1289 / 0,1100; boosting nuevo 0,1082 / 0,1229 (el antiguo era 0,1271 / 0,0944). El boosting nuevo ya no baja en las particiones 2 y 3, pero la media de las 2 y 3 depende mucho de `p2_A->B` (0,217). Ninguna diferencia entre modelos supera su desviación entre ajustes: tendencia, no diferencia demostrada.

### 7.3 Ablación de `status_type_id` con el boosting (`hgb_lr0.02_i50_d2`, sin estado / con estado)

PR-AUC media 0,1155 / 0,1155 (desv. 0,0442 / 0,0442); umbral 0,4108 / 0,4108; matriz idéntica (891.726 / 479.134 / 42.393 / 56.695). **Las probabilidades son idénticas** (diferencia máxima 0,0 en los 8 ajustes, comprobado sobre los `.npz`). Diferencia por ajuste (con - sin): 0,0 en los 8; por particiones 0,0 y 0,0; a favor del estado 0 de 8. Importancia por permutación del estado: caída 0,0 en los 8 ajustes (puesto 53 de 67 grupos). Con 50 árboles de profundidad 2 el modelo no usa el estado. Las variables con más caída en esa variante: `reactive_power_11_avg` 0,0240, `sensor_52_avg` 0,0167, `temperatura_exterior` 0,0084 (5 de 8 ajustes con caída positiva), `sensor_0_avg` 0,0054. Misma conclusión que con el RF: no se ve ningún atajo por el estado.

### 7.4 Ablación del clima (informativa; sin `sensor_8_avg` ni los 5 sensores de viento; mismos 8 ajustes; umbral propio)

Resumen (con clima / sin clima):

| | RF `rf_n100_d5_h5000` | Boosting `hgb_lr0.02_i50_d2` |
|---|---|---|
| PR-AUC media (desv.) | 0,1195 (0,0229) / 0,1235 (0,0284) | 0,1155 (0,0442) / 0,1219 (0,0443) |
| ROC-AUC media | 0,6683 / 0,6732 | 0,6418 / 0,6411 |
| Umbral | 0,3463 / 0,4534 | 0,4108 / 0,4604 |
| Precisión (conjunta) | 0,1128 / 0,1261 | 0,1058 / 0,1107 |
| Recall (conjunta) | 0,5345 / 0,3877 | 0,5722 / 0,4833 |
| F1 (conjunta) | 0,1863 / 0,1903 | 0,1786 / 0,1801 |
| Matriz VN / FP / FN / VP | 954.279 / 416.581 / 46.121 / 52.967 → 1.104.588 / 266.272 / 60.671 / 38.417 | 891.726 / 479.134 / 42.393 / 56.695 → 986.019 / 384.841 / 51.196 / 47.892 |
| Diferencia de PR-AUC (sin - con): media, desv., ajustes a favor | +0,0041, 0,0082, 5 de 8 | +0,0063, 0,0104, 5 de 8 |
| Por particiones 0 y 1 / 2 y 3 (PR-AUC media con → sin) | 0,1289 → 0,1364 / 0,1100 → 0,1107 | 0,1082 → 0,1213 / 0,1229 → 0,1224 |

Diferencia de PR-AUC por ajuste (sin clima - con clima), RF: `p0_A->B` +0,0046; `p0_B->A` +0,0172; `p1_A->B` -0,0053; `p1_B->A` +0,0136; `p2_A->B` +0,0069; `p2_B->A` -0,0050; `p3_A->B` +0,0017; `p3_B->A` -0,0011.
Boosting: `p0_A->B` +0,0115; `p0_B->A` +0,0285; `p1_A->B` +0,0015; `p1_B->A` +0,0110; `p2_A->B` 0,0000; `p2_B->A` -0,0010; `p3_A->B` -0,0019; `p3_B->A` +0,0009.

Lectura prudente: quitar el clima **no empeora** la PR-AUC (sube 0,004 en el RF y 0,006 en el boosting), pero las subidas son menores que su desviación entre ajustes y se concentran en las particiones 0 y 1 (donde las dos turbinas de ventanas simultáneas no están en bloques distintos); en las 2 y 3 la diferencia es casi 0. Coherente con que el clima sea un atajo parcial, pero no lo demuestra. En lo práctico, sin clima el umbral de F1 máximo sube, el recall baja (RF 0,535 a 0,388; boosting 0,572 a 0,483) y la precisión sube algo (RF 0,113 a 0,126; boosting 0,106 a 0,111): menos falsas alarmas y menos fallos detectados.

### 7.5 MLflow y `models/` después de los cambios

- MLflow (`sqlite3`, `mode=ro`): 351 runs, todos `FINISHED` (261 + 90). Fase 6 `arbol_decision` 108 (sin cambios). Fase 7: `random_forest` 72; `hist_gradient_boosting` 135 (72 + 63 de las 7 combinaciones nuevas, 9 runs cada una); `random_forest_con_estado` 9; `hist_gradient_boosting_con_estado` 9; `random_forest_sin_clima` 9; `hist_gradient_boosting_sin_clima` 9. 0 runs de test. 4 modelos registrados (árbol, RF, boosting antiguo y boosting nuevo).
- Padres con `elegida = si`: `hgb_lr0.02_i50_d2`, `rf_n100_d5_h5000`, `arbol_d3_h5000`. `hgb_lr0.05_i100_d3` pasa a `elegida = no` en su padre y sus 8 hijos (9 runs; solo cambió la etiqueta; el padre lleva `sustituida_por = hgb_lr0.02_i50_d2`; su modelo sigue registrado en su run).
- Las ablaciones llevan `elegida = no`, umbral propio y sin modelo guardado.
- **`models/hist_gradient_boosting.*` sustituido (15:42):** ahora es `hgb_lr0.02_i50_d2` (`learning_rate` 0,02, `max_iter` 50, `max_depth` 2, `class_weight="balanced"`, `early_stopping=False`, `n_iter_` 50), umbral 0,4107573045119275 (el mismo que el del run de MLflow), entrenado con las 367.487 filas de `train_validacion`; 0,16 MB. El `.json` (con `sustituye_a: hgb_lr0.05_i100_d3`) es idéntico al `modelo/metadatos.json` de MLflow; el modelo `skops` de MLflow y el `.joblib` dan las mismas probabilidades (diferencia máxima 0,0 en las 367.487 filas). Copia del anterior en `models/anterior_hgb_lr0.05_i100_d3/`.
- `models/baseline_arbol.*` y `models/random_forest.*` no se tocaron hoy.
- Registro de las 7 combinaciones nuevas: el padre de la nueva elegida lleva modelo, umbral y metadatos; las otras 6, solo métricas.

### 7.6 Limitaciones anotadas (decisión 4 del usuario; sin cambiar el procedimiento)

- **Umbral:** se elige con los modelos de los ajustes (3 turbinas de entrenamiento) y se aplica al modelo final (6 turbinas). En muestra, con su umbral, el baseline marca positivo el 48,6 % de las filas de `train_validacion` (30,6 % en la validación), el RF el 50,2 % (31,9 %) y el boosting nuevo el 54,7 % (36,5 %); recall en muestra 0,964, 0,994 y 0,960. Es un valor en muestra, solo informativo; el punto de trabajo en turbinas nuevas no está validado.
- **Cortes del boosting final:** con más de 200.000 filas `_BinMapper` toma una submuestra con reemplazo para calcular los cortes; los ajustes (175.000 a 192.000 filas) usan percentiles de todas las filas. Es una diferencia entre los modelos de los ajustes y el final (comprobada por el revisor en `binning.py`). El impacto es probablemente pequeño, no medido.
- **Las ventanas de avería simultáneas** (fase 4) siguen sin resolverse; ver la ablación del clima.

## 8. Propuestas de cambio en la especificación

- Las de la ejecución 01 siguen vigentes (añadir `TreePredictor` a los tipos de confianza; rellenar "Funciones de `src/`"; anotar la idempotencia con la descripción corregida por A3).
- Añadir a la tabla de `src/` y al apartado 4 la carpeta `Data/processed/fase7_probas/` (caché de probabilidades de validación) y `models/anterior_*/` si se quiere conservar copias, o indicar que no se permiten.
- Anotar en la fase 7 que `HistGradientBoostingClassifier` con `class_weight="balanced"` tarda unos 100 a 130 s por combinación (8 ajustes con 8 procesos) en esta máquina.

## 9. Preguntas para el usuario

1. **Qué variante va al test tras la ablación del clima.** Tres modelos (baseline, RF y boosting) pasan a la fase 8 según la decisión 5, salvo cambio. La ablación sugiere que quitar el clima no empeora (PR-AUC +0,004 en el RF y +0,006 en el boosting, 5 de 8 ajustes a favor, ambas menores que la desviación) y baja las falsas alarmas a costa del recall. Opciones: (a) mantener los modelos con clima (los de `models/`), (b) pasar al test también las variantes sin clima, (c) sustituirlos por las variantes sin clima. Mi recomendación: (a), con la ablación como análisis informativo, porque la mejora no es distinguible del ruido y las variantes sin clima no están guardadas en `models/` (habría que entrenarlas y guardarlas; no lo he hecho por ser informativas).
2. **La elegida del boosting vuelve a estar en el borde de la rejilla** (`learning_rate` 0,02, `max_iter` 50 y `max_depth` 2, los mínimos de la rejilla ampliada). La especificación no cubre ampliarla otra vez y no lo he hecho. ¿Se acepta tal cual, o se amplía de nuevo antes del test? (Las PR-AUC de las 8 empatadas son muy parecidas, entre 0,1073 y 0,1155, por lo que es probable que haya poco que ganar.)
3. **Reejecución del notebook entero** (unos 50 minutos con la caché llena en parte): sin ella, las celdas 0 a 31 siguen sin salidas. ¿La haces tú o la autorizas? Antes, conviene que decidas la pregunta 4.
4. **Importancia por permutación** (celda 28) de la primera ejecución: sigue calculada con el boosting antiguo. ¿Se recalcula con el nuevo al ejecutar el notebook?
5. **Caché `Data/processed/fase7_probas/` y copia `models/anterior_hgb_lr0.05_i100_d3/`:** ¿se conservan o se borran después de la revisión?
6. **Diferencias de 1 ulp en el umbral del RF entre reejecuciones:** si se reejecuta el notebook entero, `models/random_forest.json` puede cambiar en la última cifra del umbral respecto a MLflow. ¿Se acepta, o se fija el JSON al del run de MLflow?

## 10. Decisiones del usuario (2026-12-02) y ejecución final

**Decisiones**
1. Van al test los modelos con clima (los de `models/`). Las ablaciones del clima y del estado son informativas; no se entrenan ni guardan variantes sin clima.
2. Se acepta la elegida `hgb_lr0.02_i50_d2`, sin ampliar la rejilla.
3. Se autoriza ejecutar `notebooks/03_modelos.ipynb` entero, con la importancia por permutación (celda 28) recalculada con el boosting nuevo.
4. La caché `Data/processed/fase7_probas/` y `models/anterior_hgb_lr0.05_i100_d3/` se conservan hasta que pase el revisor.
5. Se acepta que el umbral del RF en `models/random_forest.json` difiera 1 ulp del de MLflow; no se fija.

**Revisión de coherencia e idempotencia de la ejecución completa (leyendo el código de las celdas; no ejecutado)**
- **Celda 28 (cambiada hoy):** usaba `elegidos` con el boosting antiguo. Ahora, antes de las importancias, obtiene con la caché el boosting elegido entre las 15 combinaciones (`ele_hgb_final`, `hgb_lr0.02_i50_d2`) y lo pone en `elegidos["hist_gradient_boosting"]`. La importancia del RF y la elección del "mejor modelo" para la ablación del estado (celda 27, RF 0,1195 frente a 0,1155) no cambian. Copia del notebook anterior en el scratchpad (`03_modelos_antes_celda28.ipynb`).
- **Celda 26:** guarda en `models/` el boosting antiguo (de la primera rejilla) y la **celda 34** lo sustituye por el nuevo (`cambia_hgb` es True). Al final de la ejecución completa `models/hist_gradient_boosting.*` es `hgb_lr0.02_i50_d2`. Además reescribe `random_forest.*` (umbral posiblemente 1 ulp distinto; aceptado en la decisión 5) y `baseline_arbol.*` (idéntico, el árbol es determinista).
- **MLflow:** las celdas 19, 29, 34 y 37 llaman a `registrar_rejilla`, que si ya hay los runs esperados los compara con los resultados actuales (tolerancia 1e-9) y no registra; las ya registradas pasan esa comparación (se probó en la ejecución previa de las celdas 32 a 38 y en la primera ejecución). `marcar_no_elegida` solo repone etiquetas (idempotente). Se espera que sigan siendo **351 runs** (fase 6: 108; fase 7: 243). No hace falta registrar la importancia nueva (la importancia no se registra en MLflow, solo se muestra en el notebook).
- **Celda 30** (lectura de la primera ejecución) cita la importancia del boosting antiguo (temperatura exterior, 3.ª variable, caída 0,019). Tras recalcular, esa frase quedará desactualizada y hay que revisarla con las cifras nuevas de la celda 28.

**Resultado: la ejecución completa NO se ha hecho.** El sistema de permisos denegó otra vez el lanzamiento de `nbconvert` sobre `notebooks/03_modelos.ipynb` (motivo indicado: supervisión). No lo he sorteado. La lanza el usuario o el coordinador, desde la raíz del proyecto, con el Python del entorno:

`C:/Users/Usuario/anaconda3/envs/Curso_ML_DS/python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 notebooks/03_modelos.ipynb`

Tardará menos de 50 minutos porque las rejillas están en caché (el grueso es la importancia por permutación de la celda 28, y el entrenamiento de los modelos finales). Comprobaciones para después: (1) ninguna celda con error y `metadata.language_info.version` = 3.14.7; (2) `models/hist_gradient_boosting.json` con `combinacion = hgb_lr0.02_i50_d2` e igual al `modelo/metadatos.json` de MLflow, y `baseline_arbol.*` y `random_forest.*` equivalentes a los de MLflow (probabilidades iguales con tolerancia 1e-12); (3) 351 runs en `mlflow.db` y ninguno de test; (4) revisar la celda 30.

## 11. Anexo (agente principal, 2026-12-02): ejecución completa del notebook

Este anexo corrige lo que el informe da por pendiente (apartados 1, 4, 6 y 10), según el aviso A1 de `fase_07_revisor_02.md`. El resto del informe se deja como estaba.

- **Quién y cuándo:** el sistema de permisos impidió al modelador ejecutar el notebook. Con la confirmación del usuario, lo ejecutó el agente principal el 2026-12-02, entre las 19:13 y las 19:30, desde la raíz del proyecto: `python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 notebooks/03_modelos.ipynb`. Terminó con código 0. Al cerrar, loky mostró un `KeyError` en `resource_tracker`, en la limpieza de las carpetas temporales de joblib. Ese error no afecta a ninguna celda.
- **Qué se calculó y qué se leyó de la caché:** las rejillas se leyeron de `Data/processed/fase7_probas/`, sin volver a entrenarse. Sí se calcularon en esta ejecución los modelos finales, las importancias por permutación (la celda 28, ya con `hgb_lr0.02_i50_d2`) y la caché `abl_estado_rf_n100_d5_h5000.npz`.
- **Comprobaciones posteriores:**
  - Las 40 celdas están ejecutadas y ninguna tiene error. Python 3.14.7.
  - En `models/`: el árbol es `arbol_d3_h5000` (umbral 0,3669229780997418), el RF es `rf_n100_d5_h5000` (0,34632343500969365, el mismo umbral que en MLflow) y el boosting es `hgb_lr0.02_i50_d2` (0,4107573045119275).
  - MLflow sigue con 351 runs, todos `FINISHED`. Ninguno es de test. Los runs con `elegida=si` son los tres anteriores.
- **Importancia con el boosting nuevo (celda 28):** la temperatura exterior (`sensor_8_avg`) tiene una caída media de PR-AUC de 0,0077 (desviación 0,0137, positiva en 5 de 8 ajustes). Como grupo, el clima cae 0,0084 y el viento 0,0000.
- **Texto cambiado en las celdas de markdown (el código y las salidas no se tocaron):**
  - Celda 30: la importancia del boosting se cambió por las cifras nuevas y se añadió una nota sobre la primera rejilla. La nota se corrigió después por el aviso A5 del revisor 02.
  - Celda 39: se quitó la frase que decía que faltaban salidas y se añadieron las decisiones del usuario del 2026-12-02.
