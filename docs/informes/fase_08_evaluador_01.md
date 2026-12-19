# Informe: fase 08, evaluador, ejecución 01

**Fecha:** 2026-12-02
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_04_division.md`, `docs/fases/fase_07_modelos.md` y `docs/fases/fase_08_evaluacion.md` (con las "Decisiones tomadas (usuario, 2026-12-02)"). Como contexto: `docs/informes/fase_07_modelador_02.md` (con el anexo del apartado 11) y `docs/informes/fase_07_revisor_02.md`. Para interpretar: `Data/raw/Wind Farm B/feature_description.csv` y `event_info.csv` (solo lectura).

## 1. Objetivo y alcance

Evaluar los tres modelos de `models/` (`arbol_d3_h5000`, `rf_n100_d5_h5000` y `hgb_lr0.02_i50_d2`), cada uno con el umbral de su `.json`:
- métricas de validación en conjunto, por turbina y por tipo de fallo;
- mejora relevante según la decisión 2;
- importancia de variables;
- comprobación de sensibilidad (conflictos y filas posteriores al fallo);
- test final, abierto una sola vez;
- conclusiones y `README.md`.

La presentación final queda fuera (decisión 3).

**Estado de partida, comprobado antes de empezar:**
- `models/` tiene solo los 6 archivos de los tres modelos.
- `mlflow.db` (`sqlite3`, `mode=ro`): 351 runs, todos `FINISHED`. Todos tienen `conjunto = validacion_cruzada` (fase 6: 108; fase 7: 243). Hay 0 métricas con "test" en el nombre.
- `test.parquet` tiene fecha de modificación 2026-11-23 18:59:32.
- En `src/*.py` y `notebooks/*.ipynb`, las únicas menciones a `test.parquet`, `ARCHIVO_TEST` o `separar_test` están en `src/division.py` (creación en la fase 4) y en la docstring de `tracking.py`.

Ninguna fase anterior abrió el test.

## 2. Qué hice

- **`src/evaluation.py` (nuevo):**
  - Carga y comprobación de los modelos: `cargar_modelos_finales` exige la combinación exacta, que el nombre coincida con los hiperparámetros del JSON y que el estimador tenga esos hiperparámetros.
  - Probabilidades de validación: `probas_validacion`, con `cross_validate(..., error_score="raise", return_estimator=True)`.
  - Comparación con MLflow: `comprobar_frente_a_registro`, que llama a `tracking.comparar_con_registro`.
  - Métricas por grupo: `tabla_larga`, `metricas_grupo`, `metricas_por_grupo`, `pr_auc_tipo_frente_negativos` y `resumen_por_grupos`.
  - Criterio de mejora: `veredicto_mejora` y `tabla_mejoras`.
  - Lectura de la importancia: `anotar_importancias` e `importancia_por_grupo_fisico`.
  - Sensibilidad: `mascara_conflictos`, `mascara_postfallo`, `quitar_de_validacion`, `probas_reentrenando_sin`, `tabla_pr_auc`, `comparar_variante`, `tasa_alarmas_postfallo` y `registrar_sensibilidad`.
  - Test: `evaluar_test`, `metricas_test_planas`, `figuras_test` y `parametros_test`.
- **`notebooks/04_evaluacion.ipynb` (nuevo):** 18 celdas, 10 de código. Lo creé vacío con `nbformat.v4.new_notebook()` (la herramienta de notebooks no crea archivos) y escribí todas las celdas con la herramienta de notebooks.
- **Primera ejecución (solo validación, sin celdas de test):** con el Python del entorno y `nbconvert`. Registró en MLflow las 9 variantes de sensibilidad (81 runs).
- **Ejecución completa (validación + test):** añadí las celdas del test y ejecuté el notebook entero una vez. La validación se recalculó: los resultados coincidieron y no se duplicó ningún run ("ya registrada (coincide)"). El test se abrió **una vez**.
- **Después del test:** solo añadí la celda de markdown de conclusiones; no ejecuté nada más sobre el test.
- **`README.md` (nuevo; no existía).**
- **Pruebas previas, fuera del proyecto:** en un almacén MLflow temporal del scratchpad (`ev01/mlflow_tmp`) probé `registrar_sensibilidad` (incluida la idempotencia) y `registrar_run_test` (y que `comprobar_sin_run_test` lo detecta después). Usé un "test ficticio" hecho con filas de `train_validacion` (turbinas 2, 7 y 11), para comprobar que el código del test y la celda de presentación no fallan. El `mlflow.db` real no cambió con esas pruebas (fecha de modificación sin cambios).

## 3. Decisiones y por qué

Apliqué las tres decisiones del usuario (2026-12-02). Además:

- **Umbral:** el de `models/*.json`, en validación, en la sensibilidad y en el test. No se eligió ningún umbral nuevo.
- **Métricas por turbina:** cada turbina aparece en la validación de 4 ajustes. Junto sus 4 predicciones (`pr_auc`, recall, etc.) y doy también la media y la desviación de la PR-AUC dentro de la turbina en esos 4 ajustes.
- **Por tipo de fallo:** doy dos medidas.
  - Métricas dentro de las turbinas del tipo.
  - PR-AUC de los positivos del tipo frente a **todos** los negativos del bloque (`tipo_frente_negativos`).
- **Falsas alarmas:** la tasa por fila y el % de días-turbina (por ajuste) con al menos un falso positivo.
- **Sensibilidad a los conflictos:** la especificación dice "repetir la evaluación quitando los instantes", que admite dos lecturas. Hice las dos:
  - (a) quitarlos solo de la validación;
  - (b) quitarlos de train y validación y reentrenar los 8 ajustes.

  Como quitar positivos baja la prevalencia, añadí la ROC-AUC y la PR-AUC dividida por la prevalencia.
- **Filas posteriores al fallo:** solo análisis (la fase 8 dice "se analizan"): % de filas marcadas y métricas sin ellas en la validación. No reentrené sin ellas.
- **Registro de la sensibilidad:** 9 variantes (3 modelos × `val_sin_conflictos`, `sin_conflictos` y `val_sin_postfallo`) con `tracking.registrar_rejilla`:
  - etiquetas `fase = "8"`, `conjunto = validacion_cruzada` y `elegida = no`;
  - el umbral de `models/` y los parámetros `variante` y `descripcion_variante`;
  - sin modelo guardado.
- **Run de test:** uno solo, `test_final`, con etiqueta `modelo = baseline_arbol+random_forest+hist_gradient_boosting`. Contiene:
  - 123 métricas con el prefijo del modelo (conjunto, por turbina y por tipo; las no definidas, como el recall de la turbina sana, no se registran);
  - las figuras;
  - la huella `sha256_test`, los datos de la ejecución y la combinación y el umbral de cada modelo.
- **Comprobaciones antes de cargar el test** (en la celda del test):
  - que existen los resultados de validación;
  - que hay exactamente 81 runs de la fase 8;
  - `tracking.comprobar_sin_run_test`.

  Si el notebook se vuelve a ejecutar, la celda se para antes de cargar `test.parquet`.

## 4. Problemas

- **Agrupación de los días con falsa alarma:** al principio contaba los días juntando los 4 ajustes, y un día contaba con alarma si cualquiera de los 4 modelos la daba. Lo cambié a días por ajuste y turbina antes de cualquier resultado que se use.
- **Celda de markdown fuera de sitio:** al insertar las celdas, el título de la sección 1 quedó al final del notebook. Lo borré y lo volví a insertar en su sitio (sin efecto en el código).
- **Ruta del scratchpad:** un script de ensayo falló por la ruta `/c/...` de Git Bash pasada a Python. Lo repetí con la ruta de Windows.
- **Mensaje de loky al cerrar:** en las dos ejecuciones de `nbconvert`, loky mostró un `KeyError` en `resource_tracker` (limpieza de `joblib_memmapping_folder`), como en la fase 7. Ninguna celda tiene error y `nbconvert` escribió el notebook.
- **Espera de procesos en segundo plano:** dos bucles de espera míos acabaron por tiempo y no por fin del proceso. No afectó a nada.

## 5. Desviaciones respecto a la especificación

- **Creación del notebook:** lo creé con `nbformat` (API) porque la herramienta de notebooks no crea archivos. Todas las celdas se escribieron con la herramienta de notebooks.
- **Celdas de markdown sin ejecutar:** escribí las conclusiones (celda 17) después de la ejecución, y no se ejecutaron (no hace falta, son texto). Si se reejecuta el notebook, la celda del test se para; ver el apartado 9, pregunta 3.
- **`_runs_con_etiqueta` no se usa:** no llamo a esta función privada de `tracking.py` desde el notebook. El conteo de runs usa `contar_runs_fase` (pública).

## 6. Qué no pude comprobar

- **Si el transformador sale bien en el test por un atajo climático:** el transformador en el test (turbina 14) sale con recall de 0,98 a 1,00, cuando en la validación no se detectaba. No comprobé si se debe al solapamiento de 14 días con la ventana de la turbina 7. Hacerlo exigiría volver a analizar el test por fechas, y no lo he hecho para no usar el test más de una vez (ver la pregunta 1).
- **Las gráficas:** no las miré a simple vista. Se generaron sin error y están en el notebook y en MLflow.
- **Carga desde MLflow:** no cargué los modelos con `mlflow.sklearn.load_model`; uso los `.joblib` de `models/`.
- **La importancia del boosting final:** no tiene `feature_importances_`, así que solo hay permutación (con los modelos de los ajustes).
- **La sensibilidad no es independiente:** reutiliza `src/modelos.py` y `src/pipelines.py`; no hay una reimplementación independiente.

## 7. Cifras clave

Todas salen de las salidas del notebook (ejecución completa) o de `mlflow.db` leído con `sqlite3` en `mode=ro`.

### 7.1 Validación (8 ajustes; umbral de `models/`)

**Las probabilidades recalculadas coinciden con MLflow** (`comparar_con_registro`, lista de diferencias vacía) en los tres modelos.

| | Árbol | RF | Boosting |
|---|---|---|---|
| PR-AUC media (desv.) | 0,1018 (0,0338) | 0,1195 (0,0229) | 0,1155 (0,0442) |
| ROC-AUC media (desv.) | 0,5729 (0,0972) | 0,6683 (0,0390) | 0,6418 (0,0390) |
| Umbral | 0,3669 | 0,3463 | 0,4108 |
| Precisión / recall / F1 (8 ajustes juntos) | 0,0967 / 0,4391 / 0,1585 | 0,1128 / 0,5345 / 0,1863 | 0,1058 / 0,5722 / 0,1786 |
| VN / FP / FN / VP | 964.345 / 406.515 / 55.578 / 43.510 | 954.279 / 416.581 / 46.121 / 52.967 | 891.726 / 479.134 / 42.393 / 56.695 |

La prevalencia por ajuste va de 0,0601 a 0,0754.

**Por turbina** (recall; ROC-AUC dentro de la turbina; árbol / RF / boosting):

| Turbina | Recall | ROC-AUC dentro de la turbina |
|---|---|---|
| 7 (rodamiento) | 0,645 / 0,596 / 0,652 | 0,742 / 0,743 / 0,769 |
| 12 (rodamiento) | 0,495 / 0,819 / 0,863 | 0,640 / 0,713 / 0,697 |
| 11 (transformador) | 0,139 / 0,009 / 0,000 | 0,298 / 0,358 / 0,389 |
| 13 (transformador) | 0,120 / 0,203 / 0,220 | 0,444 / 0,490 / 0,463 |

**Falsas alarmas en las turbinas sanas** (filas marcadas):

| Turbina | Árbol | RF | Boosting |
|---|---|---|---|
| 2 | 38,9 % | 34,3 % | 39,8 % |
| 5 | 22,4 % | 18,5 % | 27,2 % |

**Por tipo de fallo** (árbol / RF / boosting):

| | Rodamiento | Transformador |
|---|---|---|
| Recall | 0,571 / 0,706 / 0,757 | 0,127 / 0,127 / 0,134 |
| PR-AUC frente a todos los negativos | 0,099 / 0,123 / 0,120 | 0,023 / 0,017 / 0,020 |

### 7.2 Mejora relevante (decisión 2)

Diferencia emparejada de PR-AUC, `a - b`:

| Comparación | Media | Desv. | A favor de `a` | Veredicto |
|---|---|---|---|---|
| árbol − RF | −0,0177 | 0,0318 | 2 de 8 (RF a favor en 6) | ninguna |
| árbol − boosting | −0,0138 | 0,0370 | 4 de 8 | ninguna |
| RF − boosting | +0,0039 | 0,0301 | 6 de 8 | ninguna |

**No hay ninguna mejora relevante**, ni en la base ni en las tres variantes de sensibilidad (en todas sale "ninguno").

### 7.3 Importancia de variables

**Permutación** (caída media de PR-AUC; ajustes con caída positiva de 8):
- **Árbol:** `reactive_power_11_avg` (potencia reactiva) 0,0179 (4), `sensor_8_avg` (temperatura exterior) 0,0151 (4), `sensor_52_avg` (temperatura 2 del rodamiento del rotor) 0,0128 (3) y `sensor_47_avg` (temperatura de la celda del transformador) 0,0062 (2). Viento: 0.
- **RF:** `sensor_52_avg` 0,0124 (7), `reactive_power_11_avg` 0,0092 (8), `sensor_47_avg` 0,0083 (8) y `sensor_0_avg` 0,0053 (7). La temperatura exterior da −0,0057 (0 de 8) y el viento −0,0006.
- **Boosting:** `reactive_power_11_avg` 0,0240 (7), `sensor_52_avg` 0,0167 (4), grupo clima 0,0084 (5), `sensor_8_avg` 0,0077 (5) y `sensor_47_avg` 0,0047 (6).

**Candidatas de la fase 8:**
- **`sensor_51_avg`:** no aporta (puesto 11 en el árbol y 66 de 66 en el RF y en el boosting, con caída negativa).
- **Sensores 40 a 46 del transformador:** casi nada.
- **`sensor_47_avg`:** es la única del transformador que pesa.

**Impureza de los modelos finales:**
- **Árbol** (7 variables con importancia mayor que 0): `sensor_8_avg` 0,367, `reactive_power_11_avg` 0,222, `sensor_47_avg` 0,174 y `sensor_52_avg` 0,116.
- **RF:** `sensor_8_avg` 0,113, `reactive_power_11_avg` 0,092 y `sensor_0_avg` 0,078. Suma del clima 0,121, del transformador 0,112 y del rodamiento del rotor 0,080.

### 7.4 Sensibilidad (variante − base; árbol / RF / boosting)

**Conflictos:** son 9.356 instantes, todos con `target = 1` (turbina 7: 4.891; turbina 13: 4.465). Sin ellos, la turbina 13 se queda sin positivos y a la turbina 7 le quedan 3.894.

| | (a) solo validación | (b) reentrenando |
|---|---|---|
| Diferencia de PR-AUC media | −0,036 / −0,041 / −0,038 | −0,034 / −0,035 / −0,038 |
| Diferencia de ROC-AUC media | +0,012 / +0,024 / +0,028 | −0,004 / +0,047 / −0,038 |
| PR-AUC / prevalencia, antes → después | 1,51 → 1,80 / 1,77 → 1,88 / 1,69 → 2,03 | 1,51 → 1,85 / 1,77 → 2,03 / 1,69 → 2,12 |

Con el umbral de `models/`, el recall conjunto de (b) es 0,292 / 0,259 / 0,238.

**Filas posteriores al fallo (2.618; 2.215 de `prediction_normal` y 403 de `train`; del 06-08 al 24-08-2023):**
- Filas marcadas: 42,9 % / 51,0 % / 60,7 %, frente al 17,0 % / 16,1 % / 19,0 % del resto de negativos de la turbina 13.
- Sin ellas, la PR-AUC media sube +0,0012 / +0,0016 / +0,0016.

**MLflow:** 81 runs de la fase 8 de validación cruzada (9 variantes × 9 runs).

### 7.5 Test (abierto una vez; run `5b6d0f1bb73c455eac97cd79d12b7a34`, `FINISHED`)

Datos del test:
- 188.263 filas de las turbinas 0, 6 y 14.
- 9.217 positivos (prevalencia 0,049).
- 0 instantes con `conflicto_etiqueta`.
- `comprobar_division` sin fallos.

| | Árbol | RF | Boosting |
|---|---|---|---|
| PR-AUC | 0,1534 | 0,1076 | 0,1291 |
| ROC-AUC | 0,5758 | 0,7526 | 0,7056 |
| Precisión / recall / F1 | 0,0692 / 0,7773 / 0,1270 | 0,0935 / 0,8620 / 0,1688 | 0,0885 / 0,8656 / 0,1607 |
| VN / FP / FN / VP | 82.615 / 96.431 / 2.053 / 7.164 | 102.059 / 76.987 / 1.272 / 7.945 | 96.924 / 82.122 / 1.239 / 7.978 |
| % de filas marcadas | 55,0 | 45,1 | 47,9 |
| Turbina 0 (sana): filas marcadas / días con falsa alarma | 51,2 % / 78,1 % | 39,6 % / 57,1 % | 41,9 % / 67,7 % |
| Turbina 6 (rodamiento): recall / ROC-AUC / PR-AUC | 0,671 / 0,532 / 0,239 | 0,790 / 0,683 / 0,119 | 0,795 / 0,649 / 0,187 |
| Turbina 14 (transformador): recall / ROC-AUC / PR-AUC | 0,980 / 0,739 / 0,097 | 1,000 / 0,852 / 0,195 | 1,000 / 0,790 / 0,157 |

**Estado final de MLflow:** 433 runs, todos `FINISHED`: 432 de `validacion_cruzada` y **1 de `test`**. Hay 0 métricas con "test" en runs que no son de test.

`test.parquet` sigue con la fecha de modificación 2026-11-23 18:59:32, `models/` no ha cambiado (fechas de las 19:16 a las 19:27) y `find Data/raw -newermt 2026-11-27` no devuelve nada.

## 8. Propuestas de cambio en la especificación

- **Fase 8, "Funciones de `src/`":** rellenarla con las de `src/evaluation.py` (apartado 2).
- **Apartado 9 de `especificaciones.md`:** las fases 6, 7 y 8 siguen como "Plan".
- **Fase 8, tarea 3:** precisar si la sensibilidad a los conflictos es solo en la evaluación, reentrenando o las dos (aquí se hicieron las dos), y avisar de que quitar los conflictos deja la turbina 13 sin positivos.
- **Apartado 14:** anotar que el run de test registra las métricas de los tres modelos con prefijo, con la etiqueta `modelo` compuesta, y que las métricas no definidas (NaN) no se registran.
- **Herramienta de notebooks:** indicar cómo se crea un notebook nuevo, porque la herramienta no crea archivos.

## 9. Preguntas para el usuario

1. **Transformador en el test (turbina 14).** Sale casi perfecto en recall cuando en la validación no se detectaba. Una posibilidad es el atajo climático por el solapamiento con la turbina 7, pero no está comprobado. Opciones:
   - (a) dejarlo como hipótesis en las conclusiones (es lo que he hecho);
   - (b) autorizar un análisis **descriptivo** de las predicciones ya calculadas del test por fechas (dentro y fuera del solapamiento), sin cambiar nada de los modelos. Técnicamente sería volver a abrir el test, y la regla 2 lo prohíbe salvo que lo decidas tú;
   - (c) estudiarlo solo en la validación con las turbinas 12 y 13 (ventanas simultáneas en las particiones 2 y 3).

   Recomiendo (a) o (c).
2. **Falsas alarmas.** Con los umbrales de F1 máximo, los modelos marcan del 45 % al 55 % de las filas del test. ¿Se deja como conclusión (no sirven como aviso tal cual), o se plantea para el futuro un umbral con otro criterio (por ejemplo, una tasa máxima de falsas alarmas)? Ese umbral se elegiría solo con la validación y no se podría evaluar con este test, que ya se ha usado.
3. **Reejecución del notebook 04.** Si se reejecuta, la celda del test se para en `comprobar_sin_run_test` (`ValueError`) y las celdas siguientes no tendrán salida. ¿Se acepta así, o prefieres que la celda muestre en ese caso las métricas leídas del run de test de MLflow (cambio solo en el notebook y en `evaluation.py`, sin abrir el test)?
