# Informe: fase 06, revisor, ejecución 01

**Fecha:** 2026-11-29
**Especificaciones leídas:** `docs/especificaciones.md` (entero), `docs/fases/fase_06_baseline.md`, informe `docs/informes/fase_06_modelador_01.md`.
**Revisado:** `src/modelos.py`, `src/tracking.py`, `src/division.py` (las partes que se usan), `notebooks/03_modelos.ipynb` (código y salidas), `models/baseline_arbol.joblib`, `models/baseline_arbol.json`, `mlflow.db` (sqlite3 con `?mode=ro`) y `mlartifacts/`.

> Nota: el revisor no tiene herramientas de escritura. Este informe lo guardó la conversación principal a partir de su respuesta final, sin cambiar el contenido.

**Cómo lo comprobé:** con un script propio de solo lectura, ejecutado desde el scratchpad de la sesión con el Python del entorno y `-I`. El script vuelve a entrenar la rejilla completa (96 ajustes) y el modelo final. Recalcula todas las métricas con sklearn por su cuenta y las compara con las de MLflow. Compara también el modelo de `models/` con el de MLflow. No creó nada en el proyecto ni en el almacén de MLflow.

---

## Resumen

**Bloqueantes: ninguno.** No hay fugas. Las métricas están bien calculadas y coinciden exactamente (diferencia máxima 0) con lo registrado en MLflow. Las cifras del informe del modelador cuadran.

**Problemas menores (avisos A1 a A6, abajo):**
- A1: la tolerancia de empate 0,01 la eligió el modelador, decide la combinación ganadora y no está en sus preguntas al usuario.
- A2: el umbral se pasa a un modelo distinto del que lo produjo, y queda en el borde de un salto de probabilidades.
- A3: la idempotencia del registro solo cuenta runs, y la última ejecución reentrenó y sobrescribió `models/` sin volver a registrar.
- A4: el código guardado con el modelo en MLflow no es idéntico al `src/` actual.
- A5: los runs hijos no tienen ningún parámetro.
- A6: `tracking.py` depende de `modelos.py`.

**Lo que tiene que decidir el usuario:**
1. Si ratifica la tolerancia de empate 0,01 (A1). Con tolerancia 0 la elegida sería `arbol_d10_h5000`.
2. Cómo se trata el umbral 0,3669 sobre el modelo final (A2): se acepta tal cual, según las decisiones 3 y 4, o se cambia el procedimiento antes de la fase 8.
3. Pregunta 1 del modelador: comparar las 12 combinaciones en precisión, recall y F1 con un umbral de referencia de 0,5.
4. Pregunta 3 del modelador: añadir `src.pipelines.PipelineProyecto` y `sklearn.tree._tree.Tree` a los tipos de confianza de skops (es un cambio del apartado 14).
5. Pregunta 4 del modelador: qué hacer con el experimento "Default", que apunta a `notebooks/mlruns/0`.
6. Pregunta 5 del modelador: guardar el modelo como `.joblib` más `.json`, o en un único archivo.
7. Si los runs hijos deben llevar parámetros (A5).
8. Si se aceptan las propuestas de cambio en la especificación: tabla de `src/` con `modelos.py`, apartado 14 y sección de funciones de la fase 6.
9. Pregunta 2 del modelador: cómo seguir antes de la fase 7, dado que el baseline apenas supera al azar con turbinas nuevas.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1. La tolerancia de empate decide la elección y no se pregunta al usuario.**
- La fase 6 (decisión 2) dice "prácticamente empatadas" sin dar una cifra.
- El modelador fijó `TOLERANCIA_EMPATE = 0.01` en `src/modelos.py`, línea 49.
- La salida de la celda 9 del notebook muestra que la tolerancia cambia el resultado: `{0.0: 'arbol_d10_h5000', 0.005: 'arbol_d3_h5000', 0.01: ..., 0.05: 'arbol_d3_h5000'}`.
- La justificación es razonable (la desviación entre ajustes va de 0,012 a 0,045) y la incluye en las propuestas de su apartado 8, pero no en las preguntas del apartado 9.
- Por la regla 7, es una decisión que determina el resultado y debe ratificarla el usuario. Afecta también a la fase 7.

**A2. El umbral se aplica a un modelo distinto del que lo produjo, y queda en el borde de un salto.**
- El umbral 0,3669229780997418 sale de las probabilidades de validación de los 8 árboles de los ajustes. Lo recalculé por mi cuenta (máximo F1 entre los 57 valores distintos de probabilidad) y sale idéntico, con F1 0,15847.
- Ese umbral coincide exactamente con la probabilidad de una hoja de uno de esos árboles. El siguiente valor distinto es 0,3688, así que el punto de trabajo está justo en el borde de un salto.
- El modelo final, entrenado con todo `train_validacion`, tiene otras hojas: 0,0236; 0,068; 0,417; 0,4386; 0,4579; 0,5; 0,8098 y 0,9123. Con 0,3669 marca positivas 6 de las 8 hojas, el 48,6 % de las filas (en muestra: recall 0,964, precisión 0,134). Lo reproduje: `fraccion pred positiva: 0.4859`.
- Esto cumple las decisiones 3 y 4 al pie de la letra, y el modelador lo avisa en sus propuestas para la fase 8. Pero el punto de trabajo del modelo final con ese umbral no está validado. Las cifras con umbral del informe (precisión 0,097 y recall 0,439) son de los árboles de los ajustes, no del modelo guardado.
- Conviene que el usuario lo sepa antes de la fase 8 y decida si lo acepta así.

**A3. La idempotencia del registro solo cuenta runs.**
- `registrar_rejilla` (`src/tracking.py`, líneas 299 a 302) no registra nada si ya hay 108 runs con `fase = 6`, sin comprobar que coincidan con los resultados actuales.
- Fechas: los runs se registraron entre las 22:04 y las 22:06. La última ejecución del notebook (22:15) reentrenó, sobrescribió `models/baseline_arbol.joblib` y `.json` e imprimió "ya estaba registrada".
- Hoy coinciden: el `model.skops` de MLflow da las mismas probabilidades que el `.joblib` en las 367.487 filas, `metadatos.json` es igual al `.json` y las métricas son idénticas. Pero si cambiara el código, `models/` y MLflow se separarían en silencio.
- Propuesta: comparar el umbral, la huella y alguna métrica con lo ya registrado, y fallar si difieren.

**A4. El código guardado con el modelo en MLflow no es idéntico al `src/` actual.**
- `diff` entre `mlartifacts/models/m-0f322d2eb72d4fa6a52adc9153b38077/artifacts/code/src/modelos.py` y `src/modelos.py`: después del registro se añadió `mostrar_figura` (líneas 469 a 486). Los otros cinco `.py` son iguales.
- No afecta a la carga del modelo, pero el código registrado no es exactamente el de la versión final.

**A5. Los runs hijos tienen 0 parámetros.**
- En los 96 hijos `params hijos: Counter({0: 96})`. Los parámetros solo están en el padre.
- El apartado 14.1 habla de parámetros "en cada ejecución (*run*)". Es ambiguo: lo puede aceptar el usuario o pedir que los hijos lleven al menos los hiperparámetros.

**A6. `tracking.py` importa `src.modelos`.**
- Es una desviación de la tabla de `src/`, y el modelador la declara.
- No afecta al modelo registrado, que solo necesita `src.pipelines`, pero mezcla responsabilidades. Lo decide el usuario junto con la propuesta de tabla.

## 3. Sugerencias

- `texto_arbol` y `figura_arbol` etiquetan las hojas como "clase 0 o 1" con el corte de 0,5. Con el umbral 0,3669, cuatro hojas que salen como "clase 0" (0,42; 0,44; 0,46 y 0,50) se predicen positivas. Conviene indicar el umbral operativo en la lectura del árbol.
- `calcular_metricas` usa `zero_division=0`, que devuelve 0 sin aviso. No ocurrió ningún caso: el mínimo de `precision` en MLflow es 0,00037. Aun así, la convención de fallar pronto pediría al menos avisar.
- `comprobar_nombres_metricas` se llama antes de crear runs solo con los nombres base. Los `_umbral` se comprueban ya dentro del run. Son nombres válidos, así que no tiene efecto ahora.
- La variable `escalador` no se usa en `tabla_divisiones` ni en `texto_arbol`.
- Las métricas "conjunta" (ROC-AUC 0,5816 y PR-AUC 0,0994) juntan puntuaciones de 8 modelos distintos. Conviene decirlo al interpretarlas.
- La figura de F1 según el umbral no se registra en MLflow (no es obligatorio).
- Siguen pendientes de antes: el estado de la fase 6 en el apartado 9 sigue como "Plan", y falta `src/__init__.py` (aviso de `fase_01-03_revisor_01.md`, que el modelador descartó en la fase 5).

## 4. Verificado sin problemas

- **Fugas:**
  - `predecir_ajuste` ajusta un pipeline nuevo solo con `X.iloc[idx_train]` en cada ajuste.
  - Un pipeline sklearn independiente (mediana, StandardScaler y árbol) da exactamente las mismas probabilidades en `p0_A->B` y `p0_B->A` (diferencia máxima 0,0).
  - En los 8 ajustes, train y validación no comparten turbinas, y ninguna turbina de test (0, 6, 14) aparece en ellos.
  - Cada turbina está 4 veces en validación.
  - `train_validacion` tiene 367.487 filas, 24.772 positivos, 0 duplicados de (`asset_id`, `time_stamp`) y las turbinas 2, 5, 7, 11, 12 y 13.
  - Las variables son exactamente los 63 sensores (`X cols == sensores: True`).
  - El umbral y la elección usan solo las probabilidades de validación.
- **El test no se toca:**
  - Grep sobre `src/*.py` y los notebooks: `test.parquet` solo aparece en `division.py` (fase 4); `sha256_test` solo está en `registrar_run_test`, que no se llama.
  - En MLflow no hay ningún parámetro ni métrica con "test" en el nombre, y hay 0 etiquetas `conjunto = test`.
  - `test.parquet` sigue con fecha de modificación 2026-11-23 18:59.
- **`Data/raw/`:** no hay archivos modificados después del 2026-11-08 (`find -newermt 2026-11-27` vacío). El notebook solo lee `feature_description.csv`, con `sep=";"`.
- **MLflow, estructura:**
  - 2 experimentos: `Default`, sin runs, y `deteccion_fallos_aerogeneradores`, con `artifact_location` igual a la URI de `mlartifacts/`.
  - 108 runs, todos `FINISHED`: 12 padres y 96 hijos, 8 por padre.
  - Los 96 hijos tienen las etiquetas `ajuste` (12 de cada) y el nombre `<config> <ajuste>`. Todos los runs llevan `fase = 6`, `modelo = arbol_decision` y `conjunto = validacion_cruzada`.
  - Un solo run con `elegida = si`: `arbol_d3_h5000`.
  - Un solo modelo registrado, en el run padre de la elegida.
  - No existe ninguna carpeta `mlruns`.
- **MLflow, métricas:**
  - Hijos: `pr_auc`, `precision`, `recall`, `f1` y `roc_auc`. Los 8 de la elegida llevan además `*_umbral`.
  - Padres: `*_media` y `*_desv`. La elegida lleva además `*_umbral_media`, `*_umbral_desv` y `*_umbral_conjunta`.
  - Ningún hijo de las otras combinaciones lleva `_umbral`. Un solo paso por métrica.
  - Recalculadas con sklearn (`average_precision_score`, umbral 0,5 y `ddof=1`): **diferencia máxima 0** en las 12 combinaciones y en todas las métricas, también en las `_umbral`.
- **MLflow, parámetros y datos de la ejecución:**
  - Parámetros: modelo, hiperparámetros, `con_estado` y `umbral_referencia`. La elegida añade una sola vez `umbral_decision`, `criterio_umbral` y `criterio_eleccion`.
  - Semillas (`semilla_division` y `random_state`) y versiones de Python y de las librerías.
  - `sha256_train_validacion` coincide con la huella actual del archivo.
  - `asignacion_turbinas.json` es idéntico en los 12 artefactos.
  - Cada padre tiene las gráficas PR, ROC y matriz de confusión.
- **Modelo en MLflow:**
  - `MLmodel` con skops, los tipos de confianza y `code`, sin `signature` ni `input_example`.
  - `requirements.txt` explícito.
  - `mlartifacts/` ocupa 2.499 KB.
  - No hay `autolog` en el código.
  - La telemetría se desactiva antes de `import mlflow`, y ningún otro módulo importa mlflow.
- **Decisiones 1 a 4 de la fase 6:**
  1. La rejilla tiene 4 × 3 = 12 combinaciones, con Gini, `class_weight="balanced"` y semilla 42.
  2. Se elige por la PR-AUC media, y la más simple entre las empatadas (con la salvedad de A1).
  3. Umbral F1 máximo con los 8 ajustes juntos: lo reproduje y da 0,3669.
  4. El modelo final se reentrena con todo `train_validacion`: el `.joblib` es idéntico a mi reentreno. El umbral se guarda en el `.json` y en MLflow.
  - `error_score="raise"` se cumple porque el bucle propio propaga las excepciones.
- **Cifras del informe del modelador:** cuadran todas las que comprobé.
  - Tabla de las 12 combinaciones.
  - Métricas por ajuste.
  - Matriz de confusión conjunta: 964.345, 406.515, 55.578 y 43.510.
  - Matrices de los 8 ajustes.
  - Medias y desviaciones con el umbral.
  - Probabilidades de las hojas, 6 de 8 hojas positivas y 48,6 %.
  - Profundidad 3, 8 hojas.
  - 9,3 falsas alarmas por acierto.
  - 2.499 KB de artefactos.
- **Notebook:**
  - 21 celdas, de ellas 14 de código, numeradas del 1 al 14 en orden. Sin errores y con 5 imágenes.
  - `language_info.version` es 3.14.7, la del entorno.
  - La parte de la fase 6 son 7 celdas de código y 2 de texto, y solo llama a `src/`.
- **Informe del modelador:** sigue la plantilla y cuenta los problemas, las desviaciones y lo que no pudo comprobar.

## 5. No pude verificar

- **Que el test no se haya leído nunca.** Solo puedo afirmar que no hay código que lo cargue. En Windows no hay registro fiable de accesos.
- **Las pruebas de `comprobar_sin_run_test` y `registrar_run_test` en almacenes temporales.** Las describe el informe, pero no las repetí, porque requerirían crear almacenes. Las revisé por lectura del código: usan `ViewType.ALL` en todos los experimentos y no crean la base si no existe.
- **Que el modelo de MLflow se cargue con `mlflow.sklearn.load_model` en un proceso sin `src`.** Solo lo cargué con `skops.io.load` y los tipos de confianza, y da probabilidades idénticas al `.joblib`.
- **El contenido visual de los PNG.** No abrí las gráficas, solo comprobé que existen.
- **Los análisis por turbina y en el propio train del apartado 7 del informe.** Salen de un script temporal del modelador y no los reproduje: PR-AUC en train de 0,3773 y 0,4408 y las PR-AUC por turbina.

## Procesos abiertos

Durante la revisión se quedó colgado en segundo plano un comando lanzado por error con el Python del sistema (sin script y sin efectos en el proyecto). La conversación principal lo cerró (PID 12696). El `mlflow ui` del puerto 5000 lo abrió el usuario y se dejó abierto.
