# Informe: fase 07, revisor, ejecución 02

**Fecha:** 2026-12-02
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_07_modelos.md` (con las decisiones del 2026-11-29, 2026-12-01 y 2026-12-02), `docs/informes/fase_07_modelador_01.md` (como contexto), `docs/informes/fase_07_revisor_01.md` y `docs/informes/fase_07_modelador_02.md`.

> Nota del agente principal: el revisor no tiene herramientas de escritura. Este archivo es su informe final, copiado sin cambios de contenido desde la conversación principal el 2026-12-02.

**Cómo lo comprobé:** escribí scripts propios de solo lectura en `C:\Users\Usuario\AppData\Local\Temp\claude\0e7b2f0e77795aaf\4b98ebbc-95e0-463e-8b95-afecb90658e6\scratchpad\rev02\` y los ejecuté con `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe -I`. Leí `mlflow.db` con `sqlite3` y `?mode=ro`, y el notebook con `nbformat`. Volví a entrenar desde cero con scikit-learn a mano, sin `src.modelos`: imputación por la mediana, `StandardScaler` y el estimador, con la exclusión del clima hecha antes del preprocesador. Así reproduje en los 8 ajustes la elegida del boosting `hgb_lr0.02_i50_d2`, sus ablaciones del estado y del clima, y el RF `rf_n100_d5_h5000` con y sin clima. Recalculé el umbral de F1 máximo con una implementación propia. No cargué `test.parquet`, no lancé `mlflow ui` y no escribí nada en el proyecto.

---

## Resumen

**No hay nada crítico ni bloqueante. No encontré fugas y la fase 7 puede darse por cerrada para pasar a la fase 8**, después de los arreglos de documentación de los avisos A1 y A2.

- Todo lo que reproduje coincide con la caché, con MLflow y con `models/`: diferencia 0 en el boosting y como mucho 3,3e-16 en el RF.
- La elección entre las 15 combinaciones, la sustitución en `models/` y las marcas `elegida` cumplen la decisión 1 del 2026-12-01.
- Los avisos que siguen son de documentación (el informe 02 se ha quedado desfasado) y de robustez de la caché de cara al futuro.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1 (moderado; corregir antes de la fase 8). El informe `fase_07_modelador_02.md` dice cosas que ya no son ciertas.**
- Los apartados 1, 4 y 6 dicen que las celdas 0 a 31 no tienen salidas y que la importancia de la celda 28 es la del boosting antiguo.
- El apartado 10 termina con "la ejecución completa NO se ha hecho".

Desde entonces el notebook se ejecutó entero (`nb_completo.log`: escribió el notebook, con el `KeyError` de loky al cerrar) y la celda 28 ya usa `hgb_lr0.02_i50_d2`. El informe tampoco recoge las comprobaciones posteriores ni las ediciones de las celdas 30 y 39. Como los informes no se sobrescriben, propongo añadir un anexo fechado (escrito por el agente principal o por el usuario) con:
- quién ejecutó el notebook y cuándo (entre las 19:13 y las 19:30);
- el comando usado y el `KeyError` de loky;
- que todas las celdas están ejecutadas y ninguna tiene error;
- el resultado de las comprobaciones;
- el texto que se cambió en las celdas 30 y 39.

**A2 (moderado). La caché `Data/processed/fase7_probas/` no comprueba la configuración. Hoy no da resultados obsoletos, pero podría darlos.**

`probas_o_calcular` (`src/modelos.py`, líneas 262 a 279) decide solo por el nombre del archivo: si existe `<nombre>.npz`, lo devuelve sin comprobar nada más. Riesgos concretos:
- **Datos y ajustes:** no guarda la huella de `train_validacion` ni la asignación de turbinas. Tampoco compara los ids de los ajustes ni el número de filas con los `pares` actuales.
- **Parámetros fijos:** el nombre (`hgb_lr.._i.._d..`, `rf_n.._d.._h..`) no recoge `min_samples_leaf=1000`, `class_weight`, `early_stopping` ni `random_state`. Tampoco recoge la versión del código o de scikit-learn.
- **Colisión con estado:** `ejecutar_rejilla(..., con_estado=True, cache=...)` usaría el mismo nombre `{modelo}_{nombre}` que la variante sin estado y leería sus probabilidades. Hoy ninguna celda lo llama así: las ablaciones usan los prefijos `abl_estado_` y `abl_sin_clima_`.
- **Columnas excluidas:** `abl_sin_clima_<nombre>` no recoge qué columnas se quitan.
- **Nombres a mano:** los archivos del boosting se renombraron a mano (informe 02, apartado 4).
- **Control en MLflow:** el control de idempotencia compara con MLflow, pero las 7 combinaciones nuevas y las 4 ablaciones se registraron a partir de esas mismas probabilidades. Para ellas, la comparación con MLflow no es independiente.

Lo que comprobé hoy:
1. Los 27 `.npz` tienen los 8 ajustes actuales, con la longitud de su validación, valores finitos entre 0 y 1. Su PR-AUC y su ROC-AUC por ajuste coinciden con los hijos de MLflow (diferencia 0 en los 27).
2. La RF y las 8 combinaciones de la primera rejilla del boosting coinciden con lo que se registró el 2026-11-29, antes de que existiera la caché. Esa comparación sí es independiente.
3. Reentrenadas a mano:

   | Configuración | Diferencia máx. con la caché | PR-AUC media |
   |---|---|---|
   | `hgb_lr0.02_i50_d2` | 0 | 0,115550 |
   | Boosting con estado | 0 | 0,115550 (idéntica a sin estado) |
   | Boosting sin clima (57 sensores) | 0 | 0,121859 |
   | RF sin clima | 3,3e-16 | 0,123519 |
   | RF `rf_n100_d5_h5000` | 3,3e-16 | 0,119460 |

**Conclusión:** la caché actual es correcta. Sin embargo, si cambiaran los datos, la asignación o los parámetros fijos, el notebook daría resultados viejos sin avisar. Propuestas para que decida el usuario:
- (a) borrar la caché al cerrar la fase 7 (la decisión 4 del 2026-12-02 ya lo prevé);
- (b) si se conserva, guardar en cada `.npz` la huella de los datos, la de la asignación y los parámetros completos, y comprobarlos al leer.

**A3 (leve). `models/anterior_hgb_lr0.05_i100_d3/` puede confundir en la fase 8.** `fase_08_evaluacion.md` toma como entrada "los modelos de `models/`". Si el `evaluador` recorre la carpeta con un `glob` recursivo, encontraría el boosting antiguo. He comprobado que la copia es correcta: su JSON es igual al `metadatos.json` de MLflow y sus probabilidades coinciden con el `model.skops` del run (diferencia 0). Antes de la fase 8, conviene borrarla o moverla, o indicar en la fase 8 los tres archivos exactos.

**A4 (leve). El aviso A3 de `fase_07_revisor_01.md` solo está resuelto en parte.** La docstring de `comparar_con_registro` ya dice qué compara y qué no. Pero quedan dos textos que siguen diciendo que compara "todas las métricas":
- el comentario de la celda 29 del notebook: "COMPARA umbral, huella y todas las métricas";
- la docstring de `registrar_rejilla` (`src/tracking.py`, líneas 374 y 375).

**A5 (leve). La redacción de la celda 30 tiene dos imprecisiones.**
- La nota añadida dice que "las cifras del boosting de los puntos anteriores son las de la primera rejilla". Pero el punto de importancia de esa misma celda ya da las del boosting nuevo, así que la nota y ese punto se contradicen.
- "Es la 4.ª variable" cuenta los grupos `clima`, como ya señalaba el aviso A5 del revisor 01. Entre variables sueltas es la 3.ª, detrás de `reactive_power_11_avg` y `sensor_52_avg`. La celda sí dice que el grupo clima es el 3.º, así que se puede deducir.
- Sigue sin cambiar la frase que mezcla la impureza del RF final con la permutación de los RF de los ajustes (A5 del revisor 01). No estaba entre las correcciones pedidas en la decisión 6.

## 3. Sugerencias

- **S1. La elección del boosting no depende de las 6 combinaciones nuevas que no reproduje.** `hgb_lr0.02_i50_d2` es a la vez la mejor y la más simple de las 15. Solo cambiaría si otra combinación superase 0,1255. El margen de la frontera de empate es pequeño: `hgb_lr0.1_i100_d3` queda a 0,00047 por debajo. Pero no afecta a la elegida.
- **S2. "Notebook ejecutado entero" no quiere decir que se hayan reentrenado las rejillas.** Las celdas 23, 24, 27, 28, 32, 35 y 36 leyeron la caché ("lista en 0 s"). Sí se calcularon en esa ejecución:
  - los modelos finales;
  - las importancias por permutación;
  - la caché `abl_estado_rf_n100_d5_h5000.npz`, creada a las 19:18.

  Conviene decirlo así en el anexo del aviso A1.
- **S3. Restos fuera del alcance de la fase.** En la raíz hay `mlruns/1/traces/` y `mlflow_subagentes.db`. Parecen del tracing de subagentes, no del experimento del proyecto. En `mlflow.db` el experimento "Default" tiene 0 runs, y el experimento del proyecto apunta a `mlartifacts/`. Conviene que el usuario confirme que son suyos.
- **S4.** La fecha de último acceso (`atime`) de `test.parquet` no sirve como prueba. Mis propios `ls` y `stat` de Git Bash la cambiaron: pasó de 19:31:18 a 19:32:24. Solo es fiable la fecha de modificación.

## 4. Verificado sin problemas

- **El test no se ha usado.**
  - En el notebook, `src/modelos.py`, `src/tracking.py` y los scripts del modelador del scratchpad no aparecen `test.parquet`, `ARCHIVO_TEST` ni `separar_test`. El único `read_parquet` del notebook (celda 1) lee `train_validacion`.
  - Fecha de modificación de `test.parquet`: 2026-11-23 18:59:32.
  - La caché solo tiene probabilidades de validación de los 8 ajustes. Las claves y longitudes coinciden con `idx_val`, y los ajustes no incluyen las turbinas 0, 6 y 14.
  - MLflow: 351 runs, todos `FINISHED` y activos, todos en el experimento 1. Hay 0 runs con `conjunto` distinto de `validacion_cruzada` y 0 métricas, parámetros o etiquetas con "test".
- **`Data/raw/` no se ha escrito:** `find Data/raw -newermt 2026-11-27` no devuelve nada.
- **Datos:** `train_validacion` tiene 367.487 filas, 24.772 positivos y las turbinas 2, 5, 7, 11, 12 y 13. Hay 0 duplicados por (`asset_id`, `time_stamp`). Los modelos ven 63 variables (57 sin clima), sin identificadores.
- **Decisión 1 (2026-12-01):**
  - La rejilla ampliada es {0,02; 0,05} × {50, 100} × {2, 3}, con los mismos fijos: `min_samples_leaf=1000`, `class_weight="balanced"`, `early_stopping=False` y `random_state=42`.
  - Se añadieron 7 combinaciones nuevas, sin repetir `hgb_lr0.05_i100_d3`. Hay 15 padres de `hist_gradient_boosting`, cada uno con 8 hijos.
  - Recalculé la elección desde MLflow: hay 8 empatadas y la elegida es `hgb_lr0.02_i50_d2`.
  - El umbral, recalculado con mi implementación, es 0,4107573045119275 (F1 0,1786; matriz 891.726 / 479.134 / 42.393 / 56.695). Es igual al de MLflow y al del JSON.
  - Etiquetas `elegida = si`: solo `arbol_d3_h5000`, `rf_n100_d5_h5000` y `hgb_lr0.02_i50_d2`, en el padre y en sus 8 hijos.
  - `hgb_lr0.05_i100_d3` tiene `elegida = no` (padre e hijos) y `sustituida_por = hgb_lr0.02_i50_d2`.
  - Hay 4 `logged_models`: árbol, RF, HGB antiguo y HGB nuevo.
- **Ablaciones:**
  - Estado con el boosting: se construye con `construir_pipeline(con_estado=True)`, sin `set_params` en el código de la fase 7. Las probabilidades son idénticas a las de sin estado (reproducido) y la caída por permutación del estado es 0.
  - Clima: el paso `sin_columnas` va después del preprocesador. Como imputar y escalar es columna a columna, da exactamente lo mismo que quitar las 6 columnas antes de ajustar. Mi reproducción, con la exclusión hecha antes, da diferencia 0 en el HGB y 3,3e-16 en el RF.
  - Todo se ajusta solo con `idx_train` y el umbral propio sale de la validación. Recalculé los umbrales: RF sin clima 0,45340417536028693 y HGB sin clima 0,46037769995540256, iguales a MLflow.
  - Registro: `elegida = no`, parámetro `variables_excluidas` y sin modelo guardado.
- **`models/` frente a MLflow, en los tres modelos:**
  - Los tres JSON son idénticos al `modelo/metadatos.json` de su run. El `random_forest.json` vuelve a tener el umbral 0,34632343500969365, sin diferencia de 1 ulp.
  - Probabilidades de los `.joblib` frente a los `model.skops`, en las 367.487 filas: 0 (árbol), 3,3e-16 (RF) y 0 (HGB).
  - Con el umbral de `models/` o el de MLflow, ninguna fila cambia de clase.
  - El HGB tiene `n_iter_` 50 y `do_early_stopping_` False.
  - Los `MLmodel` no llevan `signature` ni `input_example`. Los tipos de confianza son los permitidos, `TreePredictor` incluido.
  - El código guardado con el HGB nuevo es idéntico a `src/` actual. El del árbol y el del RF es el de la fecha en que se registraron.
- **MLflow no cambió en la ejecución completa:** `mlflow.db` tiene fecha de modificación 15:50:02, anterior a la ejecución. No se añadieron runs (siguen siendo 351) y `marcar_no_elegida` no tuvo efecto.
- **Ediciones del notebook:** comparé el notebook con la copia `03_modelos_ejecutado.ipynb`. Solo cambia el texto de las celdas de markdown 30 y 39. El código, las salidas, los `execution_count` y los metadatos son iguales.
  - Las 40 celdas están ejecutadas (29 de código) y ninguna tiene error.
  - `language_info.version` es 3.14.7 y el kernel es `python3`.
  - Las salidas copiadas del notebook temporal desaparecieron con la ejecución completa, así que esa desviación ya no afecta.
- **Cifras:** todas las del informe 02 cuadran con las salidas de las celdas 33 a 38 y con MLflow, salvo lo que ya no es cierto según el aviso A1. Las de la celda 39, y las nuevas de la celda 30 (0,0077, 5 de 8, desviación 0,0137, clima 0,0084), cuadran con las celdas 28 y 33 a 38. Comprobé, entre otras:
  - la tabla comparativa;
  - la PR-AUC por ajuste y por particiones;
  - las diferencias emparejadas (0,0177 / 0,0138 / 0,0039 / 0,0048);
  - la ablación del clima (+0,0041 y +0,0063, 5 de 8; particiones +0,0075/+0,0006 y +0,0131/−0,0005);
  - el recall y la precisión con y sin clima;
  - el puesto 53 de 67 del estado;
  - el porcentaje de filas marcadas en `train_validacion` y en la validación: 54,7 % y 36,5 % en el boosting, igual en los otros dos modelos.
- **Avisos de `fase_07_revisor_01.md`:**
  - A1 y A2: resueltos por la decisión 4 del 2026-12-01 y anotados como limitación en las celdas 31, 38 y 39 y en el informe.
  - A3: resuelto en parte (ver A4).
  - A4: resuelto. `TOLERANCIA_EMPATE`, `UMBRAL_REFERENCIA`, `N_HILOS` y la submuestra quedan unificados.
  - A5: resuelto en parte (ver A5).
  - S1: hecha (comparación emparejada).
  - S3: llevada a la fase 8 por la decisión 7.
- **Informe 02:** sigue la plantilla y cuenta los fallos (nombres de la caché, script con escape de ruta, permisos denegados). Las desviaciones que declara son reales y están razonadas.

## 5. No pude verificar

- **6 de las 7 combinaciones nuevas del boosting:** no las reentrené (`lr0.05_i50_d2`, `lr0.02_i50_d3`, `lr0.05_i50_d3`, `lr0.02_i100_d2`, `lr0.05_i100_d2`, `lr0.02_i100_d3`). Solo comprobé que su caché coincide con MLflow, que no es independiente, y que no pueden cambiar la elegida salvo con más de 0,1255 (S1).
- **El notebook temporal del modelador:** no lo revisé a fondo. Sus salidas ya no están en el notebook.
- **Las importancias por permutación:** no las reproduje; revisé el código y la coherencia de las cifras.
- **Las gráficas:** no las miré a simple vista.
- **`mlflow.sklearn.load_model`:** no cargué los modelos con él, solo con `skops.io.load`.
- **El origen de `mlruns/` y `mlflow_subagentes.db`:** no pude confirmarlo (S3).

## Decisiones para el usuario

1. **Cierre de la fase 7:** puede cerrarse y pasar a la fase 8, después de añadir al informe 02 el anexo del aviso A1.
2. **Caché `Data/processed/fase7_probas/` (A2):** borrarla ahora que termina la revisión, o conservarla y añadirle la comprobación de huellas y parámetros.
3. **`models/anterior_hgb_lr0.05_i100_d3/` (A3):** borrarla o moverla antes de la fase 8, o nombrar en la fase 8 los tres archivos exactos.
4. **Correcciones menores, opcionales y antes de la fase 8:** los textos de A4 (celda 29 y docstring de `registrar_rejilla`) y de A5 (nota de la celda 30).
5. **`mlruns/` y `mlflow_subagentes.db` en la raíz (S3):** confirmar que son del tracing de subagentes y no del proyecto.

**Archivos relevantes:**
- `notebooks/03_modelos.ipynb`
- `src/modelos.py` (líneas 262 a 279)
- `src/tracking.py` (líneas 374 y 375)
- `docs/informes/fase_07_modelador_02.md`
- `models/anterior_hgb_lr0.05_i100_d3/`
- `Data/processed/fase7_probas/`
- Scripts de comprobación: `C:\Users\Usuario\AppData\Local\Temp\claude\0e7b2f0e77795aaf\4b98ebbc-95e0-463e-8b95-afecb90658e6\scratchpad\rev02\` (`modelos_vs_mlflow.py`, `cache_vs_mlflow.py`, `reproducir.py`, `umbral.py`, `reproducir.log`)
