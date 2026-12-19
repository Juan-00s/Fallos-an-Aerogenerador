# Informe: fase 08, revisor, ejecución 01

**Fecha:** 2026-12-02
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_04_division.md`, `docs/fases/fase_07_modelos.md`, `docs/fases/fase_08_evaluacion.md` (con las decisiones del 2026-12-02) y `docs/fases/fase_03_limpieza.md` (decisión 11). Informes: `docs/informes/fase_07_revisor_02.md` y `docs/informes/fase_08_evaluador_01.md`.

> Nota del agente principal: el revisor no tiene herramientas de escritura. Este archivo es su informe final, copiado sin cambios de contenido desde la conversación principal el 2026-12-02.

**Cómo lo comprobé:**
- Leí `mlflow.db` con `sqlite3` en `?mode=ro` y el notebook 04 con `nbformat`, incluidas las salidas y los metadatos de ejecución de cada celda.
- Revisé los scripts de ensayo del evaluador (`scratchpad\ev01\`) y las salidas de sus tareas en segundo plano (`tasks\*.output`).
- Hice una reproducción independiente con scikit-learn, sin importar `src`, del árbol y del boosting en los 8 ajustes.
- Mis scripts están en `C:\Users\Usuario\AppData\Local\Temp\claude\0e7b2f0e77795aaf\4b98ebbc-95e0-463e-8b95-afecb90658e6\scratchpad\rev08\` (`mlf.py`, `repro.py`).
- **No cargué ni evalué `test.parquet`.** Solo calculé su SHA-256 con `certutil`, que lee bytes y no carga datos, para compararlo con el run. No lancé `mlflow ui` y no escribí nada en el proyecto.

---

## Resumen

- **No hay nada crítico.** El test se abrió una sola vez, al final y después de comprobar que no había ningún run de test. Nada del test se usó para elegir, ajustar ni reentrenar.
- Los modelos y los umbrales evaluados son los de `models/`.
- Las cifras de validación las reproduje de forma independiente, con coincidencia exacta. Las del test coinciden con el run `test_final`.
- Los avisos son de **redacción de las conclusiones**: dos afirmaciones van más allá de la evidencia (temperatura exterior y sensibilidad) y una contradice los datos (`sensor_47`).
- **La fase 8 y el proyecto pueden cerrarse** cuando se corrijan esos textos. Basta con editar el markdown del notebook 04, el `README.md` y añadir un anexo al informe. No hace falta reejecutar nada ni tocar el test.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1 (moderado). La conclusión 3 del notebook y el `README.md` exageran el peso de la temperatura exterior y lo dan como atajo climático. La evidencia es mixta.**

Qué dicen:
- Celda 17, conclusión 3: "La temperatura exterior pesa mucho (por impureza es la 1.ª en el árbol y en el RF final) [...] apunta a que el clima actúa en parte como atajo".
- `README.md`, línea 52: "La temperatura exterior pesa mucho, lo que apunta a un atajo climático por las ventanas de avería simultáneas".

Qué muestran los datos (salidas de la celda 10):
- **Impureza:** es la 1.ª en el árbol (0,367) y en el RF final (0,113).
- **Permutación en el RF:** la contradice. `sensor_8_avg` está en el puesto 65 de 66, con una caída de −0,006 y caída positiva solo en 1 de 8 ajustes. El grupo `temperatura_exterior` da −0,0057, con 0 de 8.
- La fase 8 (tarea 2) pide justo este contraste, porque la impureza se sesga. La conclusión se apoya solo en la impureza.
- **Permutación en el árbol y en el boosting:** sí pesa (0,0151 con 4 de 8 y 0,0077 con 5 de 8), con desviaciones mayores que la media.
- **Ablación del clima (fase 7):** quitarlo no empeora la PR-AUC (+0,004 y +0,006, por debajo de su desviación). Eso dice que el clima no ayuda a generalizar entre turbinas, no que infle la validación. Si fuera un atajo que la infla, quitarlo la bajaría.
- **Turbina 14 del test:** la conclusión usa su resultado como apoyo, pero el propio notebook dice que esa explicación "no está comprobada". El argumento es circular.

Propuesta de redacción:
- "Los modelos usan la temperatura exterior (mucho por impureza; por permutación, algo en el árbol y en el boosting y nada en el RF). Quitarla no empeora la validación. Es compatible con un efecto de estación o de clima que no generaliza, pero no está demostrado."
- En el `README.md`, añadir el mismo matiz.

**A2 (moderado). La conclusión 4 ("La sensibilidad no cambia las conclusiones") calla que el punto de trabajo sí depende de la decisión sobre los conflictos.**

Es cierto para el orden de los modelos y para la ausencia de mejora relevante: lo comprobé en las tablas de las celdas 12 y 13 y en MLflow. Pero en la variante (b), reentrenando y con el umbral de `models/` (celda 12):
- El recall conjunto cae de 0,439 / 0,535 / 0,572 a 0,292 / 0,259 / 0,238.
- En la turbina 12, que **no tiene conflictos**, el recall cae de 0,495 / 0,819 / 0,863 a 0,304 / 0,359 / 0,226.
- La ROC-AUC media del boosting baja 0,038.

El informe (7.4) da el recall de (b), pero las conclusiones del notebook no. Conviene añadir una frase: los umbrales se eligieron con los conflictos como positivos, y sin ellos el mismo umbral detecta bastante menos.

**A3 (leve). La conclusión 2 dice que `sensor_47_avg` entra "con poco peso", y los datos no lo respaldan.**
- Es la 3.ª por permutación en el RF (0,0083, caída positiva en 8 de 8).
- Es la 3.ª por impureza en el árbol (0,174).
- En el boosting está en el puesto 8 (6 de 8).

Lo coherente sería decir que es la única variable del transformador que pesa (como dice el informe en 7.3), pero que aun así el transformador no se detecta en la validación.

**A4 (leve). En la celda 14 (resumen antes del test), los puestos cuentan las filas de grupos.**
- "3.ª y 4.ª por permutación en el árbol y en el boosting" cuenta los grupos `clima` y `temperatura_exterior` como filas.
- Entre variables sueltas es la 2.ª en el árbol y la 3.ª en el boosting.
- Es la misma imprecisión del aviso A5 de `fase_07_revisor_02.md`.
- La celda tampoco menciona que en el RF la permutación es negativa.

**A5 (leve). Sensibilidad a los conflictos: dos lecturas, en lugar de parar y preguntar.**
- La tarea 3 dice "repetir la evaluación de los 8 ajustes quitando los instantes". Las dos lecturas son defendibles:
  - (b), reentrenando, es la más fiel a "cuánto dependen las conclusiones de que prevalezca `target = 1`", porque esa decisión afecta a lo que aprende el modelo;
  - (a) solo mide el efecto en la evaluación.
- Hacer las dos no toca el test, cumple `error_score="raise"` (en (b), con `probas_validacion` y `cross_validate`) y las etiquetas exigidas. Además, el evaluador lo declara y lo propone como cambio de especificación.
- Aun así, la regla 7 pide parar y reportar. No invalida nada, pero el usuario debe decir cuál es la lectura oficial.

**A6 (leve). Reproducibilidad del notebook 04.**
- Si se reejecuta, la celda 15 se para con `ValueError` y las celdas 15 y 16 quedan sin salidas. El evaluador ya lo declara (pregunta 3).
- La afirmación de la celda 14, "escrito antes de ver el test", no se puede comprobar (ver el apartado 5).

## 3. Sugerencias

**S1. Hipótesis alternativa para la turbina 14, comprobable solo con validación.** Es la opción (c) del evaluador, ampliada. En `train_validacion`, sin tocar el test:
- El 88 % de los positivos (21.889 de 24.772) cae entre junio y octubre.
- Mediana de la temperatura exterior:
  - en los positivos de las turbinas 7, 12 y 13: 15,6, 17,6 y 17,4 °C;
  - en sus negativos: unos 12 °C;
  - en los positivos de la turbina 11 (febrero): 7,9 °C.

Esto es compatible con una confusión estacional ("calor = anomalía"). Explicaría a la vez:
- la ROC-AUC por debajo de 0,5 en la turbina 11;
- el recall de 1,00 en la turbina 14 (ventana del 24-08 al 15-09, de la que solo 14 días se solapan con la turbina 7).

Es una explicación más amplia que el solapamiento de ventanas. Además, `sensor_47_avg` sí separa dentro de la turbina 11 (81,7 en los positivos frente a 62,2 en los negativos). Pero las turbinas sanas 2 y 5 tienen medianas de 85,6 y 75,7 en sus negativos: el nivel cambia de una turbina a otra y un corte absoluto no generaliza. Propongo citarlo como limitación o hipótesis.

**S2.** La fase 8 pide citar en las conclusiones el peso del **viento**. Su importancia es prácticamente nula (0 en el árbol y en el boosting, −0,0006 en el RF), y eso solo está en el informe, no en las conclusiones del notebook.

**S3. Matizar "el transformador se detecta en el test".**
- El recall de 0,98 a 1,00 de la turbina 14 va con un 42 % a 63 % de sus negativos marcados.
- Su PR-AUC (0,10 a 0,19) frente a una prevalencia de 0,051 es una mejora moderada sobre el azar, no una detección clara.

**S4. Convenciones.** `RUNS_SENSIBILIDAD_ESPERADOS = 81` y la comprobación de `globals()` de la celda 15 son lógica dentro del notebook. Podrían ir en `src/evaluation.py`. Es menor.

**S5.** Proponer al usuario actualizar el apartado 9 de `especificaciones.md` (fases 6 a 8 siguen como "Plan") y la sección "Funciones de `src/`" de la fase 8. El evaluador ya lo propone.

## 4. Verificado sin problemas

**El test se abrió una sola vez:**
- **Orden de celdas:**
  - toda la validación (celdas 3 a 13) va antes de la celda 15;
  - la celda 15 exige los resultados de validación en memoria y 81 runs de la fase 8;
  - llama a `tracking.comprobar_sin_run_test` antes de `pd.read_parquet(ruta_test)`;
  - es el único `read_parquet` del test en el notebook y en `src/`.
- **Horas:**
  - según los metadatos `iopub` (UTC; en hora local, una hora más), la celda 13 terminó a las 22:20:18Z y la 15 empezó justo después;
  - en MLflow, `test_final` empezó a las 23:20:22 y acabó a las 23:20:23 (local), y está `FINISHED`;
  - los 81 runs de sensibilidad son de las 22:54:50 a las 22:56:55, y no hay ningún run posterior al de test;
  - antes del run de test el notebook mostraba "Runs en MLflow por fase: {6: 108, 7: 243, 8: 81}" y "Sin runs de test en MLflow".
- **Scripts de ensayo** (`humo.py`, `ensayo_test.py`, `ensayo_sens.py`, `ensayo_display.py` y `celda_display.py`):
  - ninguno lee `test.parquet`;
  - el "test falso" son las turbinas 2, 7 y 11 de `train_validacion`, y el registro va a `ev01\mlflow_tmp`.
- **Ejecuciones:**
  - `nb_validacion.log` (22:21 a 22:56) y `nb_final.log` (22:59 a 23:20) son las dos ejecuciones declaradas;
  - las tareas `bekxyv5m6` y `bjwdsb7yl` son los dos bucles de espera que el evaluador dice que acabaron por tiempo: su contenido son las primeras líneas del log;
  - el notebook guarda una sola ejecución, con `execution_count` de 1 a 10 y sin errores.
- **El test no decidió nada:** el run de test lleva los umbrales exactos de los JSON y `umbral_elegido_con = validacion_cruzada`. No se reentrenó nada después del test: `models/` sigue con fechas de las 19:16 a las 19:27 y no hay runs posteriores.
- **Huella y contenido del run:**
  - `sha256_test` del run es igual al SHA-256 actual de `test.parquet` (`42fbdf81...317ea`), y su fecha de modificación sigue siendo 2026-11-23 18:59:32;
  - en MLflow hay 1 solo run con `conjunto = test`, y 0 métricas o parámetros con "test" en otros runs;
  - el run de test solo tiene 5 figuras y `asignacion_turbinas.json`: no lleva datos, ni `signature` ni `input_example`.

**Modelos y umbrales:**
- `cargar_modelos_finales` exige las combinaciones `arbol_d3_h5000`, `rf_n100_d5_h5000` y `hgb_lr0.02_i50_d2`, y comprueba los hiperparámetros del estimador cargado.
- Umbrales: 0,3669229780997418, 0,34632343500969365 y 0,4107573045119275. Son iguales en los JSON, en el notebook y en el run de test.
- `models/` solo tiene los 6 archivos: `anterior_hgb...` y `fase7_probas/` ya no existen.

**Reproducción independiente** (scikit-learn a mano, 63 variables `_avg`, mediana + escalado):

| | Árbol | Boosting |
|---|---|---|
| PR-AUC media (desv.) | 0,1018 (0,0338) | 0,1155 (0,0442) |
| ROC-AUC media | 0,5729 | 0,6418 |
| VN / FP / FN / VP | 964.345 / 406.515 / 55.578 / 43.510 | 891.726 / 479.134 / 42.393 / 56.695 |
| Variante (a): diferencia de PR-AUC | −0,0360 | −0,0384 |
| Sin filas posteriores al fallo: diferencia | +0,0012 | +0,0016 |
| % de filas posteriores al fallo marcadas | 42,90 % | 60,72 % |

- Árbol − boosting: −0,0138 (desv. 0,0370), a favor en 4 de 8.
- La PR-AUC por ajuste coincide con la celda 3.
- Todo coincide con el notebook y con el informe.

**Datos:**
- `train_validacion`: 367.487 filas, 24.772 positivos, 0 duplicados por (`asset_id`, `time_stamp`) y 63 variables sin identificadores.
- Conflictos: 9.356 (turbina 7: 4.891; turbina 13: 4.465; todos con `target = 1`).
- Filas posteriores al fallo: 2.618 (2.215 de `prediction_normal` y 403 de `train`, todas con `target = 0`), como en la decisión 11 de la fase 3.

**Decisiones de la fase 8:**
- **Decisión 1:** hay resultados en conjunto, por turbina (con las sanas 2, 5 y 0 como falsas alarmas) y por tipo de fallo, en validación y en test.
- **Decisión 2:** `veredicto_mejora` aplica exactamente "media > desviación (ddof=1) y al menos 6 de 8", solo sobre la validación cruzada. Da "ninguno" en la base y en las tres variantes, y lo comprobé en las tablas.
- **Decisión 3:** las conclusiones incluyen las métricas, la importancia, la sensibilidad, las ablaciones de la fase 7 y las cuatro limitaciones exigidas. También el supuesto de la ventana `anomaly`, las ventanas simultáneas y que la turbina 6 es posterior a todo `train_validacion`.

**Sensibilidad:**
- `probas_validacion` usa `cross_validate(..., error_score="raise")`.
- Los 81 runs (9 padres con 8 hijos cada uno) llevan `fase = "8"`, `conjunto = validacion_cruzada` y `elegida = no`, el umbral de `models/` y ningún modelo guardado.
- La PR-AUC media de `arbol_d3_h5000_val_sin_conflictos` en MLflow (0,0658) coincide con el notebook.
- Las 2.618 filas solo se analizan (la fase dice "se analizan"): 4 × 2.618 = 10.472 filas evaluadas.

**Importancia:**
- Las descripciones salen de `feature_description.csv`.
- La permutación se hace sobre la validación de cada ajuste, con modelos entrenados solo con su train (`importancia_por_ajuste`), y se contrasta con la impureza de los modelos finales.

**Cifras del informe, del notebook y del README frente a MLflow:**
- Las 123 métricas de `test_final` cuadran con la celda 16, con la tabla 7.5 y con el `README.md`. VN+FP+FN+VP = 188.263; positivos = 9.217.
- Las cifras de validación del informe (7.1 a 7.4) cuadran con las salidas de las celdas 3 a 13.

**Escritura:**
- El evaluador escribió `src/evaluation.py` (22:16), `notebooks/04_evaluacion.ipynb`, `README.md`, su informe, `mlflow.db` y `mlartifacts/`. Más `src/__pycache__`, efecto de importar.
- Los cambios de las 21:39 en `src/tracking.py`, `notebooks/03_modelos.ipynb`, `models/` y `Data/processed/` son anteriores a la fase 8 (la especificación es de las 22:09). Corresponden a los arreglos de `fase_07_revisor_02.md` hechos desde la conversación principal (`scratchpad\fix_c29.py`, 21:39).
- `find Data/raw -newermt 2026-11-27` no devuelve nada.
- `mlruns/1/traces` y `mlflow_subagentes.db` son del tracing de subagentes.

**Otros:**
- Notebook: kernel `python3`, `language_info.version` 3.14.7, 10 celdas de código sin errores.
- El informe sigue la plantilla y cuenta los problemas y lo que no comprobó.

## 5. No pude verificar

- **Que la celda 14 se escribiera antes de abrir el test.** Su texto solo usa cifras de validación, pero no hay copia intermedia del notebook que lo demuestre.
- **Que el test no se cargara con algún comando suelto** fuera de los scripts y de los notebooks:
  - la fecha de último acceso no es fiable (S4 de `fase_07_revisor_02.md`);
  - las pruebas indirectas (un solo run de test, la fecha de modificación y la huella, y que la celda 15 exige los 81 runs, que no existieron hasta las 22:56) son coherentes con una sola apertura.
- **Lo que no reproduje:** el Random Forest, la variante (b) y las importancias por permutación. Revisé su código y la coherencia de las cifras.
- **Las gráficas:** no las miré.
- **Las métricas del test:** solo las comprobé contra el run `test_final`, por indicación expresa.

## Conclusión

**La fase 8 cumple la especificación y no tiene fugas. Puede darse por cerrada, y con ella el proyecto**, después de corregir la redacción de A1 a A3, y si se quiere también A4. Son cambios en celdas de markdown del notebook 04, en el `README.md` y en un anexo fechado del informe 08. No requieren reejecutar ni abrir el test.

## Decisiones para el usuario

1. **Correcciones de redacción** (A1, A2, A3, y opcionalmente A4 y S2): autorizarlas y decidir quién las hace (agente principal o evaluador). Afectan a la celda 17, a la celda 14 y al `README.md`, y no tocan el código ni el test.
2. **Turbina 14** (pregunta 1 del evaluador): recomiendo (a) más (c), con la hipótesis estacional de S1 analizada solo en validación. La opción (b) supone volver a abrir el test.
3. **Lectura oficial de la sensibilidad** (A5): (a), (b) o las dos. Y si se precisa en la tarea 3 de la fase 8.
4. **Falsas alarmas** (pregunta 2 del evaluador): dejarlo como conclusión. Cualquier umbral nuevo (por ejemplo, con una tasa máxima de falsas alarmas) sería trabajo futuro y no se podría evaluar con este test.
5. **Reejecución del notebook 04** (pregunta 3 del evaluador): aceptar que la celda 15 se pare, o que muestre las métricas leídas de `test_final` sin abrir el test.
6. **Especificaciones:** actualizar el apartado 9 (estado de las fases 6 a 8) y la sección "Funciones de `src/`" de la fase 8 (S5).

**Archivos relevantes:**
- `notebooks/04_evaluacion.ipynb` (celdas 14 y 17)
- `README.md` (línea 52)
- `src/evaluation.py`
- `docs/informes/fase_08_evaluador_01.md`
- Mis scripts: `C:\Users\Usuario\AppData\Local\Temp\claude\0e7b2f0e77795aaf\4b98ebbc-95e0-463e-8b95-afecb90658e6\scratchpad\rev08\mlf.py` y `C:\Users\Usuario\AppData\Local\Temp\claude\0e7b2f0e77795aaf\4b98ebbc-95e0-463e-8b95-afecb90658e6\scratchpad\rev08\repro.py`
