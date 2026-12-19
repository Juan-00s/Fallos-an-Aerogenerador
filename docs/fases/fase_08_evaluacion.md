# Fase 8: evaluación y test final

**Estado:** hecha (2026-12-02); el test se usó ese día (run `test_final`). Revisada sin críticos (`docs/informes/fase_08_revisor_01.md`). Correcciones A1 a A3 aplicadas el 2026-12-19; lectura de la sensibilidad decidida (ver abajo). Decisión 3 del 2026-12-10 implementada el 2026-12-19 (`tracking.run_test_existente`, `evaluation.tablas_test_registrado`). Segunda revisión (`docs/informes/fase_08_revisor_02.md`) sin críticos; avisos B1 a B7 y sugerencias S1, S2 y S5 aplicados el 2026-12-19. **Fase cerrada.**
**Subagente responsable:** `evaluador`.
**Notebook:** `notebooks/04_evaluacion.ipynb`.
**Lee primero:** `docs/especificaciones.md`, `docs/fases/fase_04_division.md` (reglas de división) y `docs/fases/fase_07_modelos.md`.

## Objetivo

Evaluar los tres modelos, interpretar qué variables usan, comprobar la robustez de las conclusiones y abrir el test **una sola vez**.

## Entradas y salidas

| | |
|---|---|
| Entrada | Los modelos de `models/`, los conjuntos de la fase 4 y las métricas de validation |
| Salida | `src/evaluation.py` con métricas y gráficas, el notebook 04 con los resultados y las conclusiones del proyecto |

## Tareas

1. **Métricas finales** de los tres modelos: precisión, *recall*, F1, matriz de confusión y curva Precision-Recall (principal), con la ROC como complemento.
2. **Importancia de variables.** Se interpreta con `feature_description.csv`. Candidatas a mirar, sin darlas por buenas: temperaturas del transformador (`sensor_40` a `sensor_47`) y del rodamiento del rotor (`sensor_51`, `sensor_52`). Las importancias por impureza de los árboles pueden sesgarse con variables correlacionadas: conviene contrastarlas con la importancia por permutación sobre validation.
3. **Comprobación de sensibilidad, sobre la validación cruzada** (el test no tiene ningún instante afectado, ver fase 4). Repetir la evaluación de los 8 ajustes quitando los instantes con `conflicto_etiqueta = True` (9.356 instantes, turbinas 7 y 13) y comparar los resultados. Sirve para saber cuánto dependen las conclusiones de la decisión de que prevalezca `target = 1`. Se analizan también las 2.618 filas de la turbina 13 posteriores al fallo (fase 3, decisión 11).
4. **Test final**, abierto una sola vez.

## Lo que ya sabemos que afecta a esta fase

- **Pocas turbinas con anomalía** (6): las métricas son inestables y conviene mostrarlas por turbina, además de en conjunto.
- **Dos tipos de fallo** mezclados (3 de transformador y 3 de rodamiento): analizar si el modelo detecta mejor uno que otro.
- **Sin márgenes**, el modelo no se enfrenta a la frontera de la anomalía, y la evaluación es algo más fácil que en una turbina real (ver fase 2).
- **Falsas alarmas:** las turbinas 0, 2 y 5 y los eventos `normal` solo tienen negativos, y miden cuántas falsas alarmas da el modelo. En mantenimiento predictivo, una falsa alarma es una revisión innecesaria de una turbina, y más aún si es offshore.
- **Ventanas de avería simultáneas** (limitación aceptada, ver fase 4): las ventanas de las turbinas 14 y 7, y las de la 12 y la 13, coinciden en el tiempo. Revisar el peso del viento y la temperatura exterior en la importancia de variables, y citarlo en las conclusiones.
- **Supuesto sin confirmar:** que la ventana `anomaly` sea la fase previa al fallo. Hay que dejarlo escrito en las conclusiones.

## Decisiones por tomar

1. Cómo se agrupan los resultados por turbina y por tipo de fallo.
2. Qué se considera una mejora relevante entre modelos, dada la variabilidad por pocas turbinas.
3. Qué se incluye en las conclusiones y en la presentación final.

## Decisiones tomadas (usuario, 2026-12-02)

1. **Agrupación:** los resultados (validación y test) se dan en conjunto, por turbina (incluidas las falsas alarmas de las turbinas que solo tienen negativos) y por tipo de fallo (transformador frente a rodamiento).
2. **Mejora relevante:** se decide solo en la validación cruzada (8 ajustes). Un modelo mejora a otro si la diferencia emparejada media de PR-AUC es mayor que su desviación entre ajustes y está a favor en al menos 6 de los 8. El test (3 turbinas) es descriptivo y no decide.
3. **Conclusiones:** métricas, importancia de variables, comprobación de sensibilidad, las ablaciones de la fase 7 (como análisis informativo) y las limitaciones (ventanas de avería simultáneas, el supuesto de la ventana `anomaly`, la falta de márgenes y el umbral elegido con los modelos de los ajustes). La presentación final se deja para después.

## Decisiones tomadas (usuario, 2026-12-10, tras `docs/informes/fase_08_revisor_01.md`)

1. **Turbina 14:** la detección del transformador en el test, que no se da en la validación, queda como hipótesis en las conclusiones (posible atajo por la ventana simultánea con la turbina 7). No se analiza más y no se vuelve a abrir el test.
2. **Falsas alarmas:** quedan como conclusión. Un umbral con otro criterio (por ejemplo, una tasa máxima de falsas alarmas) sería trabajo futuro y no se podría evaluar con este test.
3. **Reejecución del notebook 04:** si ya existe el run de test, la celda del test no carga `test.parquet` y muestra las métricas leídas del run `test_final` de MLflow.

## Decisiones tomadas (usuario, 2026-12-19)

1. **Sensibilidad a los conflictos:** las dos lecturas son oficiales: (a) quitarlos solo de la validación y (b) quitarlos de train y validación y reentrenar. Las conclusiones dicen que el orden de los modelos no cambia, pero el punto de trabajo (el umbral) sí depende de esa decisión.
2. **Avisos A1 a A3 del revisor:** se aplican a la celda 17 del notebook 04 y al `README.md` (solo redacción).
3. **Segunda revisión:** se aplican B1 a B7 (redacción del notebook 04, `README.md`, `reports/dashboard.html` y esta especificación) y S1 (`tablas_test_registrado` falla si faltan métricas o turbinas).

## Reglas y avisos técnicos

- **Registro en MLflow** (apartado 14 de `docs/especificaciones.md`): el test se registra en un único *run* con `conjunto = test`. Antes se comprueba que no existe ya ningún *run* de test.

- **El test se usa una sola vez.** Si se repite la evaluación sobre él para ajustar algo, deja de ser test.
- El umbral de decisión se elige con validation, nunca con test.
- No se reentrena nada tras ver el test.
- El `evaluador` solo escribe en `src/evaluation.py`, en el notebook 04, en MLflow, en `docs/informes/` y en `README.md`.
- **`error_score="raise"`** en toda validación cruzada o búsqueda con scikit-learn, también en la comprobación de sensibilidad.
- **La comprobación de sensibilidad se registra en MLflow**, con las etiquetas `fase = "8"` y `conjunto = validacion_cruzada`.
- **Antes de cargar `test.parquet`** se comprueba con `src/tracking.py` que no existe ningún *run* de test (apartado 14).

## Funciones de `src/`

En `src/evaluation.py`:

| Grupo | Funciones |
|---|---|
| Carga de modelos | `parametros_rejilla`, `cargar_modelos_finales` |
| Probabilidades de validación | `probas_validacion`, `reales_validacion`, `comprobar_frente_a_registro` |
| Métricas por grupo | `tabla_larga`, `metricas_grupo`, `metricas_por_grupo`, `pr_auc_tipo_frente_negativos`, `resumen_por_grupos` |
| Mejora relevante | `veredicto_mejora`, `tabla_mejoras` |
| Importancia de variables | `grupo_fisico`, `anotar_importancias`, `importancia_por_grupo_fisico` |
| Sensibilidad | `mascara_conflictos`, `mascara_postfallo`, `quitar_de_validacion`, `datos_sin`, `probas_reentrenando_sin`, `tabla_pr_auc`, `comparar_variante`, `tasa_alarmas_postfallo`, `registrar_sensibilidad` |
| Test | `evaluar_test`, `metricas_test_planas`, `figuras_test`, `parametros_test` |
| Test ya registrado (reejecución sin abrir el test) | `tablas_test_registrado`, `mostrar_png` |

En `src/tracking.py`, para la reejecución: `run_test_existente` y `figuras_run`.

## Criterios de terminado

- Métricas finales y gráficas generadas para los tres modelos.
- Importancia de variables interpretada con `feature_description.csv`.
- Comprobación de sensibilidad realizada y comentada.
- Test final evaluado una sola vez.
- Conclusiones y limitaciones escritas.
- `README.md` del proyecto actualizado.
- El informe del subagente está redactado.
