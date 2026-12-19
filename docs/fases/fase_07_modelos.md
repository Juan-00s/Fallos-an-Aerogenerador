# Fase 7: Random Forest y boosting

**Estado:** hecha (2026-12-02). Revisada sin críticos (`docs/informes/fase_07_revisor_02.md`).
**Subagente responsable:** `modelador`.
**Notebook:** `03_modelos.ipynb`.
**Lee primero:** `docs/especificaciones.md` y `docs/fases/fase_06_baseline.md`.

## Objetivo

Entrenar un Random Forest y un modelo de Gradient Boosting con los mismos datos y las mismas métricas que el baseline, para compararlos con él.

## Entradas y salidas

| | |
|---|---|
| Entrada | Los conjuntos y el pipeline de las fases 4 y 5, y las métricas del baseline |
| Salida | Dos modelos guardados en `models/` y sus métricas sobre validation |

## Modelos

### Random Forest (`RandomForestClassifier`)

- Bagging de árboles: reduce la varianza del árbol solo.
- `max_features="sqrt"` y `class_weight="balanced_subsample"`.
- Se ajustan `n_estimators`, `max_depth` y `min_samples_leaf`.
- `feature_importances_` ayuda a interpretar el modelo.
- **El OOB score no es fiable aquí**, porque las filas contiguas están muy correlacionadas.

### Boosting

- `GradientBoostingClassifier` (el del curso) o `HistGradientBoostingClassifier` (más rápido con muchas filas).
- Árboles poco profundos: reduce el sesgo.
- Se ajustan `learning_rate`, `n_estimators` y `max_depth`.
- Hay que comprobar en la documentación de la versión instalada de scikit-learn cómo se tratan los pesos de clase en cada uno (`class_weight` o `sample_weight`).

## Lo que ya sabemos que afecta a esta fase

- Con unas 555.000 filas, el tiempo de entrenamiento importa: conviene empezar con pocos árboles y subir.
- Las filas contiguas son muy parecidas, así que una validación sin agrupar por turbina sería optimista (ver fase 4).
- El tipo de fallo mezcla transformador y rodamiento: un modelo puede ser bueno en uno y flojo en el otro.

- **Ventanas de avería simultáneas** (limitación aceptada, ver fase 4): comprobar en la importancia de variables cuánto pesan el viento y la temperatura exterior, y comparar las métricas de las particiones 2 y 3 (turbinas 12 y 13 en bloques distintos) con las de la 0 y la 1.

- **Ablación de `status_type_id`** (fase 3, decisión 7, confirmada por el usuario el 2026-11-26): el mejor modelo se evalúa con y sin `status_type_id` (como categórica nominal, *one-hot*), con la misma validación cruzada, y se comparan las métricas y su importancia, para ver si actúa como atajo. La variante con estado se construye siempre con `construir_pipeline(con_estado=True)`, **nunca** cambiando `validador__con_estado` con `set_params` ni metiéndolo en una rejilla de hiperparámetros: desalinearía el validador y el preprocesador (`docs/informes/fase_05_revisor_03.md`, A1-1).

## Decisiones tomadas (usuario, 2026-11-29)

0. **Se pasa a la fase 7 sin análisis previos.** El peso de la temperatura exterior y del viento se mide aquí, con la importancia de variables y la comparación de particiones que ya pide este documento.
1. **Variante de boosting:** `HistGradientBoostingClassifier`, con `class_weight="balanced"` (se comprueba en la documentación de la versión instalada). **`early_stopping=False`**: con `"auto"` y más de 10.000 filas, el modelo separa filas al azar para su validación interna, y eso incumple la regla 4.
2. **Esquema de validación:** el mismo que en la fase 6. Los mismos 8 ajustes de validación cruzada, la PR-AUC media como criterio y la tolerancia de empate de 0,01, eligiendo la combinación más simple entre las empatadas. Rejillas pequeñas, de 8 combinaciones por modelo (64 entrenamientos por modelo):
   - **Random Forest:** `n_estimators` en {100, 300}, `max_depth` en {5, 10}, `min_samples_leaf` en {1.000, 5.000}. Fijos: `max_features="sqrt"`, `class_weight="balanced_subsample"`, `random_state=42` y `n_jobs` para paralelizar. Más simple = menos árboles, menos profundidad y hojas más grandes.
   - **HistGradientBoosting:** `learning_rate` en {0,05; 0,1}, `max_iter` (equivale a `n_estimators`) en {100, 300}, `max_depth` en {3, 5}. Fijos: `min_samples_leaf=1000`, `class_weight="balanced"`, `early_stopping=False` y `random_state=42`. Más simple = menos iteraciones, menos profundidad y `learning_rate` menor.
3. **Comparación con el baseline:** sobre todo por la PR-AUC (media y desviación entre ajustes), que no depende del umbral. Cada modelo elige su propio umbral de F1 máximo con las predicciones de validación de sus 8 ajustes juntas, como en la fase 6 (decisión 3). Con ese umbral se comparan también la precisión, el recall, el F1 y la matriz de confusión. No se usa el umbral del baseline para los otros modelos, porque las probabilidades de modelos distintos no están en la misma escala.
4. **Modelo final:** como en la fase 6 (decisión 4). La combinación elegida de cada modelo se reentrena con todo `train_validacion` y se guarda en `models/` con su umbral.

## Decisiones tomadas (usuario, 2026-12-01), antes de la fase 8

Responden a las preguntas de `docs/informes/fase_07_modelador_01.md` (apartado 9) y a los avisos de `docs/informes/fase_07_revisor_01.md`.

1. **Rejilla ampliada del boosting**, hacia modelos más simples, porque la combinación elegida estaba en el borde de la rejilla: `learning_rate` en {0,02; 0,05}, `max_iter` en {50, 100} y `max_depth` en {2, 3}. Son 8 combinaciones, 7 nuevas (la de 0,05 / 100 / 3 ya está registrada y no se repite). Los parámetros fijos, los 8 ajustes, la tolerancia de empate de 0,01 y el orden de simplicidad no cambian. Se elige entre todas las combinaciones de las dos rejillas. Si cambia la elegida, se reentrena el modelo final y se sustituye en `models/` (y en MLflow se marca la nueva como `elegida`).
2. **Ablación de `status_type_id` también con el boosting**, con su combinación elegida (tras el punto 1) y el mismo método que la del Random Forest (`construir_pipeline(con_estado=True)`, mismos 8 ajustes, métricas e importancia).
3. **Ablación del clima** en el Random Forest y en el boosting, cada uno con su combinación elegida: se entrena **sin** la temperatura exterior (`sensor_8_avg`) y **sin** los 5 sensores de viento (`sensor_4_avg`, `sensor_6_avg`, `wind_speed_59_avg`, `wind_speed_60_avg`, `wind_speed_61_avg`; `GRUPOS_CLIMA` de `src/modelos.py`), con los mismos 8 ajustes y el umbral propio de F1 máximo. Se compara con la versión con clima ajuste a ajuste (diferencia de PR-AUC por ajuste, media, desviación y ajustes a favor) y por particiones (0 y 1 frente a 2 y 3). Se registra en MLflow como las demás ablaciones, sin modelo guardado. **Es informativa:** no sustituye a los modelos de `models/`. Qué variante va al test lo decide el usuario después de ver el resultado.
4. **Umbral del modelo final** (aviso A1 del revisor, pregunta 4 del modelador): se acepta el procedimiento de las decisiones 3 y 4 tal cual. El umbral elegido con los modelos de los ajustes se aplica al modelo final y se anota como limitación. La diferencia de cortes del boosting final (más de 200.000 filas, submuestra en `_BinMapper`; aviso A2) también se anota como limitación, sin cambiar el binning.
5. **Modelos que pasan a la fase 8:** los tres (árbol baseline, Random Forest y boosting), salvo que el usuario cambie de idea tras la ablación del clima.
6. **Correcciones menores:** los comentarios de `src/modelos.py` del aviso A4 del revisor, y la frase del informe sobre `comparar_con_registro` (aviso A3), que debe decir exactamente qué compara y qué no.
7. **El análisis por turbina y por tipo de avería** (pregunta 6 del modelador) se quiere, pero no en esta fase: se deja para la fase 8, que ya lo prevé (`docs/fases/fase_08_evaluacion.md`, "Lo que ya sabemos" y "Pendiente de decidir", punto 1).

## Decisiones tomadas (usuario, 2026-12-02)

Responden a las preguntas de `docs/informes/fase_07_modelador_02.md` (apartado 9).

1. **Modelos que van al test:** los de `models/`, con clima (árbol baseline, Random Forest `rf_n100_d5_h5000` y boosting `hgb_lr0.02_i50_d2`). Las ablaciones del clima y de `status_type_id` quedan como análisis informativo. No se entrenan ni se guardan variantes sin clima.
2. **Boosting en el borde de la rejilla:** se acepta la elegida `hgb_lr0.02_i50_d2` (`learning_rate` 0,02, `max_iter` 50, `max_depth` 2) tal cual, sin ampliar otra vez la rejilla.
3. **Notebook:** se ejecuta entero `notebooks/03_modelos.ipynb`, con la importancia por permutación recalculada con el boosting nuevo. Al terminar, `models/` debe tener el boosting nuevo y MLflow no debe tener runs duplicados.
4. **Caché y copias:** `Data/processed/fase7_probas/` (probabilidades de validación) y `models/anterior_hgb_lr0.05_i100_d3/` (boosting anterior) se conservan hasta que el revisor termine la fase 7; después se decide si se borran.
5. **Umbral del Random Forest:** se acepta que el umbral de `models/random_forest.json` difiera en 1 ulp del registrado en MLflow tras una reejecución (suma en paralelo de los árboles). No se fija al de MLflow.

## Reglas y avisos técnicos

- **`error_score="raise"`** (usuario, 2026-11-28): toda búsqueda de hiperparámetros o validación cruzada con scikit-learn (`GridSearchCV`, `cross_validate`, etc.) usa `error_score="raise"`, para que un ajuste fallido muestre el error real (por ejemplo, el del validador de la fase 5) en lugar de un aviso genérico o una puntuación vacía.

- **Registro en MLflow** (apartado 14 de `docs/especificaciones.md`): se registran con `src/tracking.py` todas las configuraciones de Random Forest y boosting, y la ablación de `status_type_id`, igual que en la fase 6.

- El test no se toca.
- Mismos datos y métricas que en la fase 6.
- Los hiperparámetros se eligen con validation, no con test.
- Se guardan los modelos en `models/`, para no reentrenarlos.

## Funciones de `src/`

En `src/modelos.py` (construcción de los modelos y los pipelines, rejillas, métricas por ajuste, umbral de F1 máximo, comparación emparejada, importancia por permutación e impureza, y figuras) y `src/tracking.py` (registro en MLflow). La lista completa está en las docstrings de cada módulo.

## Criterios de terminado

- Los dos modelos están entrenados y guardados.
- Sus métricas sobre validation son comparables con las del baseline.
- El informe del subagente está redactado.
