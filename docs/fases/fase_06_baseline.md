# Fase 6: baseline (árbol de decisión)

**Estado:** hecha (2026-11-29). Revisada (`docs/informes/fase_06_revisor_01.md`).
**Subagente responsable:** `modelador`.
**Notebook:** `03_modelos.ipynb`.
**Lee primero:** `docs/especificaciones.md`, `docs/fases/fase_04_division.md` y `docs/fases/fase_05_pipeline.md`.

## Objetivo

Entrenar un árbol de decisión regularizado como referencia, para saber si los modelos más complejos de la fase 7 aportan algo.

## Entradas y salidas

| | |
|---|---|
| Entrada | Los conjuntos de las fases 4 y 5 |
| Salida | Un modelo guardado en `models/` y sus métricas sobre validation |

## Modelo

`DecisionTreeClassifier` de scikit-learn:

- Criterio Gini.
- Regularizado con `max_depth` y `min_samples_leaf`.
- `class_weight="balanced"`, por el desbalance de clases.

## Lo que ya sabemos que afecta a esta fase

- La prevalencia de positivos es del **6,12 %**. Un modelo que dijera siempre 0 tendría una exactitud cercana al 93,9 %, y no detectaría nada: por eso la exactitud no sirve como métrica principal.
- Hay muy pocas turbinas con anomalía (6), así que las métricas serán inestables y conviene tenerlo presente al compararlas.

## Métricas

Las mismas para todos los modelos:

- Precisión (*precision*), *recall* y F1.
- Matriz de confusión.
- **Curva Precision-Recall como métrica principal**; la curva ROC como complemento.
- El umbral de decisión se elige con el validation set, no con el test.

## Decisiones tomadas (usuario, 2026-11-28)

1. **Rejilla de hiperparámetros:** `max_depth` en {3, 5, 7, 10} y `min_samples_leaf` en {200, 1.000, 5.000}: 12 combinaciones, cada una evaluada en los 8 ajustes de la validación cruzada (96 entrenamientos). Motivo de las hojas grandes: las filas contiguas (cada 10 minutos) son casi idénticas, y una hoja de 50 filas (unas 8 horas de una turbina) podría memorizar un trozo de una avería.
2. **Criterio de elección:** la PR-AUC media de los 8 ajustes. Si dos combinaciones quedan prácticamente empatadas, se elige la más simple (menos profundidad y hojas más grandes). El `modelador` informa también de la desviación entre ajustes.
3. **Umbral de decisión:** el que maximiza F1 sobre las predicciones de validación de los 8 ajustes de la combinación elegida, juntas. Se elige solo con validación y se guarda junto al modelo (y en MLflow).
4. **Modelo final del baseline:** la combinación elegida se reentrena con todo `train_validacion` y se guarda en `models/` con su umbral. El test no se toca.

## Decisiones tomadas (usuario, 2026-11-29, tras `docs/informes/fase_06_revisor_01.md`)

5. **Tolerancia de empate (aviso A1):** se ratifica 0,01 en puntos absolutos de PR-AUC media. Dos combinaciones están "prácticamente empatadas" si su PR-AUC media dista de la mejor 0,01 o menos. La elegida sigue siendo `arbol_d3_h5000`. El mismo criterio se usa en la fase 7.

## Reglas y avisos técnicos

- **`error_score="raise"`** (usuario, 2026-11-28): toda búsqueda de hiperparámetros o validación cruzada con scikit-learn (`GridSearchCV`, `cross_validate`, etc.) usa `error_score="raise"`, para que un ajuste fallido muestre el error real (por ejemplo, el del validador de la fase 5) en lugar de un aviso genérico o una puntuación vacía.

- **Registro en MLflow** (apartado 14 de `docs/especificaciones.md`): se crea `src/tracking.py` siguiendo toda la configuración y las reglas del apartado 14 (incluidas las funciones del *run* de test para la fase 8, probadas solo en un almacén temporal) y se registran todas las configuraciones evaluadas (*run* padre por configuración y uno hijo por ajuste), con parámetros, métricas, gráficas, el pipeline y los datos de la ejecución.

- **Dibujo del árbol en unidades reales** (decisión del usuario, 2026-11-26): el modelo trabaja con los sensores escalados, pero al dibujar o describir el árbol los umbrales se pasan a las unidades originales (deshaciendo el `StandardScaler`). Es solo para la lectura: el modelo no se modifica.

- El test no se toca.
- Se usan los mismos datos y las mismas métricas que en la fase 7.
- El pipeline se ajusta solo con train.
- Se guardan el modelo y el pipeline en `models/`.

## Funciones de `src/`

En `src/modelos.py` (construcción de los modelos y los pipelines, rejillas, métricas por ajuste, umbral de F1 máximo, comparación emparejada, importancia por permutación e impureza, y figuras) y `src/tracking.py` (registro en MLflow). La lista completa está en las docstrings de cada módulo.

## Criterios de terminado

- El árbol está entrenado y guardado.
- Las métricas sobre validation están calculadas con el umbral elegido.
- El informe del subagente está redactado.
