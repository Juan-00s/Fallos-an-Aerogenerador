# Detección de fallos en aerogeneradores

Proyecto de refuerzo del curso de ML y Data Science (árboles de decisión y ensembles). Es un clasificador binario sobre datos SCADA del dataset **CARE to Compare** (parque eólico B, Fraunhofer IEE) que intenta avisar **antes** de una avería. Cada lectura cubre 10 minutos y se etiqueta como fase anómala previa a un fallo (1) o funcionamiento normal (0).

Se comparan tres modelos de scikit-learn con los mismos datos y las mismas métricas: un árbol de decisión (baseline), un Random Forest y un `HistGradientBoostingClassifier`.

**Resultados en una página:** `reports/dashboard.html` (abrir en el navegador; no necesita conexión).

**Datos:** no están en el repositorio (1,5 GB). Se descargan del dataset CARE to Compare (Fraunhofer IEE) y se colocan en `Data/raw/` (parque B). Los derivados de `Data/processed/` se regeneran con los notebooks 01 y 02.

## Estructura

| Carpeta o archivo | Contenido |
|---|---|
| `docs/especificaciones.md` | Especificación global |
| `docs/fases/` | Especificación de cada fase (0 a 8) |
| `docs/informes/` | Informes de los subagentes y de las revisiones |
| `Data/raw/` | Datos originales (solo lectura) |
| `Data/processed/` | Datos limpios, `train_validacion.parquet`, `test.parquet` y la asignación de turbinas |
| `src/` | Código reutilizable: carga, limpieza, división, pipeline, modelos, registro en MLflow y evaluación |
| `notebooks/` | `01_exploracion`, `02_limpieza_y_target`, `03_modelos` y `04_evaluacion` |
| `models/` | Los tres modelos finales (`.joblib`), cada uno con su umbral y sus metadatos (`.json`) |
| `mlartifacts/` | Artefactos de los runs de MLflow (figuras, asignación y modelos). El registro (`mlflow.db`) es local y no está en el repositorio |
| `reports/dashboard.html` | Dashboard con los resultados de la fase 8 |

## Cómo reproducirlo

Entorno conda `Curso_ML_DS` (Python 3.14.7, scikit-learn, pandas y MLflow 3.18). Se ejecuta desde la raíz del proyecto:

```
C:/Users/Usuario/anaconda3/envs/Curso_ML_DS/python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 notebooks/<notebook>.ipynb
```

Para ver los experimentos en la copia local: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, lanzado desde la raíz. `mlflow.db` no se sube al repositorio: las cifras de los runs están en los informes de `docs/informes/`.

**El test ya se ha usado (fase 8, 2026-12-02).** Si se vuelve a ejecutar `04_evaluacion.ipynb`, no se carga `test.parquet`: como ya existe el run de test en MLflow (`test_final`), el notebook muestra las métricas y figuras registradas en él. El detalle está también en `docs/informes/fase_08_evaluador_01.md`.

## Método, resumido

- Solo se usan las 63 variables `_avg`. El `target` sale de la ventana de `event_info.csv`. Los márgenes se excluyen, y en los conflictos de etiqueta prevalece el 1 (fases 2 y 3).
- La división se hace por turbina. El test son las turbinas 0, 6 y 14. Con las 6 turbinas restantes se hace una validación cruzada de 4 particiones y 8 ajustes, en la que cada bloque lleva una turbina de transformador, una de rodamiento y una sana (fase 4).
- Hiperparámetros: los de la PR-AUC media de los 8 ajustes; entre combinaciones empatadas se elige la más simple. Umbral: el de F1 máximo con las predicciones de validación (fases 6 y 7).

## Resultados (fase 8)

| Modelo | PR-AUC validación, media (desv.) | PR-AUC test | ROC-AUC test | Recall test | Precisión test |
|---|---|---|---|---|---|
| Árbol `arbol_d3_h5000` | 0,1018 (0,0338) | 0,1534 | 0,5758 | 0,7773 | 0,0692 |
| Random Forest `rf_n100_d5_h5000` | 0,1195 (0,0229) | 0,1076 | 0,7526 | 0,8620 | 0,0935 |
| Boosting `hgb_lr0.02_i50_d2` | 0,1155 (0,0442) | 0,1291 | 0,7056 | 0,8656 | 0,0885 |

La prevalencia es de 0,060 a 0,075 en la validación y de 0,049 en el test.

- Según el criterio acordado (validación cruzada), **ningún modelo mejora de forma relevante a otro**.
- En la validación, los modelos detectan algo el fallo del rodamiento, pero no el del transformador.
- Dan muchas falsas alarmas: marcan del 40 % al 51 % de las filas de la turbina sana del test.
- Los modelos usan la temperatura exterior, pero la evidencia es mixta: pesa mucho por impureza y de forma inestable por permutación (en el RF no pesa sola, pero está muy correlacionada con otras temperaturas que sí usa), y quitar el clima no empeora la validación. Puede ser un efecto de estación o de clima que no generaliza, pero no está demostrado. El viento no pesa.
- Sensibilidad a los conflictos de etiqueta (dos lecturas): el orden de los modelos no cambia, pero el punto de trabajo sí. Reentrenando sin los conflictos y con el mismo umbral, el recall de validación cae de 0,44–0,57 a 0,24–0,29.
- Limitaciones: pocas turbinas; la ventana `anomaly` como fase previa al fallo es un supuesto sin confirmar; sin márgenes; el umbral se elige con los modelos de los ajustes.

Detalle completo en `notebooks/04_evaluacion.ipynb` y en `docs/informes/fase_08_evaluador_01.md`.
