# Informe: fase 05, modelador, ejecución 03

**Fecha:** 2026-11-28
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md` (apartados 3, 6 y 12), `docs/fases/fase_05_pipeline.md` (decisión 5), `docs/informes/fase_05_modelador_02.md` y `docs/informes/fase_05_revisor_02.md` (aviso A1).

## 1. Objetivo y alcance
Decisión 5 del usuario: la comprobación de los datos de ajuste pasa a ser el primer paso del pipeline, para proteger cualquier ajuste (`.fit` directo, `cross_validate`, `GridSearchCV`). No se entrenó ningún modelo del proyecto, no se cargó `test.parquet`, no se escribió en `Data/` ni en `models/` (sigue vacía).

## 2. Qué hice
- `src/pipelines.py`:
  - Nueva clase `ValidadorDatosAjuste(BaseEstimator, TransformerMixin)` con parámetro `con_estado`. Su `fit` llama a `comprobar_datos_ajuste` (que a su vez usa `comprobar_estado_completo`); `transform` devuelve `X` sin cambios. Falla con `ValueError` si `X` no es un DataFrame.
  - `comprobar_datos_ajuste(X, con_estado=None)`: nuevo parámetro. `None` mantiene el comportamiento anterior (mira el estado si la columna está en `X`); el validador pasa su `con_estado` explícito.
  - `construir_pipeline`: pasos `validador` -> `preprocesador` -> (`modelo`).
  - `ajustar_pipeline`: queda como envoltorio de `pipeline.fit`; si el pipeline no tiene paso `validador`, llama antes a `comprobar_datos_ajuste`.
  - `nombres_columnas_salida`, `nombres_esperados`, `contar_codigos_no_vistos` y `comprobar_ajuste` no se han tocado; siguen funcionando porque usan `named_steps["preprocesador"]`.
- `notebooks/03_modelos.ipynb`: texto de introducción actualizado, nueva sección "El validador, primer paso del pipeline" (markdown y una celda de código). Ejecutado con el comando del apartado 3: `language_info.version` = 3.14.7, kernel `python3`, contadores 1 a 6, sin salidas de error.

## 3. Decisiones y por qué
- Con `con_estado=False` el validador no mira el estado, aunque la columna venga en `X` con NaN: el preprocesador la descarta (`remainder="drop"`) y fallar sería un falso positivo. Comprobado: `construir_pipeline().fit` con NaN en esa columna ajusta y da 63 columnas.
- El validador solo actúa en `fit`: transformar validación o test no lo dispara (un sensor vacío en un bloque de predicción no es un problema de ajuste).
- `ajustar_pipeline` conserva una red de seguridad para pipelines montados a mano sin validador.
- No añadí `get_feature_names_out` al validador (no lo pedía el encargo); `pipeline[:-1].get_feature_names_out()` no funciona, hay que usar `nombres_columnas_salida`.

## 4. Problemas
- Ejecuté por error un `python` (el del sistema, 3.13, sin argumentos) en una llamada de shell mal escrita; abrió un REPL que se quedó colgado (tarea de fondo `b3pn2v4mf`, posible PID 24612). No escribe nada. Intenté cerrarlo con `taskkill` y el permiso se denegó. **Queda un intérprete abierto que conviene cerrar.** Además esa llamada abortó una copia de seguridad del `pipelines.py` anterior, así que la comparación "antes/después" se hizo contra el preprocesador solo (equivalente al pipeline anterior) y contra las cifras del notebook previo.
- Con el `error_score` por defecto de scikit-learn, `cross_validate` y `GridSearchCV` no propagan el `ValueError` del validador: si TODOS los ajustes fallan lanzan un `ValueError` genérico ("All the N fits failed") con el traceback y el mensaje del validador dentro. Con `error_score="raise"` sale el mensaje limpio. No probé el caso en que falla solo un pliegue (lo previsible es un aviso y puntuación NaN en ese pliegue; no lo comprobé). Recomiendo usar `error_score="raise"` en las fases 6 y 7.

## 5. Desviaciones respecto a la especificación
Ninguna. La tabla de funciones de `fase_05_pipeline.md` no menciona `ValidadorDatosAjuste` (ver apartado 8).

## 6. Qué no pude comprobar
- Fallo parcial (un solo pliegue con sensor vacío) en `cross_validate`/`GridSearchCV`.
- El pipeline con un modelo real (fases 6 y 7); solo se probó con `DummyClassifier`, como prueba técnica.

## 7. Cifras clave
Script temporal fuera del proyecto, con `</dev/null`, y notebook reejecutado; ambos coinciden.
- `construir_pipeline().fit` con `sensor_3_avg` vacío (3.000 filas): `ValueError` "Sensores sin ningún valor observado ... ['sensor_3_avg']".
- `construir_pipeline(con_estado=True).fit` con 3 NaN en `status_type_id`: `ValueError` "'status_type_id' tiene 3 valores NaN".
- `cross_validate` (cv=3) y `GridSearchCV` (2 candidatos x 3 pliegues) con `DummyClassifier` y un sensor vacío: fallan ("All the 3 fits failed" / "All the 6 fits failed"); con `error_score="raise"`, el mensaje del validador. Con datos buenos funcionan (`cross_validate` 0,5 / 0,5 / 0,5; `GridSearchCV` con 4 candidatos, 12 ajustes).
- `clone` conserva los pasos y crea un validador nuevo; `get_params` da `validador__con_estado`; `set_params(validador__con_estado=False)` funciona; joblib ida y vuelta: mismos pasos y misma salida (5.000 filas), y el pipeline cargado sigue fallando con un sensor vacío.
- Datos reales, 8 ajustes, dos variantes: la salida de train y de validación es idéntica (`DataFrame.equals`) a la del preprocesador ajustado solo, sin validador. Columnas 63 (defecto) y 67 (con estado) en los 8; `nan_train` y `nan_val` = 0; `nan_train_antes` 256 a 2.289; medianas de validación distintas en 58, 58, 61, 61, 60, 60, 58, 58 sensores; `transformar_val_no_reajusta` y `orden_ok` verdaderos; códigos de estado no vistos 0. Son las mismas cifras de la ejecución anterior.
- Todo `train_validacion`: 63 y 67 columnas; media máxima absoluta 6,2578e-15; desviación entre 1,0000013606 y 1,0000013606; 0 códigos no vistos.

## 8. Propuestas de cambio en la especificación
- En la tabla de funciones de `fase_05_pipeline.md`: añadir `ValidadorDatosAjuste`; cambiar `construir_pipeline` a "validador, preprocesador y modelo opcional"; `ajustar_pipeline` ya no es obligatorio (quitar "Todo ajuste debe pasar por aquí"); `comprobar_datos_ajuste(X, con_estado=None)`. Pasar el estado de la fase a "hecha, decisión 5 aplicada".
- Fases 6 y 7: recomendar `error_score="raise"` en `cross_validate`/`GridSearchCV`.

## 9. Preguntas para el usuario
1. Cerrar el intérprete colgado (ver apartado 4).
2. Confirmar si se acepta `error_score="raise"` como norma para las fases 6 y 7.
