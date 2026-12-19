# Informe: fase 05, modelador, ejecución 01

**Fecha:** 2026-11-26
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_04_division.md`, `docs/fases/fase_05_pipeline.md` (decisiones del usuario de 2026-11-26) y, como contexto, `docs/informes/fase_04_revisor_01.md`.

## 1. Objetivo y alcance
Construir el pipeline de preparación (mediana + `StandardScaler` sobre sensores, `status_type_id` como variable) ajustable solo con train, y comprobarlo con los 8 ajustes de validación cruzada. No se entrenó ningún modelo. No se cargó ni transformó `test.parquet`.

## 2. Qué hice
- `src/pipelines.py` (nuevo). Constantes: `COLUMNAS_SENSORES` (= `preprocessing.FEATURES`), `COLUMNAS_ENTRADA` (63 + `status_type_id`), `COLUMNAS_PROHIBIDAS` (= `COLUMNAS_NO_VARIABLES` menos `status_type_id`, sin duplicar listas). Funciones: `comprobar_columnas`, `comprobar_sin_identificadoras`, `separar_x_y`, `construir_preprocesador`, `construir_pipeline(estimador=None)` (el estimador queda como paso final `"modelo"`), `nombres_columnas_salida`, `guardar_pipeline`/`cargar_pipeline` (joblib, por defecto `models/`), `comprobar_ajuste` (ajusta con `idx_train` y verifica).
- `notebooks/03_modelos.ipynb` (nuevo), sección de la fase 5, ejecutado con salidas; solo llama a `src/`. Se generó con `nbformat` y se ejecutó con `nbconvert`.
- No se guardó nada en `models/` (el ida y vuelta de joblib se probó en una carpeta temporal). No se tocó `Data/`.

## 3. Decisiones y por qué
Elección propia: **`status_type_id` pasa tal cual (`passthrough`), sin escalar ni codificar.**
- Es un código de estado con 4 valores en `train_validacion` (0: 336.034 filas, 1: 16.111, 5: 13.787, 4: 1.555) y **sin NaN** (comprobado).
- Los árboles parten por umbral: el escalado no cambia nada y el valor original se lee directamente en el árbol y en la importancia de variables (fase 7, riesgo de atajo).
- One-hot habría cambiado el número de columnas y repartido su importancia en varias; con 4 niveles (y un árbol que puede aislar cada código con dos cortes) no compensa. Se acepta que el orden numérico del código no tiene significado físico.
- Otras elecciones menores: `remainder="drop"` (cualquier columna extra se descarta); salida en DataFrame con los nombres originales; `separar_x_y` devuelve solo las 64 columnas de entrada, en orden fijo.

## 4. Problemas
- Una orden mía con `python -` + heredoc + `</dev/null` dejó un intérprete esperando entrada; lo cerré con `kill`. No escribió nada.
- `nbconvert` ejecutó el notebook con el kernel `python3` por defecto, que es el **Python 3.13.5 del sistema** (el notebook no guarda `kernelspec`), no el del entorno `Curso_ML_DS` (3.14.7). Ambos tienen scikit-learn 1.9.0 y pandas 3.0.x (3.0.3 el sistema, 3.0.5 el entorno). Los resultados idénticos con el entorno sí se obtuvieron con un script equivalente (ver cifras). Conviene reejecutar el notebook desde JupyterLab con el kernel del entorno.
- `nbconvert` imprimió que la tarea terminó con código 143: es el `kill` al intérprete colgado, no el notebook, que se grabó correctamente.

## 5. Desviaciones respecto a la especificación
Ninguna. Nota: la tabla de `src/` de la especificación y el cuadro de notebooks dicen que `03_modelos.ipynb` es de las fases 6 y 7; ahora también contiene la 5 (lo pedía el encargo).

## 6. Qué no pude comprobar
- El pipeline nunca se ha probado con un estimador al final (fases 6 y 7), solo el preprocesador.
- No se comprobó con el test (a propósito). Códigos de `status_type_id` no vistos en train (p. ej. 2 o 3) pasarían sin error, porque es `passthrough`; no sé si el test los tiene y no lo he mirado.
- No se ejecutó el notebook con el kernel del entorno (ver apartado 4).

## 7. Cifras clave
Todas de `comprobar_ajuste` sobre `train_validacion.parquet` (367.487 filas, 72 columnas, 24.772 positivos) y los 8 ajustes de `pares_validacion_cruzada` (notebook y script con el intérprete del entorno dan lo mismo):
- X tiene 64 columnas, en el orden esperado en los 8 ajustes; sin ninguna de las 8 columnas prohibidas (`time_stamp`, `asset_id`, `id`, `train_test`, `event_id`, `target`, `zona`, `conflicto_etiqueta`).
- Medianas y medias aprendidas = las calculadas a mano sobre el bloque de train (diferencia 0 en medianas, < 1e-9 en medias) en los 8 ajustes.
- Las medianas del bloque de validación difieren de las aprendidas en 58 a 61 de los 63 sensores, según el ajuste: lo aprendido es de train, no de validación.
- Transformar la validación no cambia medianas, medias ni escalas aprendidas (8 de 8).
- NaN antes de transformar: 259 a 2.289 celdas en train y 256 a 2.286 en validación (las 2.2xx corresponden al bloque con la turbina 5); tras transformar: 0 en train y 0 en validación en los 8 ajustes.
- Ajuste sobre todo `train_validacion`: 64 columnas, 0 NaN, `status_type_id` idéntico al original, medias de sensores ~0 (máx. |media| 6,3e-15) y desviación 1,0000014; ida y vuelta joblib idéntica.
- Tamaños de los ajustes (train / validación): de 175.750 a 191.737 filas.

## 8. Propuestas de cambio en la especificación
- Actualizar la tabla de notebooks: `03_modelos.ipynb` cubre las fases 5, 6 y 7.
- Rellenar en `fase_05_pipeline.md` la sección "Funciones de `src/`" con las de este informe.

## 9. Preguntas para el usuario
1. ¿Confirmas que `status_type_id` pase sin escalar ni codificar (elección propia, apartado 3)?
2. Escalar sensores para árboles es inocuo pero cambia las unidades de los umbrales mostrados al visualizar el árbol (fase 6). ¿Quieres mantenerlo así (decisión ya tomada) o desescalar solo para dibujar? No bloquea nada.
