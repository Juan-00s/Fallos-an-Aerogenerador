# Informe: fase 05, modelador, ejecución 02

**Fecha:** 2026-11-26
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md` (apartado 3), `docs/fases/fase_03_limpieza.md` (decisión 7), `docs/fases/fase_05_pipeline.md` (decisiones 1 a 4 corregidas), `docs/fases/fase_07_modelos.md` (ablación). Contexto: `fase_05_modelador_01.md` y `fase_05_revisor_01.md`.

## 1. Objetivo y alcance
Ajustar la fase 5 tras la revisión: `status_type_id` fuera del pipeline por defecto y opcional (one-hot) con `con_estado`, fallar pronto, sugerencias del revisor y notebook reejecutado con el kernel del entorno. No se entrenó ningún modelo, no se tocó `test.parquet` y no se escribió en `Data/` ni en `models/`.

## 2. Qué hice
- `src/pipelines.py` (reescrito):
  - `COLUMNAS_ENTRADA` = 63 sensores; nueva `COLUMNAS_ENTRADA_CON_ESTADO` (64); `COLUMNAS_PROHIBIDAS` igual que antes. Al importar se ejecuta `comprobar_sin_identificadoras(COLUMNAS_ENTRADA_CON_ESTADO)`.
  - `con_estado=False` en `separar_x_y`, `construir_preprocesador`, `construir_pipeline` y `comprobar_ajuste`. Con estado: `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` sin escalar.
  - Nuevas: `columnas_entrada`, `comprobar_estado_completo`, `comprobar_datos_ajuste`, `ajustar_pipeline` (comprueba y hace `fit`), `nombres_esperados`, `contar_codigos_no_vistos`, `comprobar_indices`.
  - `nombres_columnas_salida` no cambia de código, ahora devuelve p. ej. `status_type_id_0`. `comprobar_ajuste` compara los nombres con los esperados (sensores + categorías aprendidas) y, con estado, que las categorías sean exactamente los códigos del train.
  - `guardar_pipeline` rechaza rutas con `raw` (mismo criterio que `division.guardar_asignacion`, con `CARPETA_RAW` de `preprocessing`). Mensaje de `comprobar_columnas` sin "..." fijo.
- `notebooks/03_modelos.ipynb`: sección de la fase 5 con pipeline por defecto y variante con estado, 8 ajustes en ambas, joblib comparando todas las filas y lo aprendido, casos de prueba sintéticos, `PROJECT_ROOT / CARPETA_MODELOS`. Se editó con la herramienta de notebooks y se ejecutó con el comando del apartado 3.
- `src/preprocessing.py` **no se modificó**: el comentario de la línea 44 ("no entra en el baseline (decisión 7); se probará como ablación en la fase 7") sigue siendo exacto y coherente con la decisión 7 de la fase 3.

## 3. Decisiones y por qué (elecciones propias menores)
- Nombres de salida del one-hot: `status_type_id_<código>` (el estándar de scikit-learn sin prefijo de transformador).
- La comprobación de sensores vacíos va **antes** del `fit` (`ajustar_pipeline`), y `comprobar_ajuste` además verifica tras el `fit` que las columnas de salida son exactamente las esperadas. Quien llame a `construir_pipeline().fit` directamente no está protegido: en las fases 6 y 7 hay que usar `ajustar_pipeline`.
- Un código de estado no visto no falla (decisión 4); se cuenta con `contar_codigos_no_vistos` y sus columnas one-hot quedan a cero. `comprobar_ajuste` lo informa como `estado_no_visto_val`.
- `comprobar_indices` usa `COLUMNA_TURBINA` de `division` (nueva dependencia `pipelines` -> `division`, sin ciclo).
- No añadí `src/__init__.py` (sugerencia menor del revisor, fuera del encargo).

## 4. Problemas
- Un primer intento de reescribir el archivo con un script en heredoc falló por sintaxis de la shell; no escribió nada. Se hizo con la herramienta de escritura.
- El notebook traía guardada una salida de error antigua (NameError) en la última celda; desaparece al reejecutar.

## 5. Desviaciones respecto a la especificación
Ninguna. Nota: el kernel guardado en el notebook es `python3` / "Python 3 (ipykernel)" (el nombre que usan los tres notebooks), no un kernel con nombre propio; lo que garantiza el intérprete es el comando del apartado 3.

## 6. Qué no pude comprobar
- El pipeline con un estimador al final (fases 6 y 7), ni su guardado en `models/`.
- Si el test tiene códigos de estado no vistos (no se mira, a propósito; pendiente de la fase 8).
- Con qué kernel abre el usuario el notebook en JupyterLab.

## 7. Cifras clave (salidas del notebook ejecutado)
- Kernel: `metadata.language_info.version` = **3.14.7** (el del entorno).
- `train_validacion`: 367.487 x 72, 24.772 positivos. X por defecto: 63 columnas; con estado: 64 de entrada y **67 de salida** (63 sensores + `status_type_id_0`, `_1`, `_4`, `_5`).
- 8 ajustes, por defecto y con estado: todas las comprobaciones pasan (medianas y medias = cálculo a mano sobre train, transformar la validación no reajusta, one-hot con los códigos {0, 1, 4, 5} del train en los 8). NaN tras transformar: 0 en train y 0 en validación. NaN antes: 256 a 2.289 celdas por bloque. Medianas de validación distintas de las de train: 58 a 61 sensores. Códigos no vistos en validación: 0 en los 8 ajustes.
- Ajuste sobre todo `train_validacion`: media máx |.| 6,26e-15, desviación 1,0000014; filas por código: 0: 336.034, 1: 16.111, 4: 1.555, 5: 13.787; cada fila tiene un único 1; sensores idénticos en ambas variantes.
- joblib (ambas variantes): salida idéntica en las 367.487 filas y medianas, medias y escalas idénticas.
- Casos de prueba sintéticos, todos con `ValueError` claro: sensor vacío en el ajuste; 3 NaN en `status_type_id` con estado (sin estado el mismo dato pasa); `idx_train`/`idx_val` solapados (50 filas); misma turbina (la 2) en train y validación con filas distintas; falta un sensor; guardar dentro de `Data/raw` (comprobado después que no se creó ninguna carpeta). Código 3 en 7 filas: no falla, 7 contadas, 7 filas con el one-hot a cero.
- `models/` vacío y `Data/raw` sin carpeta nueva.

## 8. Propuestas de cambio en la especificación
- `fase_05_pipeline.md`: la tabla de funciones debe añadir `columnas_entrada`, `comprobar_estado_completo`, `comprobar_datos_ajuste`, `ajustar_pipeline`, `nombres_esperados`, `contar_codigos_no_vistos`, `comprobar_indices`; y quitar "(pendiente de ajustar)" y el estado "pendiente".
- Tabla de notebooks y apartado 9: `03_modelos.ipynb` cubre las fases 5, 6 y 7; marcar la fase 5 como hecha.
- Fase 7: indicar que la ablación usa `con_estado=True` y `ajustar_pipeline`.

## 9. Preguntas para el usuario
Ninguna que bloquee. Opcional: si quiere un kernel con nombre propio para evitar la ambigüedad de los dos `python3`, sigue siendo la decisión 1 del revisor.
