# Informe: fase 03, revisor, ejecución 02

**Fecha:** 2026-11-23
**Especificaciones leídas:** `docs/especificaciones.md`, `docs/fases/fase_03_limpieza.md` y `docs/fases/fase_04_division.md` (para ver qué espera la fase 4). Como contexto, `docs/informes/fase_03_preparador-datos_01.md` y `docs/informes/fase_01-03_revisor_01.md`.
**Material revisado:** `src/preprocessing.py`, `src/data_loading.py`, `notebooks/02_limpieza_y_target.ipynb` (código y salidas guardadas) y `Data/processed/datos_limpios.parquet`. No revisé ningún archivo nuevo de la fase 4.
**Cómo ejecuté:** siempre con `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe -B` y solo leyendo. Los scripts están en el directorio temporal de la sesión, fuera del proyecto: `verif3.py` (recálculo desde los CSV crudos, sin usar `src/`), `cmp3.py` (comparación con el parquet) y `nb02_sin_guardar.py` (las celdas de código 0 a 13 del notebook, sin la 14, que es la que escribe el parquet).

## Veredicto

**Aprobado, con cambios recomendados.** Nada invalida los resultados:
- el parquet coincide celda a celda con mi recálculo independiente desde `Data/raw`;
- no hay fugas de ajuste;
- no se escribió nada en `raw`.

Quedan valores imposibles que ninguna regla cubre ni ninguna decisión acepta (A1 y A2, ver también la pregunta 2 al final). Además, algunos puntos de la revisión anterior siguen abiertos (A4 a A6).

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1. Quedan 2 filas con valores imposibles en los contadores `sensor_0` a `sensor_3`.** Ni la decisión 8 ni la 10 las cubren. Las encontré con `cmp3.py` y una consulta posterior sobre el parquet:
- **Turbina 12, 2023-03-23 15:20** (`train`, estado 5): `sensor_0` = 921.275, `sensor_1` = 85.426, `sensor_2` = 3.025.960 y `sensor_3` = 65.295.000. Está 2 h 20 min después de una fila desbordada que sí se convirtió en NaN (13:00 del mismo día).
- **Turbina 11, 2022-08-22 08:00:** `sensor_1` = 709.120. Es la misma fila en la que los otros tres contadores pasaron a NaN.
- **Rango normal**, con el quinto valor válido más alto como referencia: `sensor_0` ≤ 498, `sensor_1` ≤ 11, `sensor_2` ≤ 323 y `sensor_3` ≤ 1.278. Los valores que quedan están entre 3 y 5 órdenes de magnitud por encima.
- La especificación solo dice que "el siguiente valor más alto es como mucho 6,5e7". Lo usa para justificar el umbral 2^31, sin declarar válidos estos valores.
- El informe del preparador no lo señala.

Impacto pequeño (2 filas negativas de `train`), pero según la regla 7 lo tiene que decidir el usuario.

**A2. Quedan temperaturas imposibles junto a la marca de error -273,2 (turbina 5, octubre de 2022).** La decisión 10 solo acepta como ruido las medias contaminadas de `sensor_51` y `sensor_52`. Estas no las cubre ninguna regla:

| Fila | Valores que quedan |
|---|---|
| 2022-10-07 21:20 (una de las 8 filas de la regla) | `sensor_36` -33,4, `sensor_39` -33,2 y `sensor_42` (transformador L1) -27,2 |
| 2022-10-04 05:20 | `sensor_35` -28,69 |
| 2022-10-04 23:20 | `sensor_36` -18,78 y `sensor_39` -24,72 |

Las tres filas son negativas y de `train`. Una multiplicadora a -33 °C en octubre no es físicamente posible.

Además, la frase de la decisión 8 "fuera de esas filas, el mínimo es -33" no es exacta: el -33,4 está dentro de una de esas 8 filas. Fuera de ellas, el mínimo de las temperaturas internas (sin `sensor_51`, `sensor_52` ni `sensor_8`) es -28,69. El informe tampoco lo señala.

**A3. Los umbrales se eligieron mirando todo el dataset, incluido el futuro test.** No es una fuga de ajuste: las reglas son fijas, no usan el target y se aplican igual en todas las filas. Aun así:
- `UMBRAL_DELTA_PAR = -10_000` y el -50 de las sondas salen de ver dónde se separa un bloque de valores en las 9 turbinas (celdas 6 y 10 del notebook, `describe` y cuantiles sobre la tabla completa);
- si la fase 4 divide por turbina y la 2 o la 5 acaban en test, esos umbrales se habrán decidido viendo datos de test.

El efecto en las métricas es despreciable: ninguna fila afectada es positiva y son el 0,41 % de las filas. Conviene que el usuario lo acepte de forma explícita y que quede anotado en la especificación.

**A4. Sigue abierto C2 de la revisión anterior: faltan archivos de la fase 0.** Con `ls -la` en la raíz, `.claude/` y `src/`:
- no existen `.claude/settings.json` (el apartado 4 de la especificación dice que "protege Data/raw"), `README.md` ni `src/__init__.py`;
- sí existe `CLAUDE.md`.

Sin `settings.json` no hay ninguna protección técnica de `Data/raw`. La única que hay está en el código: `guardar_parquet` rechaza las rutas dentro de `raw`, también escrita `Data/RAW` (lo probé y no llegó a escribir nada).

**A5. Puntos de la revisión anterior que siguen sin hacer** (de convenciones y reproducibilidad):
- **A5 (notebook 01 desordenado):** los `execution_count` siguen en `[1, 2, 3, 4, 5, 9, 7, 10, 12, 13]`.
- **A7 (supuesto ya verificado):** el supuesto de `event_start_id` y `event_end_id` sigue como "no verificado" en `fase_01_reconocimiento.md`, línea 99. Cambiarlo es cosa del usuario.
- **S1 (código en el notebook):** `resumir_filas` sigue definida en el notebook (celda 11) y la lectura de `feature_description.csv` se hace con `pd.read_csv` en la celda 5. Incumple el apartado 6: "el código reutilizable se escribe en `src/`".
- **S2:** `etiquetar_target` y `asignar_zona` no comprueban las columnas necesarias.
- **S3:** los nombres de zona y de etiqueta siguen escritos a mano en `asignar_zona` (`src/preprocessing.py`, líneas 147 a 156).
- **S4:** `cargar_columnas` sigue fallando con un `pd.concat([])` confuso si ningún archivo es válido.
- **S5:** en la celda 0, si `ruta_eventos` es `None` no se lanza un `FileNotFoundError` claro.
- **S6:** el target se calcula dos veces (celdas 1 y 2).

**A6. El informe del preparador mezcla cifras de antes y después de las decisiones del usuario.** El apartado 7 dice 2.323 valores a NaN y 2.259 filas; el 5 habla de los "91 huecos" de la celda 6 y de celdas numeradas del 1 al 13. Todo eso lo corrige el apartado 10 (2.555 valores, 2.263 filas, 78 huecos y celdas del 1 al 14). Es transparente, pero quien lea solo la tabla del apartado 7 se lleva cifras desfasadas. Por lo demás, sigue la plantilla y cuenta lo que salió mal (el kernel equivocado de la primera ejecución) y lo que no pudo comprobar.

## 3. Sugerencias

- **Coherencia con la regla del 1 prevalece:** aplicar a la fila de la turbina 12 a las 15:20 el mismo tratamiento que a la de las 13:00 (por ejemplo, un umbral físico de unos 1e5 para los contadores de 10 minutos). Lo decide el usuario.
- **Regla de fila para el -273,2:** en las filas con la marca -273,2, poner a NaN todas las temperaturas de la fila, o ampliar `sonda_temperatura` a `sensor_42` y bajar el umbral para las temperaturas internas. Lo decide el usuario.
- **Columna indicadora de NaN:** que la fase 5 añada la columna indicadora de valor inválido que menciona la decisión 9. Los NaN se concentran en la turbina 5 (2.014 de las 2.263 filas), así que el indicador puede actuar de identificador parcial de turbina. Hay que valorarlo según cómo se divida en la fase 4.
- **Limpiar el informe:** rehacer la tabla del apartado 7 con las cifras finales en lugar de dejarlas solo en el apartado 10.

## 4. Verificado sin problemas

Recálculo independiente desde los CSV crudos (`verif3.py` y `cmp3.py`):
- **Volumen:** 859.065 filas crudas y 853.593 tras quitar los márgenes por instante.
- **Tabla final:** 555.750 filas, 72 columnas y 33.989 positivos. Los recuentos por turbina coinciden con la tabla de la fase 3 (6: 6.048; 7: 8.785; 11: 2.881; 12: 8.641; 13: 4.465; 14: 3.169; 0, 2 y 5 sin positivos).
- **Instantes:** 0 duplicados por (`asset_id`, `time_stamp`) y 9.356 instantes con `conflicto_etiqueta`. Mis claves, el `target` y `conflicto_etiqueta` son idénticos fila a fila a los del parquet.
- **Zonas:** `zona == "ventana_anomalia"` equivale a `target == 1`. No queda ninguna fila de margen.
- **Sensores:** 0 valores distintos del recálculo crudo, salvo los NaN.
- **NaN:** hay 2.555, en 2.263 filas, y coinciden exactamente con las reglas de la decisión 8, columna por columna. No hay ningún NaN en otras columnas ni en filas positivas.
- **Reglas, por columna:** coinciden con la tabla de la decisión 8, también en las turbinas afectadas (2, 1, 2, 2 / 229 / 2.005 / 21 / 9 / 21 / 2 / 8 filas de temperatura / 232). Todas las filas afectadas son de `train`.
- **Lo que se mantiene:** saturaciones de 290 (61,28) y 227 (69,26); tensión 0 en 297 filas, simultánea en `sensor_13` a `sensor_15`, `sensor_23` y `sensor_24`; `sensor_19` en -399,99 (5 filas) y `sensor_7` en -49,99 (59 filas).
- **Turbina 13 tras el fallo:** 2.618 filas (2.215 de `prediction_normal` y 403 de `train`), todas con `target = 0`.
- **Tipos:** `time_stamp` es `datetime64`, `conflicto_etiqueta` es `bool` y los 63 sensores son `float64`.
- **Notebook 02:** las celdas 0 a 13 se ejecutan sin errores con `Curso_ML_DS` (Python del entorno, pandas 3.0.5), y el resultado es `equals` al parquet guardado. Los `execution_count` van del 1 al 14 en orden y la celda 15 tiene las notas de la fase.
- **`src/preprocessing.py`:**
  - `FEATURES` son las 63 `_avg` y coinciden con los CSV;
  - `COLUMNAS_NO_VARIABLES` incluye `id`, `event_id`, `asset_id`, `time_stamp`, `zona`, `train_test`, `status_type_id`, `target` y `conflicto_etiqueta`;
  - `comprobar_features` falla en los tres casos que probé;
  - `mascara_regla` rechaza las comparaciones no admitidas;
  - `convertir_invalidos_en_nan` no modifica la entrada.

  Las constantes y los imports están al principio, con docstrings. Quedan resueltos C1, A4 y A6 de la revisión anterior.
- **Fugas:** no hay ningún transformador ajustado ni ninguna imputación (0 NaN imputados), y el test no existe todavía. Ningún sensor `_avg` codifica el tiempo: las correlaciones de Spearman con el orden temporal son bajas en alguna turbina para todos los sensores, así que `sensor_0` a `sensor_3` no son contadores acumulados.
- **`Data/raw`:** todos los archivos conservan la fecha del 8 de noviembre de 2026 a las 15:55, y `find -newermt "2026-11-08 16:30"` no devuelve nada. Las carpetas `.ipynb_checkpoints` de `raw` son del 8 de noviembre (A9 anterior, sin cambios).

## 5. No pude verificar

- **Kernel de JupyterLab:** si el usuario usa el kernel de `Curso_ML_DS`. Los metadatos solo dicen `python3`.
- **Celda 14 del notebook:** no la ejecuté, porque escribe el parquet. Comprobé su efecto comparando mi ejecución de las celdas 0 a 13 con el archivo guardado.
- **Validez física de las reglas y de los umbrales:** es una decisión de dominio del usuario.
- **Archivos nuevos de la fase 4:** no los revisé, por encargo.

## Decisiones para el usuario

1. **Contadores (A1):** ¿se convierten en NaN las 2 filas con valores de 1e5 a 6,5e7 en `sensor_0` a `sensor_3` (turbina 12, 2023-03-23 15:20, y `sensor_1` de la turbina 11, 2022-08-22 08:00)?
2. **Temperaturas (A2):** ¿se convierten en NaN las temperaturas residuales de -18 a -33 °C de `sensor_35`, `sensor_36`, `sensor_39` y `sensor_42` (turbina 5, 4 y 7 de octubre de 2022), o se aceptan como ruido igual que las de `sensor_51` y `sensor_52`? En todo caso, conviene corregir la frase "fuera de esas filas, el mínimo es -33".
3. **Umbrales (A3):** ¿aceptas explícitamente que los umbrales se fijaron viendo todo el dataset, y se anota en la especificación?
4. **Fase 0 (A4):** ¿se crean `.claude/settings.json` (protección de `Data/raw`), `src/__init__.py` y `README.md`?
5. **Especificación de la fase 1:** ¿se pasa a "confirmado" el supuesto de `event_start_id` y `event_end_id`?

## Archivos relevantes

- `src/preprocessing.py`
- `src/data_loading.py`
- `notebooks/02_limpieza_y_target.ipynb`
- `Data/processed/datos_limpios.parquet`
- `docs/informes/fase_03_preparador-datos_01.md`
- Scripts de comprobación (temporales, fuera del proyecto): `verif3.py`, `cmp3.py` y `nb02_sin_guardar.py`, en el scratchpad de la sesión.
