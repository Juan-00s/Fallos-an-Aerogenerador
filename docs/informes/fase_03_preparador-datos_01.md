# Informe: fase 03, preparador-datos, ejecución 01

**Fecha:** 2026-11-23
**Especificaciones leídas:** `docs/especificaciones.md`, `docs/fases/fase_01_reconocimiento.md`, `docs/fases/fase_02_target.md` y `docs/fases/fase_03_limpieza.md` (decisiones 1 a 11). Como contexto, `docs/informes/fase_01-03_revisor_01.md`.

## 1. Objetivo y alcance

Cerrar la fase 3 aplicando las decisiones ya tomadas por el usuario:
- reglas de valores inválidos (decisión 8), con lo que se mantiene (decisión 10);
- constante `FEATURES` (decisión 6) y exclusión de `status_type_id` (decisión 7);
- guardar la tabla limpia en `Data/processed/`.

Además: ordenar `src/preprocessing.py`, añadir notas al notebook 02, re-ejecutarlo entero y proponer criterios de terminado.

Fuera de alcance: imputación (fase 5), división (fase 4) y modelos.

## 2. Qué hice

**`src/preprocessing.py`**
- **Orden.**
  - Imports al principio. `from src.data_loading import mirar_cabecera` estaba en la antigua línea 65.
  - Constantes al principio, en un bloque: `ZONAS_EXCLUIDAS`, `CLAVE_FISICA` (con su comentario bien sangrado) y las nuevas.
  - Funciones agrupadas por fase.
  - Los cuerpos de `etiquetar_target`, `asignar_zona`, `filtrar_zonas`, `columnas_avg` y `eliminar_lecturas_repetidas` están copiados sin cambios. La re-ejecución del notebook da las mismas cifras (apartado 7).
- **Constantes nuevas:**
  - `FEATURES`: lista explícita de las 63 columnas `_avg`.
  - `N_FEATURES = 63`.
  - `COLUMNAS_NO_VARIABLES`: `time_stamp`, `asset_id`, `id`, `train_test`, `status_type_id`, `event_id`, `target`, `zona` y `conflicto_etiqueta`, con un comentario del motivo de cada una.
  - Umbrales con nombre: `UMBRAL_DESBORDE_CONTADOR = 2**31`, `UMBRAL_SONDA_TEMPERATURA = -50`, `VELOCIDAD_VIENTO_MINIMA = 0` y `UMBRAL_DELTA_PAR = -10_000`.
  - `COMPARACIONES` (`>=` y `<`), el tipo `ReglaInvalido` (un `namedtuple`), `REGLAS_INVALIDOS` (las 5 reglas de la decisión 8) y `CARPETA_RAW`.
- **Funciones nuevas:**
  - `comprobar_features(features, no_variables)`: lanza `ValueError` en tres casos: si `FEATURES` incluye alguna no variable, si no son 63 columnas distintas o si alguna no termina en `_avg`. Se llama al importar el módulo, para fallar pronto.
  - `mascara_regla(datos, regla)`: devuelve la máscara booleana de los valores inválidos. Lanza `ValueError` si falta una columna o si la comparación no está admitida.
  - `convertir_invalidos_en_nan(datos, reglas=REGLAS_INVALIDOS)`: devuelve una copia con los inválidos a NaN y un resumen por (regla, columna), con `valores_a_nan` y `filas_regla`. No modifica la entrada y no imputa.
  - `guardar_parquet(datos, ruta)`: crea la carpeta si hace falta y guarda sin índice. Lanza `ValueError` si la ruta está dentro de una carpeta `raw`.

**`notebooks/02_limpieza_y_target.ipynb`** (editado solo con la herramienta de notebooks):
- **Celda 11** (antes vacía): comprueba que `FEATURES == cols_avg` y que no queda ninguna columna sin clasificar. Si no, lanza `ValueError`.
- **Celda 12:** aplica las reglas sobre `datos_unicos`. Imprime el resumen, desglosa las filas afectadas con `resumir_filas` y comprueba que se mantienen las saturaciones, la tensión 0 y la entrada sin NaN.
- **Celda 13:** guarda `../Data/processed/datos_limpios.parquet`, lo vuelve a leer y comprueba que es idéntico.
- **Celda 14** (markdown): notas de la fase 3.
- **Re-ejecución:** el notebook entero, con `jupyter nbconvert --to notebook --execute --inplace`. Las celdas de código quedan numeradas del 1 al 13 en orden.

**Datos:** `Data/processed/datos_limpios.parquet`, de 71,6 MB.

## 3. Decisiones y por qué

Solo apliqué las decisiones registradas, salvo dos elecciones de implementación.

- **Formato parquet y nombre `datos_limpios.parquet`.** Las especificaciones no fijan ni formato ni nombre (busqué "parquet", "processed/", "pickle" y "feather" en `docs/`). Elegí parquet por tres motivos:
  - conserva los tipos: `datetime64` de `time_stamp`, `bool` de `conflicto_etiqueta`, `float64` con NaN y `int64` del target;
  - un CSV los perdería y obligaría a volver a parsear las fechas;
  - ocupa 71,6 MB, frente a unos 500 MB en memoria.

  `pyarrow` 25.0.1 está instalado en el entorno. La ida y vuelta da `DataFrame.equals == True`.
- **`status_type_id` dentro de `COLUMNAS_NO_VARIABLES`.** La decisión 7 lo deja fuera del baseline. Lo puse en esa lista, con un comentario de que se probará como ablación en la fase 7. Así la comprobación garantiza que no entra en `FEATURES` por descuido.
- **Las reglas comparan con la entrada original**, no con el resultado de la regla anterior. Así cada regla cuenta lo suyo. Además, ninguna columna aparece en dos reglas.

## 4. Problemas

- **Kernel equivocado en la primera ejecución.** La kernelspec `python3` que encuentra Jupyter lanza `python` a través del `PATH`. En el shell, eso era el Python 3.13 del sistema (`C:\Users\Usuario\AppData\Local\Programs\Python\Python313`, pandas 3.0.3), no el entorno `Curso_ML_DS` (Python 3.14.7, pandas 3.0.5). Esa primera ejecución terminó sin errores, pero con otro intérprete.
  - Lo comprobé con un notebook de juguete en el directorio temporal, que imprime `sys.executable`.
  - Para corregirlo, puse el entorno al principio del `PATH` y volví a ejecutar. El notebook de juguete confirmó `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe`, y las salidas guardadas son las de esta segunda ejecución.
  - Riesgo: en JupyterLab, el usuario podría estar usando también el Python del sistema sin saberlo. Ver las preguntas.
- **Valores sospechosos no cubiertos por la decisión 8.** No los traté (regla 7): están en el apartado 9. Por eso no puedo declarar que la tabla esté libre de valores imposibles.

## 5. Desviaciones respecto a la especificación

Ninguna en lo aplicado. Las reglas, los umbrales y lo que se mantiene son exactamente los de las decisiones 8 y 10.

Dos matices:
- La celda 6 del notebook sigue imprimiendo los 91 huecos calculados por evento, antes de quitar los repetidos. La especificación ya recoge los 78 huecos por turbina de la tabla final, y no me pidieron tocar esa celda, así que la dejé.
- El revisor sugirió pasar `resumir_filas` a `src/` (S1). No lo hice porque no entraba en el encargo: la uso desde el notebook, donde ya estaba definida.

## 6. Qué no pude comprobar

- **Que las reglas sean correctas desde el punto de vista físico.** Son decisiones del usuario. Solo comprobé que se aplican tal cual están escritas.
- **Qué intérprete usa el usuario en JupyterLab.** Solo verifiqué el de la ejecución con nbconvert.
- **El notebook 01.** No lo re-ejecuté porque no estaba en el encargo, así que su problema de orden (aviso A5 del revisor) sigue abierto.
- **Que `src.data_loading` siga igual.** No lo modifiqué ni lo revisé a fondo: me fié de que ya estaba corregido.
- **La causa de los valores sospechosos no cubiertos.** Solo describo su patrón: en qué turbina, cuándo y en qué estado están.

## 7. Cifras clave

Todas salen del notebook 02 re-ejecutado (salidas guardadas) y de scripts propios en el directorio temporal, que reproducen la tabla con las funciones de `src/`.

| Cifra | Esperada | Obtenida | Dónde |
|---|---|---|---|
| Filas tras filtrar márgenes | 854.745 | 854.745 | Celdas 2 y 4 |
| Márgenes que reaparecen | 1.152 | 1.152 | Celda 8 |
| Filas finales | 555.750 | 555.750 | Celdas 8 y 13 |
| Columnas | 72 | 72 | Celdas 8 y 13 |
| Positivos | 33.989 | 33.989 (6,12 %) | Celdas 8 y 13 |
| `conflicto_etiqueta` | 9.356 | 9.356 | Celda 8 |
| Duplicados restantes | 0 | 0 | Celda 8 |
| `sensor_0`..`sensor_3` ≥ 2^31 | 2, 1, 2, 2 | 2, 1, 2, 2 (2 filas, turbinas 11 y 12) | Celda 12 |
| `sensor_52` < -50 | 2.005 | 2.005 (turbina 5, `train`) | Celda 12 |
| `sensor_51` < -50 (añadida después, apartado 10) | 229 | 229 (turbina 5, `train`). La regla `sonda_rodamiento_rotor` cubre ahora `sensor_51` y `sensor_52`: 2.010 filas en total | Celda 13 de la re-ejecución |
| `sensor_6` < 0 | 21 | 21 | Celda 12 |
| `wind_speed_59` < 0 | 9 | 9 | Celda 12 |
| `wind_speed_60` < 0 | 21 | 21 (las mismas filas que `sensor_6`) | Celda 12; script |
| Temperaturas < -50 | 8 filas, turbina 5 | 8 filas, turbina 5, `train` | Celda 12; script |
| `sensor_5` < -10.000 | 232 | 232 (turbina 2, del 10 al 12 de julio de 2022) | Celda 12; script |
| Total de valores a NaN | | 2.323 | Celda 12 |
| Filas con algún NaN | | 2.259 (0,406 %), ninguna positiva | Celda 12 |
| Saturación de `sensor_6` / `wind_speed_60` | 290 / 227 | 290 / 227 (se mantienen) | Celda 12 |
| Tensión L1 = 0 | 297 | 297 (se mantiene) | Celda 12 |
| Entrada sin modificar | | Sí (0 NaN en `datos_unicos`) | Celda 12 |
| Ida y vuelta del parquet | | Idéntico | Celda 13 |
| `Data/raw` sin cambios | | 0 archivos modificados hoy (`find -newermt`) | Comando de shell |

Desglose de las 8 filas de temperatura por columna: `sensor_8` 3, `sensor_34` 3, `sensor_35` 6, `sensor_36` 5, `sensor_37` 3, `sensor_38` 3 y `sensor_39` 5. Fechas: 3 filas el 4 de octubre de 2022, 2 el 7 de octubre de 2022 y 3 el 14 de diciembre de 2022 (de 13:10 a 13:30).

Las filas con algún NaN por turbina:
- turbina 5: 2.010;
- turbina 2: 244;
- turbina 14: 3;
- turbinas 11 y 12: 1 cada una.

Todas están en `train`.

## 8. Propuestas de cambio en la especificación

1. **Criterios de terminado de la fase 3** (para que los apruebe el usuario):
   - `Data/processed/datos_limpios.parquet` existe, tiene 555.750 filas, 72 columnas y 33.989 positivos, y se relee idéntico.
   - 0 duplicados por (`asset_id`, `time_stamp`) y 9.356 instantes con `conflicto_etiqueta`.
   - Las reglas de la decisión 8 dan las cifras de su tabla. `convertir_invalidos_en_nan` no modifica la entrada, y ninguna fila convertida es positiva.
   - Se mantienen las saturaciones (290 y 227) y la tensión 0 (297).
   - `FEATURES` tiene las 63 `_avg`, coincide con las columnas de los CSV y no comparte ninguna con `COLUMNAS_NO_VARIABLES`. Toda columna de la tabla está en una de las dos listas.
   - El notebook 02 se ejecuta de arriba abajo sin errores, con el intérprete del entorno `Curso_ML_DS`, y tiene las notas de la fase.
   - No se ha imputado nada.
   - El informe del subagente está redactado.
2. **Fijar en la especificación la ruta y el formato de salida:** `Data/processed/datos_limpios.parquet`. Así la fase 4 sabe qué leer.
3. **Añadir a "Funciones de `src/`" de la fase 3** lo nuevo:
   - `FEATURES` y `COLUMNAS_NO_VARIABLES`;
   - `REGLAS_INVALIDOS`;
   - las funciones `comprobar_features`, `mascara_regla`, `convertir_invalidos_en_nan` y `guardar_parquet`.
4. **Añadir a los avisos técnicos del apartado 13** que la kernelspec `python3` lanza `python` por el `PATH`. Al ejecutar con nbconvert, hay que poner antes el entorno en el `PATH`, o comprobar `sys.executable`.

## 9. Preguntas para el usuario

**P1. `sensor_51` (temperatura del rodamiento del rotor 1): valores imposibles sin regla.** Es lo más importante.
- 229 filas están por debajo de -50, todas en la turbina 5 y en `train`, y ninguna es positiva. Hay valores que se repiten: -87,48, y como mínimo -87,51.
- Fechas: 3 de octubre de 2022 (80 filas), 4 de octubre (126), 7 de octubre (18) y 25 y 26 de marzo de 2023 (5).
- Estados: 148 en estado 1, 76 en 5 y 5 en 4.
- 224 de las 229 coinciden con filas en las que `sensor_52` < -50: es el mismo episodio de sonda abierta.
- Fuera de la turbina 5, el mínimo de `sensor_51` es 0. Por debajo de -30 solo hay 234 filas, todas de la turbina 5.

Opciones:
- **(a) Añadir `sensor_51` a la regla de sonda de `sensor_52`** (< -50 pasa a NaN). Cuesta 229 NaN más, todos en la turbina 5 y en `train`, y es coherente con la decisión 8. **Es mi recomendación.**
- **(b) Dejarlo como está.** El modelo vería -87 °C como dato real, en una de las dos variables candidatas para los fallos de rodamiento.
- **(c) Un umbral de -30**, que también recoge las 5 medias contaminadas, de -42,9 a -32,4. Cuesta 234 NaN.

**P2. Medias contaminadas por encima de -50.** En el mismo episodio quedan valores parciales que el umbral de -50 no captura:
- `sensor_52`: 9 filas entre -50 y -20, solo en la turbina 5;
- `sensor_51`: 5 filas entre -50 y -30.

¿Se aceptan como ruido residual? Recomiendo que sí: son 14 filas de `train`.

**P3. `wind_speed_61` < 0: 2 filas**, en las turbinas 5 y 14, con valores de -3,13 y -3,91. Están dentro de las 21 filas de viento negativo, pero la decisión 8 solo cubre `sensor_6`, `wind_speed_59` y `wind_speed_60`. Recomiendo añadir `wind_speed_61` a la regla `viento_negativo`, por coherencia. Cuesta 2 NaN.

**P4. `sensor_32` (temperatura del rodamiento del generador 1) = -52,26 en 1 fila.** Es la turbina 5, el 7 de octubre de 2022 a las 21:20, una de las 8 filas de la marca -273,2. El siguiente valor más bajo es 0. Recomiendo añadir `sensor_32` a la regla `sonda_temperatura`. Cuesta 1 NaN.

**P5. Mínimos repetidos que parecen el tope del instrumento** (solo para informar; recomiendo mantenerlos, igual que las saturaciones):
- `sensor_19` (velocidad del convertidor del generador): 5 filas exactamente a -399,99 (turbina 2, estado 4), y muchas más entre -399,98 y -399,97. En la tabla, 153 filas están por debajo de -50.
- `sensor_7` (carga del cable): 59 filas a -49,99, en las turbinas 13, 2, 12 y 14, todas en estado 4 o 5.

Ninguna es positiva. ¿Se mantienen?

**P6. Intérprete de JupyterLab.** ¿El kernel que usas en JupyterLab es el del entorno `Curso_ML_DS`? Puedes comprobarlo con `import sys; sys.executable`. La kernelspec `python3` visible desde el entorno apunta al Python 3.13 del sistema.

## 10. Actualización posterior: decisiones del usuario (2026-11-23)

Añadido después de este informe, para que no quede información desfasada. El usuario aceptó todas las recomendaciones del apartado 9:

- **P1 `sensor_51`:** opción (a). Se añade a la regla de sonda de `sensor_52` (`sonda_rodamiento_rotor`, < -50 → NaN): 229 valores más. La regla cubre ahora las dos sondas del rodamiento del rotor, con 2.005 valores de `sensor_52` y 229 de `sensor_51`, en 2.010 filas, todas de la turbina 5 y en `train`.
- **P2 medias contaminadas por encima de -50:** se aceptan como ruido. Son 9 filas de `sensor_52` y 5 de `sensor_51`.
- **P3 `wind_speed_61`:** se añade a `viento_negativo`. Son 2 valores.
- **P4 `sensor_32`:** se añade a `sonda_temperatura`. Es 1 valor, dentro de las mismas 8 filas.
- **P5 topes de `sensor_19` y `sensor_7`:** se mantienen.
- **Criterios de terminado y ruta de salida:** aprobados y recogidos en `docs/fases/fase_03_limpieza.md`.

Cifras tras volver a ejecutar el notebook 02 entero con el entorno `Curso_ML_DS`:
- Las celdas de código quedan del 1 al 14, porque se añadió una celda de huecos tras la celda 8.
- Las reglas pasan ahora a NaN **2.555 valores** (antes 2.323), en **2.263 filas** (antes 2.259). Ninguna es positiva.
- Por turbina, la 5 tiene ahora 2.014 filas con algún NaN.
- El resto de cifras del apartado 7 no cambia: 555.750 filas, 72 columnas, 33.989 positivos, las saturaciones de 290 y 227 filas y la tensión 0 de 297.
- La celda 6 ya no cuenta huecos. Ahora los cuenta la celda nueva, sobre la tabla final y por turbina: salen 78.
