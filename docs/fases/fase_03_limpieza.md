# Fase 3: limpieza

**Estado:** terminada (2026-11-23). Se cumplen todos los criterios de terminado.
**Subagente responsable:** `preparador-datos`.
**Notebook:** `notebooks/02_limpieza_y_target.ipynb`.
**Lee primero:** `docs/especificaciones.md`, `docs/fases/fase_01_reconocimiento.md` y `docs/fases/fase_02_target.md`.

## Objetivo

Pasar de los CSV originales (257 columnas) a un dataset limpio, con solo las columnas útiles, una fila por lectura física y el target construido, listo para guardar en `Data/processed/`.

## Entradas y salidas

| | |
|---|---|
| Entrada | Los 15 CSV de datos (columnas de identificación + 63 sensores `_avg`) y `event_info.csv` |
| Salida | `Data/processed/datos_limpios.parquet`: una fila por instante físico y 72 columnas (5 de identificación, 63 sensores `_avg`, `event_id`, `target`, `zona` y `conflicto_etiqueta`). Es lo que lee la fase 4 |

## Preguntas resueltas

### Estructura y calidad básica

| Pregunta | Respuesta |
|---|---|
| ¿Qué columnas se cargan? | Las 5 de identificación y las 63 `_avg`, es decir, 68 en lugar de 257 |
| ¿Tienen los 15 archivos las mismas columnas `_avg`? | Sí |
| ¿Tipo de datos de los sensores? | Los 63 son `float64` |
| ¿Hay valores nulos? | No. Ninguna columna `_avg` tiene |
| ¿Hay valores infinitos? | No |
| ¿Hay columnas constantes? | No |
| ¿Hay instantes duplicados dentro de un mismo evento? | No (0) |
| ¿Hay lecturas con menos de 10 minutos de separación? | No (0) |

### Huecos temporales

| Pregunta | Respuesta |
|---|---|
| ¿Hay huecos en la serie temporal? | Sí: 78 saltos mayores de 10 minutos en la tabla final, calculados por turbina después de quitar repetidos y márgenes |
| ¿Dónde están? | 5 en `ventana_anomalia` y 73 en `train` (zona de la lectura que sigue al hueco). Ninguno en `prediction_normal` |
| ¿Cuáles son los de la ventana? | Cuatro (turbinas 7, 11, 12 y 13) los provoca la exclusión de márgenes: de 1 a 3 días más 10 minutos. El quinto es de 20 minutos y ya existía en los datos originales |
| ¿Cómo son los de `train`? | De 20 minutos a 5 días y 10 minutos; 50 de los 73 duran de 20 a 40 minutos (una o dos lecturas perdidas). El más largo (turbina 13, del 1 al 6 de agosto de 2023) es el margen posterior del evento 7, quitado por instante |
| ¿Importan? | No si cada fila se modela por separado. Sí si se construyen variables de ventana temporal (medias móviles, tendencias) |

### Lecturas repetidas entre archivos

| Pregunta | Respuesta |
|---|---|
| ¿Los eventos de una misma turbina comparten lecturas? | Sí. Los archivos de una misma turbina son ventanas solapadas de la misma serie SCADA |
| ¿Qué turbinas afecta? | Las 6 con dos eventos: 6, 7, 11, 12, 13 y 14 (de 40.000 a 55.000 filas repetidas cada una). Las turbinas 0, 2 y 5 no tienen repetidos |
| ¿Cuánto? | 297.843 instantes compartidos, cada uno exactamente dos veces: 595.686 filas, el 70 % del dataset de entonces (854.745 filas) |
| ¿Los valores son idénticos en las copias? | Sí, en los 63 sensores |

### Etiquetas contradictorias

| Pregunta | Respuesta |
|---|---|
| ¿Hay instantes con etiquetas distintas según el evento? | Sí: 9.356 instantes (18.712 filas), en las turbinas 13 y 7 |
| ¿Turbina 13 (eventos 2 y 7)? | Los 4.465 positivos del evento 7 aparecen en el `train` del evento 2 con `target = 0`. Ese 0 es el valor por defecto de la regla, no una etiqueta explícita de los autores |
| ¿Turbina 7 (eventos 27 y 87)? | 4.891 de los 8.785 positivos del evento 27 aparecen en el evento 87: 1.866 en su `train` (otra vez un 0 por defecto) y 3.025 en su `prediction_normal`. Esto último es una contradicción del propio `event_info`: la ventana `normal` del evento 87 (14 a 30 de septiembre de 2023) cae entera dentro de la ventana `anomaly` del evento 27 (1 de septiembre a 1 de noviembre) |

### Márgenes que reaparecen

| Pregunta | Respuesta |
|---|---|
| ¿Los márgenes excluidos en la fase 2 reaparecen? | Sí, por el otro archivo de la misma turbina, donde esas lecturas están en `train` con `target = 0` |
| ¿Cuánto? | 1.152 instantes: 864 en la turbina 13 y 288 en la turbina 7 |

## Decisiones y su porqué

1. **Eliminar las lecturas repetidas** uniendo por (`asset_id`, `time_stamp`), dejando una fila por instante físico. Las copias son idénticas, así que no se pierde información, y conservarlas inflaría los resultados de cualquier evaluación al repetir datos.
2. **En los conflictos de etiqueta prevalece `target = 1`.** Una ventana `anomaly` de `event_info` es una etiqueta explícita, mientras que el 0 de un `train` es solo un valor por defecto. Se descartó excluir los conflictos porque cuesta el 28 % de los positivos y deja a la turbina 13 sin ningún positivo.
3. **Marcar los conflictos en `conflicto_etiqueta` en lugar de perderlos**, para poder hacer la comprobación de sensibilidad de la fase 8.
4. **Aplicar la exclusión de márgenes por instante**, y no por fila: si una lectura es margen en cualquier archivo, desaparece de todos. Respeta la decisión de la fase 2 (el funcionamiento restringido tras el fallo no debe aprenderse como normal).
5. **Cargar solo lo necesario** con `usecols`, y reutilizar las funciones de la fase 2 para el target, las zonas y el filtro.
6. **Variables del modelo (`FEATURES`): lista explícita de las 63 columnas `_avg`.** Quedan fuera `zona`, `train_test`, `event_id`, `id`, `asset_id`, `time_stamp`, `conflicto_etiqueta` y `target`. Motivo: `zona` y `train_test` codifican el target, e `id`, `event_id`, `asset_id` y `time_stamp` identifican el evento (todos los positivos tienen `id` entre 52.531 y 61.631), así que un árbol separaría las clases sin aprender nada de los sensores.
7. **`status_type_id` no entra en el baseline.** Se probará como ablación (con y sin) en la fase 7, tratado como categórica nominal.
8. **Valores físicamente imposibles pasan a NaN** con reglas fijas, que no dependen de los datos y por tanto no filtran información del test:

   | Sensor | Regla | Filas afectadas (tabla final) | Motivo |
   |---|---|---|---|
   | `sensor_0` a `sensor_3` (contadores de energía, kWh y kvarh) | valor ≥ 2^31 → NaN | 2, 1, 2 y 2 (turbinas 11 y 12) | Desbordamiento de un contador de 32 bits (~4,29e9). El siguiente valor más alto es como mucho 6,5e7 |
   | `sensor_52` (temperatura del rodamiento del rotor 2, °C) | valor < -50 → NaN | 2.005 (todas de la turbina 5, en `train`) | Sonda abierta. Fuera del grupo el mínimo es -40,6 |
   | `sensor_51` (temperatura del rodamiento del rotor 1, °C) | valor < -50 → NaN | 229 (turbina 5, en `train`; 224 en el mismo episodio que `sensor_52`) | Misma sonda abierta. Fuera de la turbina 5 el mínimo es 0 |
   | `sensor_6` (velocidad del viento, anemómetro 2, m/s) | valor < 0 → NaN | 21 (turbinas 2, 5 y 14) | Una velocidad no puede ser negativa. `feature_description.csv` solo da la unidad, sin rango |
   | `sensor_6` | saturación en 61,28 → se mantiene | 290 (turbina 2) | Es el tope del instrumento, no un valor imposible |
   | `wind_speed_59`, `wind_speed_60` y `wind_speed_61` (velocidad del viento, m/s) | valor < 0 → NaN | 9 (turbinas 5 y 14), 21 (turbinas 2, 5 y 14) y 2 | Mismo criterio que `sensor_6` |
   | `wind_speed_60` | saturación en 69,26 → se mantiene | 227 | Mismo criterio que `sensor_6` |
   | `sensor_8` (temperatura exterior), `sensor_32` (rodamiento del generador 1) y `sensor_34` a `sensor_39` (temperaturas de rodamientos y aceite de la multiplicadora, °C) | valor < -50 → NaN | 8 filas (todas de la turbina 5, en `train`, octubre y diciembre de 2022) | -273,2 es la marca de error de la sonda (cero absoluto). Las medias de 10 minutos que la incluyen dan valores imposibles como -175 o -131. Fuera de esas filas, el mínimo es -33 |
   | `sensor_5` (delta de par calculado) | valor < -10.000 → NaN | 232 (turbina 2, del 10 al 12 de julio de 2022) | Bloque de valores de -83.000 a -286.000, separado del resto (mínimo -8.521) |

   Ninguna de estas filas es positiva.
9. **La imputación de los NaN se ajusta solo con train** (fase 5, dentro del pipeline). Se valorará añadir una columna indicadora de valor inválido.
10. **Valores posibles que se mantienen.**
    - **Tensión 0 (297 filas):** `sensor_13` a `sensor_15` (tensiones L1 a L3), `sensor_23` (frecuencia de red) y `sensor_24` (tensión de red) valen 0 a la vez en las mismas filas. Es una pérdida de red real, no un fallo de sonda. 280 están en estado 5, ninguna es positiva, aparecen en las 9 turbinas y son cortes breves (mediana de 1 lectura, máximo 27).
    - **Filas con 5 o más temperaturas a 0 (10 filas, turbina 2):** son valores posibles.
    - **Saturaciones y topes del instrumento:** `sensor_6` en 61,28, `wind_speed_60` en 69,26, `sensor_19` en -399,99 y `sensor_7` en -49,99 (estos dos, siempre en estado 4 o 5).
    - **Medias contaminadas por encima de -50** en el episodio de sonda abierta de la turbina 5 (9 filas de `sensor_52` y 5 de `sensor_51`): se aceptan como ruido.
11. **Se conservan las 2.618 filas de la turbina 13 posteriores al fallo del evento 7** (`target = 0`; 2.215 de `prediction_normal` y 403 de `train`). Es la única turbina con datos posteriores a un fallo, así que es un caso para la comprobación de sensibilidad de la fase 8, que se hace sobre la validación cruzada porque la turbina 13 quedó en `train_validacion` (fase 4).

## Resultado actual

| | |
|---|---|
| Filas | 555.750 |
| Columnas | 72 |
| Positivos | 33.989 (6,12 %) |
| Instantes con `conflicto_etiqueta` | 9.356 |
| Duplicados restantes | 0 |
| Memoria | unos 500 MB |

Por turbina:

| `asset_id` | Filas | Positivos |
|---|---|---|
| 0 | 53.514 | 0 |
| 2 | 66.154 | 0 |
| 5 | 54.992 | 0 |
| 6 | 73.001 | 6.048 |
| 7 | 61.116 | 8.785 |
| 11 | 59.880 | 2.881 |
| 12 | 65.703 | 8.641 |
| 13 | 59.642 | 4.465 |
| 14 | 61.748 | 3.169 |

Solo 6 turbinas tienen positivos.

## Supuestos sin confirmar

- La ventana `anomaly` es la fase previa al fallo.
- La contradicción del evento 87 podría deberse a una fase previa larga en la que algunas semanas se ven normales. Es solo una conjetura.

## Reglas y avisos técnicos

- `groupby("event_id")["time_stamp"].diff()` debe hacerse dentro de cada evento: sin el `groupby`, la primera fila de un evento se restaría a la última del anterior.
- El `merge` con `how="left"` conserva el orden y el número de filas de la tabla de la izquierda; la tabla de márgenes se pasa antes por `drop_duplicates` para que no se multipliquen filas.
- `transform("nunique")` calcula los conflictos **antes** de eliminar copias, porque después no quedaría ninguna con la que comparar.
- Para que el 1 prevalezca: se ordena por `target` descendente y `drop_duplicates(keep="first")` conserva la primera copia de cada instante. `kind="stable"` hace el resultado reproducible.
- Las columnas `event_id`, `zona` y `train_test` de una fila conservada son las del archivo ganador. Son informativas: la división no se hará por evento.
- Los instantes de margen se obtienen de la tabla ligera de la fase 2 (`zona == "margen_anomalia"`), calculada antes de filtrar.
- La tabla completa ocupa unos 500 MB: conviene liberar con `del` las tablas intermedias.

## Funciones de `src/`

| Archivo | Función | Qué hace |
|---|---|---|
| `data_loading.py` | `cargar_columnas(rutas, columnas)` | Lee solo `columnas` de cada CSV, parsea `time_stamp` y añade `event_id` deducido del nombre del archivo. Exige que `time_stamp` esté en `columnas` |
| `data_loading.py` | `cargar_columnas_clave(rutas)` | Atajo con las 5 columnas de identificación |
| `preprocessing.py` | `columnas_avg(ruta_csv)` | Devuelve los nombres de las columnas que terminan en `_avg`, leyendo solo la cabecera |
| `preprocessing.py` | `CLAVE_FISICA` | `["asset_id", "time_stamp"]` |
| `preprocessing.py` | `eliminar_lecturas_repetidas(datos, instantes_margen)` | Excluye los instantes que son margen en algún archivo, marca los conflictos y deja una fila por instante con el 1 prevaleciendo |
| `preprocessing.py` | `FEATURES` y `COLUMNAS_NO_VARIABLES` | Las 63 `_avg` del modelo y las 9 columnas que no son variables |
| `preprocessing.py` | `comprobar_features()` | Lanza `ValueError` si `FEATURES` no son 63 `_avg` distintas o si comparte columnas con `COLUMNAS_NO_VARIABLES`. Se ejecuta al importar el módulo |
| `preprocessing.py` | `REGLAS_INVALIDOS` | Las reglas fijas de la decisión 8, con sus umbrales con nombre |
| `preprocessing.py` | `mascara_regla(datos, regla)` | Devuelve dónde una regla marca valores inválidos |
| `preprocessing.py` | `convertir_invalidos_en_nan(datos, reglas)` | Devuelve una copia con los inválidos a NaN y un resumen por regla y columna. No modifica la entrada ni imputa |
| `preprocessing.py` | `guardar_parquet(datos, ruta)` | Guarda en parquet y se niega a escribir dentro de `raw` |

## Criterios de terminado

- `Data/processed/datos_limpios.parquet` existe, tiene 555.750 filas, 72 columnas y 33.989 positivos, y se relee idéntico.
- 0 duplicados por (`asset_id`, `time_stamp`) y 9.356 instantes con `conflicto_etiqueta`.
- Las reglas de la decisión 8 dan las cifras de su tabla. `convertir_invalidos_en_nan` no modifica la entrada, y ninguna fila convertida es positiva.
- Se mantienen las saturaciones (290 y 227 filas) y la tensión 0 (297).
- `FEATURES` tiene las 63 `_avg`, coincide con las columnas de los CSV y no comparte ninguna con `COLUMNAS_NO_VARIABLES`. Toda columna de la tabla está en una de las dos listas.
- El notebook 02 se ejecuta de arriba abajo sin errores con el intérprete del entorno `Curso_ML_DS`, y tiene las notas de la fase.
- No se ha imputado nada.
- El informe del subagente está redactado.
