# Fase 1: reconocimiento de los datos

**Estado:** hecha.
**Subagente responsable:** ninguno (exploración puntual de este dataset).
**Notebook:** `notebooks/01_exploracion.ipynb`.
**Lee primero:** `docs/especificaciones.md`.

## Objetivo

Responder, sin modelar nada, a las preguntas básicas sobre los datos: qué archivos hay, qué significa cada columna e identificador, cuántos eventos de fallo existen y cómo se relacionan los archivos de datos con `event_info`.

## Entradas y salidas

| | |
|---|---|
| Entrada | `Data/raw/Wind Farm B/` |
| Salida | Conocimiento documentado de los archivos y las columnas; `src/data_loading.py` con las funciones de lectura |

## Preguntas resueltas

### Archivos y formato

| Pregunta | Respuesta |
|---|---|
| ¿Cuántos archivos hay? | 15 CSV de datos en `datasets/`, más `event_info.csv` y `feature_description.csv` en `Wind Farm B/` |
| ¿Qué separador usan? | `;` |
| ¿Tienen todos las mismas columnas? | Sí, los 15 |
| ¿Cuántas columnas tiene un CSV de datos? | 257 = 5 de identificación + 63 sensores × 4 estadísticos |
| ¿Cuáles son las 5 de identificación? | `time_stamp`, `asset_id`, `id`, `train_test`, `status_type_id` |
| ¿Cada cuánto hay una lectura? | Cada 10 minutos (144 al día) |
| ¿Qué periodo cubren los datos? | Desde enero de 2022 hasta febrero de 2024 |

### Identificadores

| Pregunta | Respuesta |
|---|---|
| ¿Qué es `asset_id`? | La turbina física. Hay 9: 0, 2, 5, 6, 7, 11, 12, 13 y 14 |
| ¿Qué es `event_id`? | Un episodio: una ventana de tiempo de una turbina con una etiqueta. No es una avería |
| ¿Qué relación hay entre ambos? | Una turbina puede tener varios eventos (uno a muchos) |
| ¿Hay un CSV por evento? | Sí. El nombre del archivo es el `event_id`; cada archivo contiene una sola turbina, que coincide con la de `event_info`, y la ventana del evento cae dentro del rango de fechas del archivo (comprobado en los 15) |
| ¿Cuánto tiempo cubre cada archivo? | Más que el evento: empieza aproximadamente un año antes de su ventana |

### Eventos (`event_info.csv`)

| Pregunta | Respuesta |
|---|---|
| ¿Qué columnas tiene? | `asset_id`, `event_id`, `event_label`, `event_start`, `event_start_id`, `event_end`, `event_end_id`, `event_description` |
| ¿Cuántos eventos hay? | 15: 6 `anomaly` y 9 `normal` |
| ¿Cuánto duran las anomalías? | De 20 a 61 días |
| ¿De qué tipos son? | 3 de transformador (`high temperature in transformer cell`: eventos 7, 19 y 34) y 3 de rodamiento (eventos 27, 53 y 77: rodamiento principal y rodamiento del rotor) |
| ¿Qué turbinas tienen qué? | Las turbinas 6, 7, 11, 12, 13 y 14 tienen dos eventos (un `anomaly` y un `normal`); las 0, 2 y 5 solo uno `normal` |
| ¿Para qué sirven los eventos `normal`? | Para medir falsas alarmas y enseñar cómo es el funcionamiento sano (razonamiento estándar en detección de anomalías; el README del dataset no lo detalla) |
| ¿Tienen descripción? | Solo los `anomaly`; en los `normal` está vacía |

Relación turbina y eventos:

| `asset_id` | Evento `anomaly` | Evento `normal` |
|---|---|---|
| 6 | 53 | 23 |
| 7 | 27 | 87 |
| 11 | 19 | 74 |
| 12 | 77 | 86 |
| 13 | 7 | 2 |
| 14 | 34 | 52 |
| 0 | | 21 |
| 2 | | 83 |
| 5 | | 82 |

### `train_test` y `status_type_id`

| Pregunta | Respuesta |
|---|---|
| ¿Qué es `train_test`? | Indica si el instante pertenece a los datos de entrenamiento (`train`) o de predicción (`prediction`) del dataset |
| ¿Cómo se reparte? | `train` es el primer año de cada archivo (de unas 52.000 a 52.560 filas); `prediction` es el resto. Son contiguos, sin solape |
| ¿Dónde caen las ventanas de los eventos? | Siempre dentro de `prediction`, con un margen de 0 a 3 días antes de `event_start` y de 0 a 6 días después de `event_end` |
| ¿Cuántas filas hay en total? | 859.065: 786.937 `train` (91,6 %) y 72.128 `prediction` (8,4 %) |
| ¿Qué es `status_type_id`? | El estado operativo de la turbina en ese instante. Solo el 0 y el 2 se consideran operación normal |
| ¿Qué significan los códigos? | 0 operación normal, 1 *derated* (potencia limitada), 2 *idling*, 3 servicio, 4 *downtime* (parada por fallo u otros motivos), 5 otros |
| ¿Cuáles aparecen en los datos? | Solo 0, 1, 4 y 5 |

### Sensores (`feature_description.csv`)

| Pregunta | Respuesta |
|---|---|
| ¿Qué contiene? | 63 filas (una por sensor) y 6 columnas, entre ellas `sensor_name`, `statistics_type` y `description` |
| ¿Cómo se nombran los sensores? | `sensor_0` a `sensor_57`, más `reactive_power_11`, `power_58`, `wind_speed_59`, `wind_speed_60`, `wind_speed_61` y `power_62` (son los prefijos de las columnas de datos, a las que se añade `_avg`, `_max`, `_min` o `_std`) |
| ¿Qué sensores se relacionan con los fallos conocidos? | Candidatas, sin darlas por buenas: temperaturas del transformador (`sensor_40` a `sensor_47`) para los fallos de transformador, y temperaturas del rodamiento del rotor (`sensor_51`, `sensor_52`) para los de rodamiento |

## Decisiones y su porqué

- **Leer siempre con `sep=";"`.** Con la coma por defecto, pandas mete toda la línea en una sola columna.
- **Trabajar solo con las columnas `_avg`.** La documentación del parque B avisa de que `_min`, `_max` y `_std` son poco fiables.
- **Leer solo lo necesario.** Cada archivo tiene 257 columnas y decenas de miles de filas: se usa `usecols`, y para la cabecera `nrows`.
- **Filtrar los archivos de datos por carpeta** (`a.parent.name == "datasets"`) y no por nombre, porque la lista de nombres que excluir crecería con cada archivo auxiliar.

## Supuestos sin confirmar

- La ventana de un evento `anomaly` es la **fase previa al fallo**. El README del dataset solo define `event_label`; los datos lo sugieren (por ejemplo, el evento 77 dice que la turbina está parada desde el 01.08 y su ventana acaba el 31/07), pero no está confirmado.
- `event_start_id` y `event_end_id` parecen apuntar a la columna `id` de las filas de los CSV. No se ha verificado.

## Reglas y avisos técnicos

- `listar_csv` devuelve las rutas ordenadas, y los de `datasets/` aparecen antes que los dos archivos auxiliares.
- Un corte como `[:5]` sobre esa lista oculta los archivos auxiliares.
- Al leer una cabecera con `nrows=0` solo se obtienen los nombres de las columnas.
- Las rutas son relativas al notebook: `../Data/raw`.

## Funciones de `src/`

Todas en `src/data_loading.py`:

| Función | Qué hace |
|---|---|
| `CARPETA_CHECKPOINTS` | Constante con `.ipynb_checkpoints`, para descartarla |
| `listar_csv(ruta_base)` | Devuelve ordenados los CSV de `ruta_base` y sus subcarpetas, sin las copias de checkpoints. Lanza `FileNotFoundError` si la ruta no existe |
| `contar_csv_por_carpeta(ruta_base)` | Imprime cuántos CSV hay en cada carpeta |
| `mirar_cabecera(ruta_csv, n_filas=3, sep=";", **opciones)` | Lee solo las primeras filas de un CSV. `**opciones` se reenvía a `read_csv` |
| `COLUMNAS_CLAVE` | Lista de las 5 columnas de identificación |
| `cargar_columnas_clave(rutas)` | Atajo de `cargar_columnas` con las 5 columnas de identificación (se generalizó en la fase 3) |

Las funciones `cargar_eventos` (fase 2) y `cargar_columnas` (fase 3) también están en este archivo y se describen en sus fases.

## Criterios de terminado

- Se sabe cuántos archivos y eventos hay, cómo se relacionan y qué significan `train_test` y `status_type_id`.
- `src/data_loading.py` lee los CSV con `;`, ignora los checkpoints y se importa desde el notebook.
- Las notas de la fase están escritas al final de `01_exploracion.ipynb`.
