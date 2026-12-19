# Fase 2: definición del target

**Estado:** hecha.
**Subagente responsable:** `preparador-datos`.
**Notebook:** `notebooks/02_limpieza_y_target.ipynb`.
**Lee primero:** `docs/especificaciones.md` y `docs/fases/fase_01_reconocimiento.md`.

## Objetivo

Escribir la regla que asigna `0` o `1` a cada fila con la información de `event_info`, y comprobar con datos reales que hace lo que se espera. Si el target está mal, las métricas de la fase 8 no significan nada.

## Entradas y salidas

| | |
|---|---|
| Entrada | Las columnas de identificación de los 15 CSV y `event_info.csv` |
| Salida | La regla del target escrita; las columnas `target` y `zona`; el dataset sin márgenes (a nivel de fila, antes de eliminar repetidos) |

## Regla del target

- `target = 1`: la fila es de un evento `anomaly` y su `time_stamp` está entre `event_start` y `event_end`, **ambos incluidos**.
- `target = 0`: todas las demás filas, incluidas las de los eventos `normal` y las de `train`.
- **Se excluyen del dataset los márgenes.**

## Zonas

Cada fila se clasifica en una sola zona, evaluadas en este orden:

| Orden | Zona | Condición | Filas | `target` |
|---|---|---|---|---|
| 1º | `train` | `train_test == "train"` | 786.937 | 0 |
| 2º | `ventana_anomalia` | `target == 1` | 33.989 | 1 |
| 3º | `margen_anomalia` | evento `anomaly`, fuera de la ventana | 4.320 | 0 (se excluye) |
| resto | `prediction_normal` | `prediction` de eventos `normal` | 33.819 | 0 |

Tras excluir los márgenes quedan 854.745 filas, con 33.989 positivos (3,98 %).

## Preguntas resueltas

| Pregunta | Respuesta |
|---|---|
| ¿Solo los eventos `anomaly` tienen positivos? | Sí. Los 9 `normal` tienen 0 positivos |
| ¿Cuántos positivos hay por evento? | Aproximadamente días de la ventana × 144, más 1 por contar ambos extremos: 7: 4.465; 19: 2.881; 27: 8.785; 34: 3.169; 53: 6.048; 77: 8.641 |
| ¿Hay positivos en `train`? | No: todos están en `prediction`. Por eso el `train_test` oficial no sirve como división supervisada |
| ¿El estado `status_type_id` delata la anomalía? | No de forma evidente. En la ventana anómala el 94,4 % de las filas tienen estado 0, casi igual que en `prediction_normal` (94,5 %); el estado 4 (parada) es el 0,3 % |
| ¿Cómo son los márgenes? | Distintos: el 27,1 % de sus filas están en estado 1 (*derated*), frente al 3 al 6 % del resto |
| ¿Por qué hay filas de margen? | `prediction` empieza hasta 3 días antes del evento y acaba hasta 6 días después de su fin |

## Decisiones y su porqué

- **Etiquetar con la ventana de `event_info`, y no con `train_test`.** `train_test` es una partición del dataset, no una etiqueta de fallo.
- **Excluir los márgenes.** Están etiquetados como 0, pero no se comportan como funcionamiento normal: probablemente son funcionamiento restringido o controlado tras el fallo. Dejarlos enseñaría al modelo que eso es normal, y sería ruido en la etiqueta (*label noise*).
- **Coste de excluirlos:** el 0,5 % de las filas.
- **Limitación aceptada:** sin márgenes, el modelo no se enfrenta a la frontera de la anomalía, y la evaluación es algo más fácil que en una turbina real. Hay que tenerlo en cuenta al interpretar la fase 8.

## Supuestos sin confirmar

- La ventana `anomaly` es la fase previa al fallo (ver fase 1).
- La explicación del comportamiento de los márgenes (funcionamiento restringido tras el fallo) es una hipótesis: los datos solo muestran que tienen mucho más estado 1.

## Reglas y avisos técnicos

- `np.select` toma la zona de la **primera** condición que se cumple, así que el orden importa.
- `Series.map` devuelve `NaN` en silencio si un `event_id` no existe en `event_info`; por eso `etiquetar_target` comprueba antes que todos existen y lanza `ValueError` si no.
- `&` opera elemento a elemento y sus operandos llevan paréntesis, por la precedencia respecto a `<=`.
- `np.select` devuelve un array: se envuelve en una Serie con el índice de la tabla para que la asignación quede alineada.
- `.copy()` al filtrar evita el aviso `SettingWithCopyWarning`.
- Esta fase solo etiqueta y excluye márgenes a nivel de fila. Los repetidos entre archivos se tratan en la fase 3.

## Funciones de `src/`

| Archivo | Función | Qué hace |
|---|---|---|
| `data_loading.py` | `cargar_eventos(ruta_eventos)` | Lee `event_info.csv` con `;` y las fechas como `datetime` |
| `preprocessing.py` | `etiquetar_target(claves, eventos)` | Devuelve una Serie de 0 y 1 según la regla del target |
| `preprocessing.py` | `ZONAS_EXCLUIDAS` | Lista de zonas que no entran: `["margen_anomalia"]` |
| `preprocessing.py` | `asignar_zona(claves, eventos)` | Clasifica cada fila en su zona, reutilizando `etiquetar_target` |
| `preprocessing.py` | `filtrar_zonas(claves, zonas_excluidas)` | Devuelve una copia sin las zonas excluidas; lanza `ValueError` si falta la columna `zona` |

## Criterios de terminado

- Los 9 eventos `normal` tienen 0 positivos.
- `train` tiene 0 positivos.
- El total de positivos es 33.989.
- El recuento por zona es 786.937, 33.989, 33.819 y 4.320, y tras filtrar quedan 854.745 filas.
- La regla del target está escrita en el notebook.
- El informe del subagente está redactado.
