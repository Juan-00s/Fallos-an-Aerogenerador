# Informe: fases 01 a 03, revisor, ejecución 01

**Fecha:** 2026-11-23
**Especificaciones leídas:** `docs/especificaciones.md`, `docs/fases/fase_01_reconocimiento.md`, `fase_02_target.md`, `fase_03_limpieza.md` y `.claude/agents/revisor.md`
**Material revisado:** `src/data_loading.py`, `src/preprocessing.py`, `notebooks/01_exploracion.ipynb` y `notebooks/02_limpieza_y_target.ipynb` (celdas y salidas guardadas, leídas desde el JSON). Además recalculé todo desde los CSV crudos con un script propio que no usa `src/`. No había informes en `docs/informes/`.

**Cómo ejecuté:** con `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe`, solo leyendo. `CLAUDE.md` no existe, así que localicé el intérprete a mano. Los scripts de comprobación están fuera del proyecto, en el directorio temporal de la sesión (`verif.py` y `huecos.py`). Importé `src` con `-B` para no generar archivos `.pyc`. No modifiqué ningún archivo del proyecto.

---

## Resumen

Todas las cifras de las especificaciones de las fases 1, 2 y 3 coinciden con mi recálculo independiente. No hay ningún error que invalide resultados. Encontré dos problemas de proceso y varios incumplimientos de las convenciones:

- **Fase 3 sin terminar.** No hay salida en `Data/processed/`, falta la decisión sobre los valores raros, no hay notas de fase en el notebook y no hay informe.
- **Columnas que contienen el target.** La tabla resultante incluye columnas que delatan el target (`zona`, `id`, `train_test`, `event_id`) y que habrá que excluir de forma explícita antes de modelar.

## 1. Críticos

No encontré nada que invalide los resultados ya obtenidos. Hay dos puntos que serán críticos si no se atienden antes de la fase 4 o la 5:

**C1. La tabla limpia lleva columnas que codifican el target (riesgo de fuga en la fase 5).**
- `zona == "ventana_anomalia"` equivale exactamente a `target == 1`.
- Todos los positivos tienen `train_test == "prediction"`.
- **`id`:** todos los positivos tienen `id` entre 52.531 y 61.631. Entre los negativos, solo el 5 % tiene `id >= 52.000`. Un árbol separaría las clases casi solo con `id`.
- `event_id`, `time_stamp` y `asset_id` también identifican el evento.

La especificación ya prohíbe identificadores como variables, pero ni la fase 3 ni el notebook dejan escrita la lista de columnas que no son variables. Además, tras quitar los repetidos, el `id` conservado procede del archivo ganador, así que ni siquiera es coherente dentro de una turbina.

Propuesta: fijar en la especificación una constante (por ejemplo `COLUMNAS_NO_VARIABLES`) y decidir si `status_type_id` entra o no como variable. Esto último no está cubierto (regla 7), así que hay que preguntarlo al usuario.

**C2. Faltan archivos de la fase 0 de los que dependen las protecciones.**
- No existen `CLAUDE.md`, `README.md`, `.claude/settings.json` (el apartado 4 dice que "protege Data/raw") ni `src/__init__.py`.
- Comprobado con `ls -la` en la raíz, `.claude/` y `src/`.

Está fuera de las fases 1 a 3, pero sin `settings.json` no hay ninguna protección técnica de `Data/raw/`. El import `from src...` funciona igualmente porque Python trata `src` como paquete de espacio de nombres.

## 2. Avisos

**A1. Fase 3 incompleta.**
- `Data/processed/` está vacía y la última celda del notebook 02 (celda 11) está vacía y sin ejecutar.
- No hay notas de la fase 3 en el notebook: el único markdown es la celda 3, de la fase 2.
- Los criterios de terminado de la fase 3 están "por definir" y no hay informe.

**A2. Valores raros sin decisión.** No están cubiertos por la especificación, así que según la regla 7 hay que llevarlos al usuario. Celdas 9 y 10 del notebook 02:
- `sensor_0` a `sensor_3` tienen valores de unos 4,29e9 (cerca de 2^32, probablemente un desbordamiento): 4, 2, 4 y 2 filas.
- `sensor_5` tiene un mínimo de -285.727.
- `sensor_6` (velocidad del viento) tiene un mínimo de -15 y se satura en 61,28 (290 filas, turbina 2).
- `sensor_52` está por debajo de -50 en 2.005 filas, todas de la turbina 5.
- `sensor_13` (tensión L1) vale 0 en 297 filas.
- 10 filas tienen 5 o más temperaturas a 0.

**A3. Riesgo de fuga al tratar los valores raros.** Los percentiles p0.1 y p99.9 de la celda 9 se calculan sobre el dataset completo, que incluye el futuro test. Como exploración es aceptable. Pero si la decisión se basa en umbrales estadísticos (recortar en p99.9, imputar con la media), debe ajustarse solo con train en la fase 5. Las reglas físicas fijas (por ejemplo, valor > 4e9 pasa a NaN) no tienen ese problema.

**A4. Los huecos de la fase 3 describen otra tabla.** Los "91 huecos" se calcularon por evento, antes de quitar los repetidos y los márgenes por instante (celda 6 del notebook 02, sobre `datos`). En el dataset final, calculado por turbina, hay **78 huecos**. Algunos son nuevos o más largos:
- turbina 13: 5 días y 10 minutos (el margen posterior del evento 7, quitado por instante);
- turbina 12: 3 días y 10 minutos;
- turbina 7: 2 días y 10 minutos.

Importa si se construyen variables temporales. Hay que corregir la cifra o aclarar a qué tabla se refiere.

**A5. Reproducibilidad del notebook 01 no demostrada.** Los `execution_count` están desordenados: celdas 5 a 9 con 9, 7, 10, 12 y 13. No se ejecutó de arriba abajo en una sola pasada. El notebook 02 sí está en orden (1 a 10).

**A6. Cifra fija en el código.** En la celda 8 del notebook 02 aparece `556902 - len(datos_unicos)`: el número 556.902 está escrito a mano. Es 854.745 - 297.843, y si cambia cualquier paso, el "1.152" impreso queda mal sin avisar. En la celda 10, el comentario "(las 297 filas)" también es una cifra fija.

**A7. Cifras de la especificación sin respaldo en los notebooks.**
- Los porcentajes de `status_type_id` por zona (94,4 %, 94,5 % y 27,1 %) de la fase 2 no se calculan en ningún notebook. Los verifiqué: ventana 94,4 %, `prediction_normal` 94,5 %, margen 27,1 % en estado 1.
- El supuesto "`event_start_id` y `event_end_id` apuntan a `id`" sigue figurando como no verificado en la fase 1. Lo verifiqué: coincide en los 15 eventos, en inicio y en fin. Se puede pasar a "confirmado".

**A8. Datos posteriores al fallo en la turbina 13.** El evento `normal` 2 empieza justo después del evento `anomaly` 7 (fallo hasta el 1 de agosto de 2023). Quedan **2.618 filas** de la turbina 13 posteriores al 1 de agosto con `target = 0`: 2.215 de `prediction_normal` y 403 de `train`. El 97,9 % está en estado 0, así que no parece funcionamiento restringido. No es una fuga, pero es la única turbina con datos posteriores al fallo y conviene que el usuario lo sepa para la división de la fase 4.

**A9. Escritura en `Data/raw/` por Jupyter.** Existen `Data/raw/.ipynb_checkpoints/README-checkpoint.md` y `Data/raw/Wind Farm B/.ipynb_checkpoints/event_info-checkpoint.csv`. Las carpetas son del 8 de noviembre, a las 16:20 y las 16:29, así que se crearon al abrir esos archivos en JupyterLab. Los datos originales no se modificaron: todos los CSV y README conservan la fecha de la descarga, el 8 de noviembre a las 15:55. Aun así, es técnicamente una escritura en `raw`. `listar_csv` descarta bien el `event_info-checkpoint.csv`.

## 3. Sugerencias

- **S1.** Pasar a `src/` la función `resumir_filas` (celda 10 del notebook 02) y la lectura de `feature_description.csv` (celda 9 del notebook 01 y celda 5 del notebook 02).
- **S2.** Añadir a `filtrar_zonas`, `asignar_zona` y `etiquetar_target` una comprobación de las columnas necesarias (`event_id`, `time_stamp` y `train_test`), como ya hace `eliminar_lecturas_repetidas`.
- **S3.** Definir constantes para los nombres de zona y etiqueta (`"train"`, `"anomaly"`, `"ventana_anomalia"`, etc.), que ahora están escritos a mano en `preprocessing.py`, líneas 44 a 52.
- **S4.** En `cargar_columnas`, si ningún archivo tiene nombre numérico, `pd.concat([])` falla con "No objects to concatenate". Mejor lanzar un `ValueError` propio y claro.
- **S5.** En las celdas 4 del notebook 01 y 0 del notebook 02, si `ruta_eventos` es `None`, el código sigue y falla después con un error confuso. Mejor lanzar un `FileNotFoundError`.
- **S6.** Recalcular `etiquetar_target` una sola vez en el notebook 02 (ahora se hace en las celdas 1 y 2) y usar `cargar_eventos` también en el notebook 01 (celda 5).

## 4. Verificado sin problemas

Recálculo independiente:

- **Estructura:** 15 CSV de 257 columnas cada uno, los 15 con columnas idénticas, 63 `_avg`.
- **Volumen y fechas:** 859.065 filas (786.937 `train` y 72.128 `prediction`). Rango de fechas del 1 de enero de 2022 al 6 de febrero de 2024. Estados presentes: solo 0, 1, 4 y 5.
- **Correspondencia archivo y evento:** cada archivo tiene una sola turbina y coincide con la de `event_info` en los 15.
- **Zonas:** `train` 786.937, `ventana_anomalia` 33.989, `prediction_normal` 33.819 y `margen_anomalia` 4.320. Tras filtrar quedan 854.745 filas.
- **Positivos:** 0 en `train` y en los eventos `normal`. Por evento: 7: 4.465; 19: 2.881; 27: 8.785; 34: 3.169; 53: 6.048; 77: 8.641.
- **Repetidos:** 297.843 instantes con exactamente 2 copias, idénticas en los 63 sensores.
- **Conflictos:** 9.356 instantes, con el desglose de la especificación (turbina 7: 4.891, 3.025 y 1.866; turbina 13: 4.465 y 4.465).
- **Márgenes que reaparecen:** 1.152.
- **Resultado final:** 555.750 filas, 33.989 positivos (6,12 %) y recuentos por turbina idénticos a los de la tabla de la fase 3.
- **`eliminar_lecturas_repetidas`:** probada con un caso de juguete con índice desordenado. El 1 prevalece, marca el conflicto, quita el instante de margen y lanza `ValueError` si falta `target`. `etiquetar_target` lanza `ValueError` ante un `event_id` desconocido.
- **Lectura:** siempre con `sep=";"` y con `usecols` en las cargas grandes. `listar_csv` ignora los checkpoints.
- **Sin ajustes ni test todavía:** no hay ningún transformador ajustado ni ningún conjunto de test, así que no hay fugas de ajuste ni uso del test en las fases 1 a 3.

## 5. No pude verificar

- **Salidas recortadas.** Algunas salidas largas del notebook 01 se ven recortadas en mi volcado (celdas 7 y 8). Las cifras equivalentes las recalculé, pero no comprobé que el texto completo de esas salidas coincida.
- **Ejecución de arriba abajo.** No re-ejecuté los notebooks, para no modificarlos. Por eso no sé si el notebook 01 funciona ejecutado en orden.
- **`status_type_id` como variable.** No pude saber si el usuario quiere usarlo como variable (no está especificado).
- **Supuestos de dominio.** Que la ventana sea la fase previa al fallo y la causa del comportamiento de los márgenes son supuestos que no se pueden verificar con los datos.

---

## Respuestas por fase

### Fase 1 (reconocimiento)

1. **Hecho y cumple:** `listar_csv` usa `sep=";"` e ignora los checkpoints; se importa desde el notebook mediante `sys.path`; las notas de la fase están al final (celda 10); todas las cifras de la fase son correctas.
2. **Hecho pero no cumple:**
   - `src/data_loading.py`: `listar_csv` (línea 10), `contar_csv_por_carpeta` (línea 21) y `mirar_cabecera` (línea 28) llevan un comentario en línea en lugar de docstring, y con erratas ("incluyebdo", "d las"). El comentario de la línea 29 está desfasado: `sep` ya es un parámetro. La constante `COLUMNAS_CLAVE` está en la línea 34, no al principio del archivo.
   - Notebook 01: la celda 5 lee `event_info.csv` con `pd.read_csv` en lugar de usar una función de `src`; en la celda 4, si `ruta_eventos` es `None` pero `ruta_features` existe, entra en el `else` y llama a `mirar_cabecera(None)`; los `execution_count` están desordenados (A5).
3. **Falta:** actualizar el supuesto de `event_start_id` y `event_end_id`, que ya está verificado (A7); el informe, que no es obligatorio en esta fase porque no tiene subagente.
4. **Fugas:** ninguna.
5. **Convenciones:** las de la respuesta 2.

### Fase 2 (target)

1. **Hecho y cumple:** la regla del target, con los dos extremos incluidos; el orden de las zonas en `np.select`; el `ValueError` si falta un evento; `filtrar_zonas` hace `.copy()`; la regla está escrita en el notebook (celda 3); todas las cifras de los criterios de terminado son correctas.
2. **Hecho pero no cumple:**
   - `src/preprocessing.py`: `ZONAS_EXCLUIDAS` está en la línea 33, no al principio; los nombres de zona y etiqueta están escritos a mano en la lógica (líneas 44 a 52); `asignar_zona` y `filtrar_zonas` no comprueban todas las columnas necesarias.
   - Notebook 02: los porcentajes de estado de la especificación no aparecen calculados (A7); el target se calcula dos veces (celdas 1 y 2).
3. **Falta:** el informe del subagente, que es un criterio de terminado de la fase 2 y no existe.
4. **Fugas:** ninguna en esta fase. Se crean las columnas `zona` y `train_test`, que codifican el target y deben quedar fuera de las variables (C1).
5. **Convenciones:** las de la respuesta 2.

### Fase 3 (limpieza)

1. **Hecho y cumple:** la carga solo de las columnas `_avg` y de identificación; los diagnósticos de tipos, nulos, infinitos y columnas constantes; la eliminación de repetidos por instante físico, con 0 duplicados restantes; la prevalencia de `target = 1` y la columna `conflicto_etiqueta`; la exclusión de márgenes por instante; todas las cifras de "Resultado actual".
2. **Hecho pero no cumple:**
   - `src/preprocessing.py`: hay un `import` en mitad del archivo (línea 65); `CLAVE_FISICA` está en la línea 77, con el comentario de la línea 76 mal sangrado.
   - Notebook 02: la celda 4 define `COLUMNAS_ID`, que repite `COLUMNAS_CLAVE`; la celda 7 redefine `CLAVE_FISICA` dentro del notebook, y la celda 8 la vuelve a importar de `src`; en la celda 8 la cifra 556.902 está escrita a mano (A6); la celda 10 define `resumir_filas` en el notebook y no en `src`.
   - `docs/fases/fase_03_limpieza.md`: la cifra de huecos no corresponde a la tabla final (A4).
3. **Falta:** la decisión sobre los valores raros (A2); la lista de columnas que no son variables (C1); guardar el resultado en `Data/processed/`; las notas de la fase en el notebook; los criterios de terminado; el informe del subagente.
4. **Fugas:** los márgenes y los repetidos están bien resueltos: ningún instante queda duplicado. Quedan dos riesgos para las fases siguientes: las columnas que delatan el target (C1) y los umbrales estadísticos calculados sobre el dataset completo (A3). Los datos posteriores al fallo en la turbina 13 (A8) son un aviso para la división, no una fuga.
5. **Convenciones:** las de la respuesta 2.

---

## Veredicto

- **Fase 1: lista para avanzar.** Los cambios pendientes son de estilo y de documentación.
- **Fase 2: lista para avanzar en cuanto a datos**, porque todas las cifras son correctas. Formalmente le falta el informe exigido en sus criterios.
- **Fase 3: necesita cambios.** No está cerrada.

## Lista priorizada de cambios

1. Decidir con el usuario qué columnas no son variables (`id`, `zona`, `train_test`, `event_id`, `time_stamp`, `asset_id`, `conflicto_etiqueta`) y si `status_type_id` entra o no, y dejarlo como constante en `src/` (C1).
2. Decidir con el usuario el tratamiento de los valores raros, prefiriendo reglas físicas fijas o un ajuste solo con train (A2 y A3).
3. Cerrar la fase 3: definir los criterios de terminado, guardar en `Data/processed/`, escribir las notas en el notebook 02 y redactar el informe del `preparador-datos`.
4. Crear lo que falta de la fase 0, sobre todo `.claude/settings.json`, que protege `Data/raw`, y además `CLAUDE.md` y `src/__init__.py` (C2). Borrar las carpetas `.ipynb_checkpoints` de `Data/raw/` es decisión del usuario (A9).
5. Corregir la cifra de huecos de la fase 3, que en la tabla final son 78 por turbina, y anotar los datos posteriores al fallo de la turbina 13 para la fase 4 (A4 y A8).
6. Quitar las cifras fijas de la celda 8 del notebook 02 y las definiciones repetidas de `CLAVE_FISICA` y `COLUMNAS_ID` (A6).
7. Cumplir las convenciones de `src/`: docstrings en `data_loading.py`, constantes e imports al principio de cada archivo, constantes para las zonas, y comprobación de columnas en `asignar_zona` y `filtrar_zonas` (S2 y S3).
8. Pasar `resumir_filas` y la lectura de `feature_description` a `src/`, y re-ejecutar el notebook 01 de arriba abajo (S1 y A5).
9. Proponer al usuario que actualice la especificación: el supuesto de `event_start_id` y `event_end_id` está verificado, y los porcentajes de estado de la fase 2 deben calcularse en el notebook (A7).

## Propuestas de cambio en la especificación

- Añadir a la fase 3 una lista de columnas que no son variables y los criterios de terminado.
- Precisar que la cifra de huecos se refiere a la tabla final por turbina.

## Preguntas para el usuario

1. ¿`status_type_id` entra como variable?
2. ¿Qué hacer con los valores de unos 4,29e9 en `sensor_0` a `sensor_3`, con el -15 y la saturación en 61,28 de `sensor_6`, con el grupo de valores por debajo de -50 de `sensor_52` (turbina 5) y con las filas de tensión 0?
3. ¿Se conservan las 2.618 filas de la turbina 13 posteriores al fallo del evento 7?
