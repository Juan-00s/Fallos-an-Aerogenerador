# Informe: fase 04, modelador, ejecución 02

**Fecha:** 2026-11-23
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_04_division.md`; contexto: `fase_03_preparador-datos_01.md`, `fase_04_modelador_01.md`.

## 1. Objetivo y alcance

Ejecutar la división de la fase 4 con las decisiones del usuario. Sin fase 5. No se tocan `src/preprocessing.py` ni `datos_limpios.parquet`. El test solo se separa y se guarda.

## 2. Qué hice

- **`src/division.py` (nuevo):** constantes `SEMILLA_DIVISION = 42`, `GRUPOS_TURBINAS` (transformador 11/13/14, rodamiento 6/7/12, sana 0/2/5), `CARPETA_SALIDA` y nombres de archivos. Funciones: `sortear_test`, `generar_particiones`, `sortear_asignacion`, `validar_asignacion`, `guardar_asignacion` / `cargar_asignacion`, `separar_test`, `pares_validacion_cruzada` (los 8 ajustes con índices posicionales), `resumen_conjuntos`, `comprobar_division`, `guardar_division`. Solo depende de `asset_id`, así que se puede rehacer sobre un parquet regenerado ejecutando `guardar_division(datos, sortear_asignacion())`.
- **Salidas en `Data/processed/`:** `asignacion_turbinas.json`, `train_validacion.parquet`, `test.parquet`. Ambos parquet conservan las 72 columnas, incluida `conflicto_etiqueta`.
- **`notebooks/02_limpieza_y_target.ipynb`:** al final se añadió una celda markdown y una de código (con la herramienta de notebooks) que solo llaman a `src.division`. **No las he ejecutado** en el notebook (se necesita `datos_limpios` en memoria y el revisor trabaja con ese notebook); el mismo código lo ejecuté como script y salieron las cifras de abajo.

## 3. Decisiones

Decisiones del usuario (2026-11-23):
1. Test reservado por turbinas más validación cruzada por turbinas sobre el resto.
2. Cada conjunto (test y cada bloque de validación) lleva exactamente 1 turbina de transformador, 1 de rodamiento y 1 sana.
3. Selección al azar con esa estructura y semilla fija como constante (no a mano).
4. Las 6 turbinas restantes se parten en 2 bloques de 3 estratificados; CV repetida con las 4 particiones posibles, entrenando con un bloque y validando con el otro y viceversa (8 ajustes).
5. Código en `src/division.py`, ya añadido por el usuario a la tabla de archivos de `src/`.
6. Criterio del umbral: fase 6.

Elecciones mías de implementación (no cubiertas explícitamente):
- Sorteo con `random.Random(42)` sobre listas ordenadas. La partición "principal" se sortea con `random.Random(43)` entre las 4 (`indice_principal`).
- Con 3 grupos hay 2^3/2 = 4 particiones sin orden de bloques; el bloque A de cada una es el que contiene la menor turbina de transformador restante.
- Formato JSON para la asignación, y dos parquet (`train_validacion` y `test`) en lugar de tres: no hay `validation.parquet` fijo, porque la validación son los bloques de las particiones.
- Notebook: final del 02 (la especificación permite 02 o 03; el 03 no existe aún).

## 4. Problemas

- Un comando con una orden `python` sin script (heredoc vacío) se quedó colgado esperando la entrada. Lo sustituí por un script en el directorio temporal con `</dev/null`. No dejó ningún efecto en el proyecto.

## 5. Desviaciones respecto a la especificación

Ninguna.

## 6. Qué no pude comprobar

- Las celdas nuevas del notebook no se ejecutaron dentro del notebook (ver apartado 2).
- Que los tipos de avería (transformador y rodamiento) dependan de sensores distintos.
- Cómo afectarán a la división los cambios que decida la revisión de la fase 3, si regeneran el parquet. La asignación no cambia (depende solo de `asset_id`), pero las cifras sí podrían.

## 7. Cifras clave

Salen del script de comprobación, con `datos_limpios.parquet` (555.750 filas).

**Asignación sorteada (semilla 42):**
- **Test:** turbinas 0 (sana), 6 (rodamiento) y 14 (transformador).
- **Restantes:** 2, 5 (sanas), 7, 12 (rodamiento) y 11, 13 (transformador).
- **Partición principal** (índice 0): bloque A = {2, 7, 11}, bloque B = {5, 12, 13}.

| Conjunto | Turbinas | Filas | Positivos | % |
|---|---|---|---|---|
| train_validacion | 2, 5, 7, 11, 12, 13 | 367.487 | 24.772 | 6,74 |
| test | 0, 6, 14 | 188.263 | 9.217 | 4,90 |

| Partición | Bloque | Turbinas | Filas | Positivos | % |
|---|---|---|---|---|---|
| 0 (principal) | A | 2, 7, 11 | 187.150 | 11.666 | 6,23 |
| 0 | B | 5, 12, 13 | 180.337 | 13.106 | 7,27 |
| 1 | A | 5, 7, 11 | 175.988 | 11.666 | 6,63 |
| 1 | B | 2, 12, 13 | 191.499 | 13.106 | 6,84 |
| 2 | A | 2, 11, 12 | 191.737 | 11.522 | 6,01 |
| 2 | B | 5, 7, 13 | 175.750 | 13.250 | 7,54 |
| 3 | A | 5, 11, 12 | 180.575 | 11.522 | 6,38 |
| 3 | B | 2, 7, 13 | 186.912 | 13.250 | 7,09 |

Comprobaciones ejecutadas (`comprobar_division` y a mano):
- 367.487 + 188.263 = 555.750: no se pierde ni se duplica ninguna fila.
- 0 turbinas y 0 instantes (`asset_id`, `time_stamp`) en común entre `train_validacion` y `test`, y 0 duplicados dentro de cada uno.
- Cada bloque y el test tienen positivos y negativos, y cada uno tiene 1 turbina de cada grupo (`validar_asignacion`).
- `pares_validacion_cruzada` da 8 ajustes con tamaños que coinciden con los bloques de la tabla.
- Reproducibilidad: `sortear_asignacion() == cargar_asignacion()` es `True`.
- `conflicto_etiqueta`: 9.356 instantes en `train_validacion` y **0 en test**, porque los conflictos son de las turbinas 7 y 13. La comprobación de sensibilidad de la fase 8 no tendrá nada que quitar en test.
- No se ha escrito en `Data/raw/`. Para separar el test solo se calcularon filas, positivos y proporción, sin mirar sensores.

## 8. Propuestas de cambio en la especificación

1. Registrar en la fase 4 la asignación sorteada, los nombres de salida (`asignacion_turbinas.json`, `train_validacion.parquet`, `test.parquet`) y que no hay `validation.parquet` fijo.
2. Añadir a la fase 4 las funciones de `src/division.py` y los criterios de terminado (apartado 7).
3. Anotar que, tras el sorteo, el test no tiene `conflicto_etiqueta`.

## 9. Preguntas para el usuario

1. La sorteada deja el test con las turbinas 0, 6 y 14 (4,90 % de positivos). ¿Se acepta tal cual? Cambiar la semilla altera todo y no debería hacerse tras ver resultados.
2. La turbina 5 (con todos los NaN de la fase 3) cae en train_validacion, y la 0 (sin NaN) en test. Es consecuencia del sorteo, no hay nada que decidir salvo que se quiera otra semilla.

Limitaciones (conocidas por el usuario):
- (a) La proporción de 2/3 de turbinas con avería es la del dataset seleccionado, no la del mundo real: la precisión en test será optimista.
- (b) El % de positivos varía entre conjuntos (4,90 % test, 6,01 a 7,54 % en bloques) y no se corrige.
- (c) Con 2 eventos en test la estimación final es ruidosa.
- Además: cada ajuste de la validación cruzada entrena con solo 3 turbinas, es decir, un único evento de transformador y uno de rodamiento.
