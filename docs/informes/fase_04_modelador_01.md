# Informe: fase 04, modelador, ejecución 01

**Fecha:** 2026-11-23
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md`, `docs/fases/fase_04_division.md`. Como contexto, `docs/informes/fase_03_preparador-datos_01.md` y `src/preprocessing.py`.

## 1. Objetivo y alcance

Dividir `Data/processed/datos_limpios.parquet` en train, validation y test por turbina. **No se ha hecho la división:** las cinco "Decisiones por tomar" de la fase 4 son del usuario, y todo lo demás (qué turbinas van a qué conjunto, qué se guarda, dónde vive el código) depende de ellas. Este informe aporta la evidencia y una recomendación.

## 2. Qué hice

- Solo lectura: cargué el parquet (solo `asset_id`, `time_stamp`, `target`, `zona`, `event_id`, `conflicto_etiqueta`, `train_test`) con un script en el directorio temporal y calculé tamaños, positivos y solapes por turbina.
- No creé ni modifiqué nada en `src/`, `notebooks/`, `models/` ni `Data/`. No toqué los archivos de la fase 3.
- No se ha abierto ningún dato de test (aún no existe).

## 3. Decisiones y por qué

Ninguna tomada. Evidencia para decidir (todo sale del parquet):

| Turbina | Filas | Positivos | % positivos | Filas `prediction_normal` | `conflicto_etiqueta` | Tipo de anomalía (`event_info`) | Ventana positiva |
|---|---|---|---|---|---|---|---|
| 0 | 53.514 | 0 | 0 | 1.297 | 0 | - | - |
| 2 | 66.154 | 0 | 0 | 14.113 | 0 | - | - |
| 5 | 54.992 | 0 | 0 | 2.449 | 0 | - | - |
| 6 | 73.001 | 6.048 | 8,28 | 1.983 | 0 | rodamiento rotor 2 | 26-dic-2023 a 6-feb-2024 |
| 7 | 61.116 | 8.785 | 14,37 | 0 | 4.891 | rodamiento principal | 1-sep-2023 a 1-nov-2023 |
| 11 | 59.880 | 2.881 | 4,81 | 0 | 0 | transformador | 3-feb-2023 a 23-feb-2023 |
| 12 | 65.703 | 8.641 | 13,15 | 0 | 0 | rodamiento rotor | 1-jun-2023 a 31-jul-2023 |
| 13 | 59.642 | 4.465 | 7,49 | 2.215 | 4.465 | transformador | 1-jul-2023 a 1-ago-2023 |
| 14 | 61.748 | 3.169 | 5,13 | 0 | 0 | transformador | 24-ago-2023 a 15-sep-2023 |

Comprobaciones: 555.750 filas, 0 duplicados por (`asset_id`, `time_stamp`), así que dividir por `asset_id` garantiza por construcción que ningún instante físico esté en dos conjuntos. Cada turbina tiene exactamente una ventana anómala. Los 4.465 conflictos de la turbina 13 y los 4.891 de la 7 son todos de filas con `target = 1`.

Hechos relevantes:
- Hay 3 turbinas con anomalía de transformador (11, 13, 14; 2.881 a 4.465 positivos) y 3 de rodamiento (6, 7, 12; 6.048 a 8.785).
- Cualquier conjunto de evaluación con una sola turbina con anomalía tiene un solo evento y un solo tipo de fallo.
- Las turbinas 0, 2 y 5 aportan 174.660 filas negativas. La 5 contiene todos los NaN de sondas de la fase 3 (2.014 filas), todas en `train`.

### Decisión 1: esquema de evaluación
- (a) **Hold-out** de turbinas: simple, el test es una sola partición. Con 6 turbinas con positivos, validation y test quedarían con 1 turbina cada uno como mínimo, y las métricas dependen de un único evento.
- (b) **Validación cruzada por grupos (leave-one-turbine-out)** sobre las turbinas no reservadas, más un test aparte. Aprovecha mejor los datos y permite ver la variación entre turbinas.
- **Recomendación:** (b) con test reservado. Se separan primero las turbinas de test (decisión 3) y sobre el resto se usa `LeaveOneGroupOut` o `GroupKFold` por `asset_id` como validation. El umbral y los hiperparámetros se eligen con las predicciones de validation de todos los pliegues. El test se abre una vez, en la fase 8. Coste: el código de las fases 5 a 7 es algo más complejo, y las métricas de validation se agregan entre pliegues.

### Decisión 3: cuántas turbinas con anomalía en test (y validation)
- **Recomendación:** 2 turbinas con anomalía en test, una de cada tipo, para que el test cubra los dos mecanismos. Quedan 4 (2 de cada tipo) para la validación cruzada: con 4 pliegues cada validation tiene 1 turbina con anomalía.
- Elección concreta (propuesta, sin mirar sus datos más allá de lo de la tabla): transformador **13** (4.465 positivos; es la que tiene `prediction_normal` propio) y rodamiento **6** (6.048 positivos), o cualquier otro par equilibrado. Con ese reparto el test tendría 10.513 positivos y el resto 23.476 (turbinas 7, 11, 12 y 14). La semilla solo sirve si se elige el par al azar entre los 9 posibles (3 x 3); si el usuario fija el par, no hace falta.
- Alternativa: 1 turbina en test. Deja más datos para entrenar pero el test sería un único evento de un único tipo.

### Decisión 2: dónde van 0, 2 y 5 (solo negativos)
- Si todas fueran a train, validation y test no tendrían falsas alarmas "limpias" de turbinas sin fallo, pero tampoco se perdería nada. Si todas van a evaluación, se diluye la proporción de positivos (con 6 y 13 en test: 10.513 positivos de 132.643 filas = 7,9 %; si se añaden 0, 2 y 5: 307.303 filas = 3,4 %; cálculo aritmético sobre la tabla).
- **Recomendación:** reservar una para test (la 0, la más corta y sin NaN de la fase 3, 53.514 filas) y dejar 2 y 5 en el conjunto de entrenamiento y validación cruzada, para que cada pliegue de validación vea negativos puros. Sin ellas en test, el test no mediría falsas alarmas en una turbina sana. Es una recomendación débil: la alternativa de mandar las tres a train/validación es defendible y simple.

### Decisión 4: umbral
La spec ya lo fija: con validation. Propongo elegirlo sobre la curva Precision-Recall de las predicciones fuera de pliegue. Falta decidir el criterio (por ejemplo, máximo F1 o un recall mínimo). Es una decisión de las fases 6 y 7 que se puede dejar pendiente hasta entonces.

### Decisión 5: dónde vive el código
- **Recomendación:** un archivo nuevo `src/division.py` (la fase 3 está en revisión y `preprocessing.py` ya es largo). La tabla del apartado 4 de las especificaciones no lo lista; habría que añadirlo.
- Funciones previstas: `asignar_conjuntos(turbinas_por_conjunto)` (valida que no se repita ninguna turbina y que estén las 9), `guardar_asignacion` / `cargar_asignacion` (CSV o JSON en `Data/processed/`), `dividir_por_turbina(datos, asignacion)`, `resumen_conjuntos(datos)` (filas, positivos y proporción) y `comprobar_division(...)` (sin turbinas ni instantes repetidos, positivos y negativos en cada conjunto de evaluación). Conservan `conflicto_etiqueta`.

## 4. Problemas

Ninguno técnico. El parquet de la fase 3 se leyó sin errores.

## 5. Desviaciones respecto a la especificación

Ninguna. No avancé más allá de la evidencia porque las cinco decisiones están abiertas.

## 6. Qué no pude comprobar

- Que el reparto elegido deje los conjuntos con positivos: se comprueba al aplicarlo.
- Que los tipos de fallo de las turbinas dependan de sensores distintos (lo dice la fase 4, no lo he verificado).
- El tipo de fallo sale de `event_description` de `event_info.csv` (lectura directa), no de una clasificación propia.

## 7. Cifras clave

Todas en la tabla del apartado 3, calculadas con un script de solo lectura sobre `Data/processed/datos_limpios.parquet`. Totales: 555.750 filas, 33.989 positivos, 0 duplicados de instante físico.

## 8. Propuestas de cambio en la especificación

1. Añadir `division.py` a "Archivos de `src/`" (apartado 4) si se acepta la decisión 5.
2. Fijar el nombre de la asignación, por ejemplo `Data/processed/asignacion_turbinas.json`, y de los conjuntos (`train.parquet`, `validation.parquet`, `test.parquet`). Con validación cruzada por grupos no hay un `validation.parquet` fijo: si se elige (b), el conjunto "train y validación" se guarda junto y los pliegues se derivan de la asignación.
3. Los notebooks: la división iría en el `03_modelos.ipynb` (principio) o en el 02 (final); hay que escoger uno.

## 9. Preguntas para el usuario

1. **Esquema:** ¿(a) hold-out o (b) validación cruzada por turbinas con test reservado (recomendada)?
2. **Turbinas de test:** ¿2 con anomalía, una de cada tipo? ¿Cuáles? (propuesta: 13 y 6, o elegir al azar con semilla entre los 9 pares).
3. **Turbinas 0, 2 y 5:** ¿una (la 0) a test y las otras dos a entrenamiento/validación, o todas a entrenamiento/validación?
4. **Criterio del umbral** (puede esperar a la fase 6).
5. **Código en `src/division.py`** y nombres de salida del apartado 8.
