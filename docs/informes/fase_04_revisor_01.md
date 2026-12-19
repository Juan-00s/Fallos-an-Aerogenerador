# Informe: fase 04, revisor, ejecución 01

**Fecha:** 2026-11-23
**Especificaciones leídas:**
- `CLAUDE.md`
- `docs/especificaciones.md`
- `docs/fases/fase_04_division.md`
- Como contexto: `docs/fases/fase_03_limpieza.md` (decisión 11), `docs/informes/fase_04_modelador_01.md`, `docs/informes/fase_04_modelador_02.md` y `docs/informes/fase_03_revisor_02.md`.

**Material revisado:**
- `src/division.py`
- `src/preprocessing.py` (`CLAVE_FISICA`, `guardar_parquet` y `COLUMNAS_NO_VARIABLES`)
- Las celdas 16 y 17 de `notebooks/02_limpieza_y_target.ipynb`
- En `Data/processed/`: `asignacion_turbinas.json`, `train_validacion.parquet`, `test.parquet` y `datos_limpios.parquet`

**Criterio de referencia:** las decisiones del usuario del 2026-11-23:
1. test reservado por turbinas y validación cruzada por turbinas sobre el resto;
2. 1 turbina de transformador, 1 de rodamiento y 1 sana por conjunto;
3. sorteo con semilla fija;
4. 4 particiones y 8 ajustes;
5. el código en `src/division.py`;
6. el test 0, 6 y 14 queda aceptado.

**Cómo ejecuté:**
- Con `C:\Users\Usuario\anaconda3\envs\Curso_ML_DS\python.exe -B` (Python 3.14.7) y `</dev/null`, con scripts en el directorio temporal de la sesión: `rev4.py`, `rev4b.py`, `rev4c.py` y `nb.py`.
- `rev4c.py` volvió a ejecutar `guardar_division` escribiendo en una carpeta del directorio temporal, nunca en el proyecto.

## Veredicto

**Aprobado, con cambios menores.**
- La división respeta la turbina y el instante físico.
- `train_validacion` y `test` juntos reconstruyen exactamente `datos_limpios`.
- Las 4 particiones son exactamente las posibles, y los índices de los 8 ajustes son correctos.
- El sorteo es reproducible.
- No hay fugas.

Los avisos se refieren a procesos que quedaron abiertos, a las consecuencias del test sorteado para la fase 8 y a la robustez del código.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**A1. Hay procesos de Python abiertos en segundo plano.**

Lo comprobé con `ps -ef` y con `Get-CimInstance Win32_Process`.

- **Proceso del modelador** (PID de Windows 17120; PID 953 en `ps`):
  - Lleva abierto desde las 18:57:14 esperando la entrada estándar.
  - Su orden fue `... grep -n "division\|fase 4\|Fase 4" docs/especificaciones.md | head; python - <<'E' ...`.
  - El informe 02 (apartado 4) cuenta el cuelgue y que lo sustituyó por un script, pero no dice que el proceso siguiera vivo.
  - El intérprete es `C:\Users\Usuario\AppData\Local\Programs\Python\Python313\python.exe`, el Python del sistema y no el del entorno `Curso_ML_DS` que exige `CLAUDE.md`. Esa orden, al menos, se lanzó con un intérprete equivocado. Las salidas buenas sí son del entorno correcto: el único `.pyc` nuevo es `src/__pycache__/division.cpython-314.pyc`, y el entorno es Python 3.14.7.
- **Proceso mío** (PID de Windows 23260):
  - Lo dejé yo por un error al construir una orden: un `python -` con un heredoc mal formado.
  - Intenté cerrarlo con `taskkill` y se me denegó el permiso.
  - Ninguno de los dos escribe nada en el proyecto, pero conviene cerrarlos: `Stop-Process -Id 17120,23260`.

**A2. Las ventanas de avería de distintas turbinas se solapan en el tiempo, y el test toca una de ellas.**

No incumple la regla 4: el instante físico se define por turbina y fecha, y no hay ninguno repetido. Pero el parque comparte el clima, así que en esos días las turbinas sufren las mismas condiciones. Lo calculé con `rev4b.py` sobre `datos_limpios.parquet`:
- **Turbinas 14 (test) y 7 (`train_validacion`):** sus ventanas se solapan 14 días, y 2.017 instantes positivos de la 14 tienen la misma fecha y hora que un positivo de la 7.
- **Turbinas 12 y 13:** se solapan 30 días, con 4.321 instantes.
  - En las particiones 2 y 3 están en bloques distintos, así que se entrena con una y se valida con la otra en un mismo mes de julio de 2023.
  - En las particiones 0 y 1 están en el mismo bloque.
- **Turbina 6 (test):** su ventana (del 26-dic-2023 al 6-feb-2024) es posterior a todas las fechas de `train_validacion`, que acaba como muy tarde el 1-nov-2023 (turbina 7). El test de esa turbina mide también una extrapolación en el tiempo.
- **Final de las series:** en las turbinas 6, 7, 11, 12 y 14 la ventana positiva coincide con el final de los datos; la 13 tiene filas posteriores. Si algún sensor tiene deriva estacional, se puede confundir con la avería.

Puede hacer las métricas algo optimistas, en validación cruzada (particiones 2 y 3) y en test (turbina 14), si el modelo aprende condiciones ambientales de esas semanas. No pido cambiar el test, que está aceptado. Propongo anotarlo como limitación y revisar en las fases 7 y 8 la importancia de las variables ambientales (viento y temperatura exterior).

**A3. Con este test, la comprobación de sensibilidad de la fase 8 no se puede hacer tal como está escrita.**

- **`conflicto_etiqueta`:** hay 9.356 instantes en `train_validacion` y 0 en el test, porque son de las turbinas 7 y 13. Recalculado con `rev4.py`.
- **Las 2.618 filas de la turbina 13 posteriores al fallo:** la fase 3 (decisión 11) las reserva como "un caso para la comprobación de sensibilidad de la fase 8", pero toda la turbina 13 está en `train_validacion`. El informe del modelador anota lo primero y no lo segundo.

Tanto la decisión transversal del apartado 8 de la especificación como la decisión 11 de la fase 3 hay que replantearlas: o se hacen sobre la validación cruzada, o se retiran. Lo decide el usuario.

**A4. La "partición principal" se añadió sin estar pedida y su comentario no es exacto.**

- `sortear_asignacion` añade `indice_principal`, sorteado con `random.Random(semilla + 1)`, que sale 0. La decisión 4 solo pide la validación cruzada repetida con las 4 particiones.
- El informe lo declara como elección propia (apartado 3), pero en el apartado 5 pone "Desviaciones: ninguna".
- El comentario de la línea 83 de `src/division.py` dice "Segundo sorteo con la misma semilla", y el código usa `semilla + 1`. Ese `+ 1` es un valor suelto, no una constante con nombre.
- No afecta a ningún resultado, pero sin una decisión del usuario las fases 5 a 7 podrían usar la partición 0 como si fuera "la" validación.

**A5. Las celdas nuevas del notebook no se han ejecutado y no tienen salidas.**

- La celda 17 tiene `execution_count` nulo y 0 salidas. Lo vi con `nb.py`.
- La especificación dice que los notebooks contienen los resultados. El informe lo reconoce (apartado 6).
- Reproduje su efecto llamando a `guardar_division(datos_limpios, sortear_asignacion(), carpeta=<directorio temporal>)`. Los dos parquet son `equals` a los del proyecto, y el JSON es idéntico byte a byte.
- Al ejecutar la celda se reescriben los tres archivos de salida. El resultado es determinista, así que no hay riesgo, pero conviene saberlo.

**A6. Algunos casos fallan en silencio, en contra de la convención "fallar pronto" del apartado 6.** Lo probé con `rev4c.py`:
- **`separar_test`:** no comprueba que las turbinas de `datos` sean las 9 de `GRUPOS_TURBINAS`. Una turbina 99 de prueba acabó en `train_validacion` sin ningún aviso (5 filas en `train_validacion` y 0 en el test).
- **`pares_validacion_cruzada`:** con un DataFrame sin filas devuelve índices vacíos, sin error.
- **`comprobar_division`:** no comprueba que todas las turbinas de la asignación estén en los datos.

Con los datos actuales no hay ningún problema, pero sí lo habría si se regenera el parquet (fase 3, pendiente).

## 3. Sugerencias

- **Código repetido (apartado 6):**
  - `guardar_asignacion` vuelve a escribir la protección contra `raw` con el literal `"raw"`, en lugar de usar `CARPETA_RAW` o reutilizar la de `guardar_parquet`.
  - El bucle que forma los bloques en la celda 17 del notebook repite el de `comprobar_division`. Valdría una función `bloques_validacion(train_validacion, asignacion)` en `src/division.py`, que llamen las dos.
- **Rutas:** `CARPETA_SALIDA = Path("Data/processed")` es relativa al directorio de trabajo.
  - Desde `notebooks/`, `cargar_asignacion()` sin argumentos lanza `FileNotFoundError`. Lo comprobé ejecutándolo desde otra carpeta.
  - `guardar_asignacion()` sin argumentos crearía `notebooks/Data/processed`.
  - La celda 17 lo evita pasando `PROJECT_ROOT / CARPETA_SALIDA`. Conviene que las fases 5 a 7 sigan haciéndolo, o derivar la ruta de `__file__`.
- **Comentario inexacto en la celda 17:** "Solo se muestran tamaños y positivos de train_validacion y de los bloques", pero también imprime el resumen del test (filas, positivos y %). Son recuentos de la división, admitidos, pero el comentario debería decirlo.
- **NaN concentrados en la turbina 5:** de 2.263 filas con NaN, 2.014 son de la turbina 5, que está en `train_validacion`. Fuera de ella hay 244 en la 2 y 1 en la 11 y en la 12, también en `train_validacion`, y 3 en la 14, en el test (`rev4.py`).
  - No es una fuga, porque los conjuntos no comparten turbinas.
  - Pero si la fase 5 añade una columna indicadora de NaN, en la validación cruzada funcionará casi como "es la turbina 5", y la imputación ajustada en un bloque con o sin la 5 será distinta. Hay que decidirlo en la fase 5.
- **Umbrales de la fase 3:** el aviso A3 de `fase_03_revisor_02.md` (umbrales elegidos viendo todo el dataset) ahora se concreta: incluyó las turbinas de test 0, 6 y 14. En el test solo hay 3 filas con NaN (turbina 14), así que el efecto es despreciable. Sigue pendiente de aceptación explícita.
- **Nombres:** en `src/division.py` hay nombres de una letra (`p`, `d`, `n`). Se leen bien, pero la convención pide nombres claros.
- **`validar_asignacion`:** no comprueba que las 4 particiones sean distintas entre sí. Ahora lo son, como verifiqué de forma independiente.

## 4. Verificado sin problemas

Con `rev4.py`, salvo que se indique otro script:

- **Tamaños:** `datos_limpios` tiene 555.750 × 72, `train_validacion` 367.487 × 72 y el test 188.263 × 72. Las columnas y los tipos son idénticos en los tres, y `conflicto_etiqueta` se conserva.
- **Reconstrucción exacta:** `concat(train_validacion, test)`, ordenado por `CLAVE_FISICA`, es `equals` a `datos_limpios` ordenado. Además, `train_validacion` y el test son `equals`, en el mismo orden, a `datos_limpios` filtrado por `asset_id`. No hay filas completas duplicadas.
- **Separación:**
  - las turbinas de `train_validacion` son 2, 5, 7, 11, 12 y 13, y las del test 0, 6 y 14;
  - hay 0 instantes (`asset_id`, `time_stamp`) comunes;
  - hay 0 duplicados dentro de cada conjunto.
- **Cifras:**
  - `train_validacion`: 24.772 positivos (6,74 %);
  - test: 9.217 positivos (4,90 %);
  - por turbina coinciden con la especificación (6: 6.048; 7: 8.785; 11: 2.881; 12: 8.641; 13: 4.465; 14: 3.169).
  - La tabla de bloques del informe 02 coincide fila a fila con mi cálculo. Por ejemplo, en la partición 0, el bloque A ({2, 7, 11}) tiene 187.150 filas y 11.666 positivos, y el B ({5, 12, 13}) tiene 180.337 filas y 13.106 positivos.
- **Particiones:**
  - Enumeré por mi cuenta todas las particiones estratificadas de {2, 5, 7, 11, 12, 13} en 2 bloques de 3 (1 turbina por grupo): son 4, y coinciden exactamente, como conjuntos de conjuntos, con las del JSON.
  - El test y cada bloque tienen exactamente 1 turbina de transformador, 1 de rodamiento y 1 sana, y cada uno tiene positivos y negativos.
- **`pares_validacion_cruzada`:** 8 ajustes (de `p0_A->B` a `p3_B->A`). En todos:
  - las turbinas de `idx_train` y de `idx_val` son exactamente las de `turbinas_train` y `turbinas_val`;
  - los índices no se cruzan, y entre los dos cubren `train_validacion`;
  - no aparece ninguna turbina del test.
- **Reproducibilidad:**
  - `sortear_asignacion() == JSON guardado` da `True`, también con llamadas repetidas;
  - la semilla 42 da como test 0, 6 y 14, y las semillas 40 a 45 dan otros tríos, así que el sorteo depende de verdad de la semilla;
  - `random.Random(43).randrange(4)` da 0, que es el `indice_principal`;
  - la semilla es una constante con nombre (`SEMILLA_DIVISION`).
- **Uso del test:** en el código y en el notebook, sobre el test solo se calcula su separación, `comprobar_division` (turbinas, instantes y que haya las dos clases) y `resumen_conjuntos` (filas, positivos y %). No se calcula ninguna estadística de sensores, no se ajusta nada y no se toma ninguna decisión con él. El test se eligió al azar, no por sus datos.
- **Identificadores:**
  - `asset_id`, `id`, `event_id`, `time_stamp`, `train_test`, `zona`, `status_type_id`, `target` y `conflicto_etiqueta` están en `COLUMNAS_NO_VARIABLES`;
  - `src/division.py` no crea ninguna columna;
  - con la división por turbinas, una variable que identifique la turbina no puede pasar etiquetas de un conjunto a otro.
- **`Data/raw`:** `find Data/raw -newermt "2026-11-08 16:30"` no devuelve nada.
- **Archivos sueltos:** los archivos del proyecto modificados después de las 18:31 son solo los esperados (`src/division.py`, el notebook 02, los tres archivos de salida, informes y especificaciones) y `src/__pycache__/division.cpython-314.pyc`. No se creó ninguna carpeta `notebooks/Data`.
- **Notebook:** la especificación permite poner la división al final del 02 o al principio del 03, y el 03 no existe. Las celdas 16 (markdown) y 17 solo llaman a `src.division`.
- **Convenciones:**
  - todas las funciones tienen docstring;
  - nombres en español y en `snake_case`;
  - constantes al principio;
  - `ValueError` y `FileNotFoundError` en las validaciones principales;
  - `validar_asignacion` rechaza un test sin turbina de transformador (probado).
- **Informes del modelador:** siguen la plantilla y cuentan lo que no se comprobó. Todas las cifras del apartado 7 del informe 02 coinciden con mis cálculos.

## 5. No pude verificar

- **Celdas del notebook:** no ejecuté las celdas 16 y 17 dentro del notebook ni en JupyterLab, porque escriben en `Data/processed`. Comprobé su efecto ejecutando la misma llamada hacia el directorio temporal.
- **Mi propio proceso abierto (PID 23260):** no pude cerrarlo porque se me denegó el permiso para `taskkill`.
- **Impacto real del solape en el tiempo (A2):** depende de los modelos de las fases 6 y 7.
- **Kernel de JupyterLab:** no sé con qué kernel trabaja el usuario.

## Decisiones para el usuario

1. **Procesos abiertos (A1):** cerrar los PID de Windows 17120 y 23260.
2. **Comprobación de sensibilidad (A3):** ¿se hace sobre la validación cruzada o se quita del plan de la fase 8?
3. **Partición principal (A4):** ¿se mantiene `indice_principal` como referencia para las fases 5 a 7, o se quita?
4. **Solape en el tiempo de las ventanas de avería (A2):** ¿se acepta como limitación y se anota en la especificación?
5. **Especificación de la fase 4:** registrar el estado, las funciones de `src/division.py`, los nombres de los archivos de salida y la asignación sorteada (propuesta en el apartado 8 del informe del modelador).

## Scripts de comprobación

En el directorio temporal de la sesión, fuera del proyecto: `rev4.py`, `rev4b.py`, `rev4c.py` y `nb.py`.
