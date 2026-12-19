# Especificaciones del proyecto: detección de fallos en aerogeneradores

Documento global. Cada subagente lo lee junto con el archivo de su fase (`docs/fases/`).

> Las cifras de este documento son las mínimas de referencia, para que un subagente pueda comprobar su propio trabajo. Las cifras de evidencia completas se incorporarán al terminar el proyecto, a partir de los informes de `docs/informes/`.

## 1. Objetivo

Construir un **clasificador binario** que, a partir de las lecturas SCADA de un aerogenerador (una cada 10 minutos), detecte si la turbina está en la **fase anómala previa a un fallo** (1) o en funcionamiento normal (0), para avisar **antes** de la avería.

Es un proyecto de refuerzo tras el tema de árboles de decisión y ensembles del curso de ML y Data Science. Se comparan tres modelos de scikit-learn con los mismos datos y las mismas métricas:

1. Árbol de decisión (baseline).
2. Random Forest (bagging, reduce la varianza).
3. Gradient Boosting (reduce el sesgo).

## 2. Datos

- **Dataset:** CARE to Compare (Zenodo, Fraunhofer IEE), **parque eólico B** (offshore, anonimizado), versión más reciente.
- **Ubicación:** `Data/raw/Wind Farm B/`
  - `datasets/`: 15 CSV de datos, uno por evento (el nombre del archivo es el `event_id`, por ejemplo `19.csv`).
  - `event_info.csv`: una fila por evento, con su etiqueta y su ventana de tiempo.
  - `feature_description.csv`: descripción de los 63 sensores.
- **Formato:** CSV con separador `;` (no coma).
- **Cada CSV de datos:** 257 columnas = 5 de identificación (`time_stamp`, `asset_id`, `id`, `train_test`, `status_type_id`) + 63 sensores × 4 estadísticos (`_avg`, `_max`, `_min`, `_std`).
- **Variables de trabajo:** solo las columnas `_avg` (la documentación del parque B avisa de que `_min`, `_max` y `_std` son poco fiables).
- **Volumen:** 859.065 filas en total entre los 15 archivos.

Detalle de las columnas, los identificadores y los códigos: `docs/fases/fase_01_reconocimiento.md`.

## 3. Entorno

- Windows, Anaconda Navigator, JupyterLab, entorno `Curso_ML_DS`.
- **Kernel de los notebooks:** cada notebook debe tener guardado el kernel del entorno `Curso_ML_DS` (en JupyterLab: *Kernel > Change Kernel*, y guardar). Si no lo tiene, una ejecución automática (por ejemplo con `nbconvert`) usa el Python que encuentre, que puede ser el del sistema y no el del entorno. Hay dos kernels llamados `python3` (el del entorno y el del Python del sistema), así que **los subagentes ejecutan los notebooks siempre con el Python del entorno**: `C:/Users/Usuario/anaconda3/envs/Curso_ML_DS/python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 <notebook>`, nunca con `jupyter nbconvert` a secas. Después comprueban que `metadata.language_info.version` es la del entorno.
- Python con pandas, numpy y scikit-learn. Rutas con `pathlib`.
- **MLflow 3.18** (instalado con pip en el entorno el 2026-11-28) para el registro de experimentos de las fases 6 a 8 (apartado 14).
- Los notebooks viven en `notebooks/` y usan rutas relativas (`../Data/raw`).

## 4. Estructura de carpetas

Se usan los nombres reales del proyecto: la carpeta de datos es `Data` (con mayúscula).

```
Proyecto Arboles de decision/
├── CLAUDE.md                     contexto común y corto
├── README.md
├── .claude/
│   ├── settings.json             reglas de permisos (protegen Data/raw, mlflow.db y mlartifacts/)
│   └── agents/                   definición de los subagentes
├── docs/
│   ├── especificaciones.md       este archivo
│   ├── fases/                    un archivo por fase
│   └── informes/                 un informe por ejecución de subagente
├── Data/
│   ├── raw/                      datos originales, SOLO LECTURA
│   └── processed/                datos derivados
├── notebooks/
├── src/
├── models/
├── mlflow.db                     registro de experimentos de MLflow (SQLite)
└── mlartifacts/                  artefactos de MLflow (gráficas, modelos, asignación)
```

### Dónde va cada cosa

| Pregunta | Destino |
|---|---|
| ¿Es un dato original? | `Data/raw/` |
| ¿Es un dato calculado a partir de otro? | `Data/processed/` |
| ¿Es una exploración o un resultado que se lee? | `notebooks/` |
| ¿Es código que se reutilizará? | `src/` |
| ¿Es un modelo entrenado? | `models/` (copia oficial) y también en MLflow |
| ¿Es el registro de un experimento? | MLflow: `mlflow.db` y `mlartifacts/` |
| ¿Es una especificación? | `docs/` |
| ¿Es un informe de un subagente? | `docs/informes/` |
| ¿Es la definición de un subagente? | `.claude/agents/` |

### Archivos de `src/`

| Archivo | Fase | Contenido |
|---|---|---|
| `__init__.py` | 0 | Vacío; permite importar `src` como paquete |
| `data_loading.py` | 1 | Listar CSV y leerlos con el separador `;` |
| `preprocessing.py` | 2 y 3 | Target, zonas, selección de columnas `_avg`, repetidos |
| `division.py` | 4 | Asignación de turbinas a test y a los bloques de validación cruzada, estratificada por tipo de avería |
| `pipelines.py` | 5 | Pipeline de preparación |
| `modelos.py` | 6 y 7 | Construcción de los modelos, rejillas, métricas, umbral, importancia de variables y figuras |
| `tracking.py` | 6 | Configuración de MLflow y funciones de registro (parámetros, métricas, gráficas, modelos y datos de la ejecución) |
| `evaluation.py` | 8 | Métricas y gráficas |

### Notebooks

| Archivo | Fases |
|---|---|
| `01_exploracion.ipynb` | 1 |
| `02_limpieza_y_target.ipynb` | 2 y 3 (la división de la fase 4 va al final de este o al principio del 03) |
| `03_modelos.ipynb` | 5, 6 y 7 |
| `04_evaluacion.ipynb` | 8 |

## 5. Reglas inviolables

1. **Nunca escribir en `Data/raw/`.** Es solo lectura.
2. **El conjunto de test se usa una sola vez**, al final (fase 8).
3. **Cualquier ajuste** (imputación, escalado, elección de hiperparámetros o umbral) se hace **solo con train y validación**.
4. **La división nunca es por filas al azar.** Las filas contiguas son casi idénticas, y un mismo instante físico (turbina + fecha) no puede estar en dos conjuntos.
5. **La exactitud (`accuracy`) no es la métrica principal.** Las filas positivas son pocas.
6. **No se editan las especificaciones.** Solo las cambia el usuario.
7. **Si algo no está cubierto por la especificación, se para y se reporta**, sin improvisar.
8. **Leer siempre con `sep=";"`** y no cargar las 257 columnas si no hace falta (usar `usecols`).
9. **Ignorar los archivos de `.ipynb_checkpoints`** al listar CSV.

## 6. Convenciones de código

- Funciones pequeñas, con un solo cometido y una docstring que explique qué hacen.
- Nombres de variables y funciones claros, en español y en `snake_case` (como `listar_csv` o `etiquetar_target`).
- Comentarios `#` que expliquen **qué hace** cada paso y **por qué**.
- Constantes con nombre al principio del archivo (por ejemplo `CLAVE_FISICA`), no valores sueltos dentro de la lógica.
- Evitar código repetido: si dos funciones hacen lo mismo, una llama a la otra.
- Manejo básico de errores: fallar pronto con un mensaje claro (`FileNotFoundError`, `ValueError`) en lugar de devolver resultados vacíos o `NaN` en silencio.
- El código reutilizable se escribe en `src/` y los notebooks solo lo llaman. Los notebooks contienen las exploraciones y los resultados.
- Los notebooks añaden la raíz del proyecto a `sys.path` para poder hacer `from src.modulo import funcion`.

## 7. Glosario

| Término | Significado |
|---|---|
| `asset_id` | Identifica la **turbina física**. Hay 9: 0, 2, 5, 6, 7, 11, 12, 13 y 14 |
| `event_id` | Identifica un **episodio**: una ventana de tiempo de una turbina con una etiqueta (`anomaly` o `normal`). No es una avería ni una máquina |
| Evento `anomaly` / `normal` | Etiqueta del episodio según `event_info.csv` |
| Ventana | Periodo entre `event_start` y `event_end` de un evento |
| Margen | Filas de `prediction` de un evento `anomaly` que quedan fuera de su ventana (de 0 a 3 días antes y de 0 a 6 después) |
| Zona | Clasificación de cada fila: `train`, `ventana_anomalia`, `margen_anomalia` o `prediction_normal` |
| `target` | 1 si la fila está en la ventana de un evento `anomaly`; 0 en el resto |
| Instante físico | Una turbina en un instante: el par (`asset_id`, `time_stamp`) |
| `conflicto_etiqueta` | Marca los instantes cuyas copias tenían etiquetas distintas según el evento |

## 8. Decisiones transversales

| Decisión | Fase |
|---|---|
| Trabajar solo con las columnas `_avg` | 1 y 3 |
| El `target` se define con la ventana de `event_info`, y no con `train_test` | 2 |
| Excluir los márgenes del dataset | 2 y 3 |
| Excluir los márgenes por **instante**, no por fila, porque reaparecen por el otro archivo de la misma turbina | 3 |
| Eliminar las lecturas repetidas entre archivos de una misma turbina | 3 |
| En los conflictos de etiqueta prevalece `target = 1`, y se marcan en `conflicto_etiqueta` | 3 |
| Comprobación de sensibilidad posterior, quitando los instantes con `conflicto_etiqueta = True`, sobre la validación cruzada | 8 |
| Test reservado por turbinas (0, 6 y 14) y validación cruzada por turbinas con 4 particiones y 8 ajustes | 4 |

## 9. Fases y estado

| Fase | Contenido | Estado | Archivo |
|---|---|---|---|
| 0 | Estructura de carpetas y descarga | Hecha | `fase_00_estructura.md` |
| 1 | Reconocimiento de los datos | Hecha | `fase_01_reconocimiento.md` |
| 2 | Definición del target | Hecha | `fase_02_target.md` |
| 3 | Limpieza | Hecha | `fase_03_limpieza.md` |
| 4 | División en train, validation y test | Hecha | `fase_04_division.md` |
| 5 | Pipeline de preparación | Hecha | `fase_05_pipeline.md` |
| 6 | Baseline (árbol de decisión) | Hecha | `fase_06_baseline.md` |
| 7 | Random Forest y boosting | Hecha | `fase_07_modelos.md` |
| 8 | Evaluación y test final | Hecha y cerrada (test usado el 2026-12-02; correcciones de los revisores aplicadas el 2026-12-19) | `fase_08_evaluacion.md` |

## 10. Subagentes

Los subagentes son una función de Claude Code. Cada uno vive en `.claude/agents/` como un archivo Markdown con cabecera YAML.

| Subagente | Fases | Qué hace | Permisos |
|---|---|---|---|
| `preparador-datos` | 2 y 3 | Construye el target, quita márgenes y repetidos, trata los valores raros y guarda en `Data/processed` | Lee todo; escribe en `src/`, notebooks y `Data/processed`; **nunca en `Data/raw`** |
| `modelador` | 4 a 7 | División, pipelines, baseline, Random Forest y boosting; guarda en `models/` y registra en MLflow | Escribe en `src/`, `models/` y MLflow (`mlflow.db`, `mlartifacts/`); **no toca el conjunto de test** |
| `evaluador` | 8 | Métricas, importancia de variables, comprobación de sensibilidad y test final | Lee; escribe solo en `evaluation.py`, el notebook 04, MLflow, `docs/informes/` y `README.md` |
| `revisor` | Todas | Tras cada fase comprueba que se cumple lo especificado y busca fugas de información | **Sin Write ni Edit**; Bash solo para comprobaciones de lectura; `mlflow.db` solo en modo lectura |

Modelo de cada subagente (campo `model` de su archivo): `preparador-datos` y `evaluador` usan `opus`, `modelador` usa `sonnet` y `revisor` usa `opus`. Se pueden cambiar editando esa línea.

Los cuatro existen desde el principio. Las decisiones que siguen abiertas las toma el usuario: el subagente presenta opciones con evidencia en su informe y se detiene en ese punto.

Qué lee cada uno: el global y los archivos de sus fases. El `revisor` lee todos. El `evaluador` lee, además, las reglas de división de la fase 4.

## 11. Cómo trabaja un subagente

1. **No ve la conversación con el usuario.** Todo lo que necesita está en este documento, en el archivo de su fase y en los archivos del proyecto.
2. **Aplica las decisiones registradas.** No toma decisiones de datos o de modelado por su cuenta.
3. **Si encuentra algo no cubierto** (un valor centinela nuevo, un conflicto distinto, una columna inesperada), **para y lo reporta** en su informe. Un subagente no puede hacer preguntas al usuario mientras trabaja: las preguntas van en su informe y en su respuesta final.
4. **No edita las especificaciones.** Si cree que algo debe cambiar, lo propone en la sección de propuestas de su informe, y lo decide el usuario.
5. **Lee los informes anteriores como contexto, no como autoridad.** Si un informe y la especificación discrepan, manda la especificación.
6. **Al terminar, redacta su informe** (apartado siguiente).

## 12. Informes de los subagentes

- **Carpeta:** `docs/informes/`.
- **Nombre:** `fase_NN_subagente_NN.md`, por ejemplo `fase_03_preparador-datos_01.md`. Un archivo por ejecución, sin sobrescribir los anteriores.
- **Cada afirmación va con su evidencia:** qué comprobó y qué resultó. Un informe no es una prueba, y el `revisor` verifica contra el código y los datos.
- **Se cuenta también lo que salió mal o no se pudo comprobar.**
- **El `revisor` devuelve sus hallazgos como respuesta**, porque no tiene herramientas de escritura; el usuario los guarda en `docs/informes/` desde la conversación principal.

### Plantilla

```markdown
# Informe: fase NN, subagente, ejecución NN

**Fecha:**
**Especificaciones leídas:**

## 1. Objetivo y alcance
## 2. Qué hice
(archivos y funciones creados o modificados)
## 3. Decisiones y por qué
## 4. Problemas
(incluidos los intentos que fallaron y cómo se resolvieron)
## 5. Desviaciones respecto a la especificación
## 6. Qué no pude comprobar
## 7. Cifras clave
(cada una con la comprobación que la respalda)
## 8. Propuestas de cambio en la especificación
## 9. Preguntas para el usuario
```

## 13. Avisos técnicos generales

- Los archivos `.py` se crean como archivos de texto. Renombrar un notebook a `.py` deja JSON dentro y da `NameError: null`.
- Tras editar un `.py` de `src/`, hay que reiniciar el kernel, o usar `%load_ext autoreload` y `%autoreload 2` al principio del notebook.
- Un `IndentationError` en un `.py` impide que `autoreload` recargue el módulo, y el notebook sigue con la versión antigua.
- `sorted(ruta.rglob("*.csv"))` devuelve las rutas en orden alfabético completo, por lo que los archivos de `datasets/` aparecen antes que `event_info.csv`.
- Las tablas completas de 257 columnas ocupan unos 1,8 GB en memoria; con las 63 columnas `_avg` y las de identificación, unos 500 MB.
- Los README del proyecto y de los subagentes se actualizan al final.

## 14. Registro de experimentos con MLflow

Decisiones del usuario (2026-11-28).

**Almacén.** Local, sin servidor:
- Registro en SQLite: `mlflow.db`, en la raíz del proyecto (URI `sqlite:///<raíz>/mlflow.db`).
- Artefactos en `mlartifacts/`, en la raíz del proyecto.
- Las rutas se construyen desde la raíz del proyecto (derivada de `__file__`), nunca relativas al directorio de trabajo, para que funcione igual desde `notebooks/`.
- Un único experimento del proyecto. Para verlo: `mlflow ui --backend-store-uri sqlite:///mlflow.db` desde la raíz, con el Python del entorno.

**Código.** En `src/tracking.py` (se crea en la fase 6). Los notebooks solo lo llaman.

**Qué se registra en cada ejecución (*run*):**
1. **Parámetros:** modelo, hiperparámetros, `con_estado`, umbral de decisión y criterio con que se eligió.
2. **Métricas de validación:** PR-AUC (principal), precisión, *recall*, F1 y ROC-AUC. Un *run* padre por configuración, con un *run* hijo por ajuste.
   - En cada *run* hijo: `pr_auc`, `precision`, `recall`, `f1` y `roc_auc`. El ajuste (por ejemplo `p0_A->B`) va en el nombre del *run* y en la etiqueta `ajuste`, nunca en el nombre de la métrica (MLflow no admite `>` ni paréntesis).
   - En el *run* padre: la media y la desviación de cada una (`pr_auc_media`, `pr_auc_desv`, `f1_media`, ...).
   - Los parámetros no se pueden cambiar una vez registrados: el umbral y su criterio se registran una sola vez, cuando ya estén elegidos.
3. **Gráficas como artefactos:** curvas Precision-Recall y ROC y matrices de confusión.
4. **Modelos:** solo para la combinación elegida de cada tipo de modelo, un único pipeline entrenado con todo `train_validacion`, en su *run* padre. Las combinaciones descartadas y los *runs* hijos registran métricas, no modelos (para no llenar `mlartifacts/`, que no se borra). `models/` sigue siendo la copia oficial.
5. **Datos de la ejecución:** semilla, `asignacion_turbinas.json` como artefacto, versiones de Python y de las librerías, y una huella (hash SHA-256) de `train_validacion.parquet`.
6. **Etiquetas:** `fase` ("6", "7" u "8"), `modelo`, `conjunto` (`validacion_cruzada` o `test`) y, en los hijos, `ajuste`.

**Fases:**
- **6 y 7:** se registran todas las configuraciones evaluadas en la validación cruzada, también las descartadas, para que la elección quede trazable.
- **8:** el test se registra en **un único *run*** con la etiqueta `conjunto = test`, después de elegir todo con la validación. Antes de crearlo se comprueba que no existe ya ningún *run* de test; si existe, se para y se reporta. Nada de ese *run* se usa para elegir modelos, hiperparámetros ni umbral.

**Configuración (decisiones del usuario del 2026-11-28, tras `docs/informes/fase_05_revisor_03.md`):**
- **Experimento:** se crea con `artifact_location` apuntando a `mlartifacts/` en la raíz (`(raíz / "mlartifacts").as_uri()`) y se fija siempre con `set_experiment`. **Nunca se usa el experimento "Default"**, que guardaría en `<directorio de trabajo>/mlruns`.
- **Formato de los modelos:** `skops` (el de MLflow por defecto), con `skops_trusted_types` que declare de confianza `src.pipelines.ValidadorDatosAjuste` y `numpy.dtype`, y `code_paths` con `src/` para que el modelo se pueda cargar. **Ampliado (usuario, 2026-11-29):** también son de confianza `src.pipelines.PipelineProyecto` y `sklearn.tree._tree.Tree`, y los tipos internos de scikit-learn que pidan el Random Forest y el `HistGradientBoostingClassifier` de la fase 7. Estos últimos solo si son clases de scikit-learn o numpy; el `modelador` los lista en su informe, y cualquier otro tipo se para y lo decide el usuario. Se pasan `pip_requirements` explícitos, para que MLflow no lance un subproceso que importe `src`.
- **Telemetría desactivada:** `src/tracking.py` fija `MLFLOW_DISABLE_TELEMETRY=true` (y `MLFLOW_DISABLE_AGENT_HINT=1`) antes de importar MLflow.
- **Funciones del test en `src/tracking.py`:** la comprobación de que no existe ningún *run* de test y el registro del *run* de test se escriben en la fase 6, en `tracking.py`, para que todo el código de MLflow esté en un sitio. El `evaluador` las llama en la fase 8.
- **Pruebas:** el `modelador` prueba `tracking.py` en un almacén temporal fuera del proyecto, nunca en el `mlflow.db` real (lo que se registra no se borra).

**Reglas contra fugas del test:**
- **Prohibido `mlflow.autolog()` y `mlflow.sklearn.autolog()`**: registran por su cuenta cualquier métrica calculada, también sobre el test.
- **Sin `input_example` ni `signature`** en `log_model`, en ninguna fase: guardarían filas de datos como artefacto.
- **La comprobación de que no existe *run* de test se hace antes de cargar `test.parquet`**, buscando con `ViewType.ALL` (también *runs* borrados) y en cualquier estado.
- **Si el *run* de test falla a medias** (queda `FAILED`), se para y decide el usuario: no se borra ni se repite.

**Reglas:**
- En MLflow no se registra ningún dato del test fuera del *run* final de la fase 8.
- MLflow no sustituye a los informes: las cifras clave siguen yendo en `docs/informes/`.
- `mlflow.db` y `mlartifacts/` no se borran ni se editan a mano (protegidos además en `.claude/settings.json`).
- **El `revisor` lee `mlflow.db` solo en modo lectura**, con `sqlite3` y `?mode=ro`, o con `MlflowClient` solo tras comprobar que el archivo existe (si no existe, lo crearía). Nunca lanza `mlflow ui`.
