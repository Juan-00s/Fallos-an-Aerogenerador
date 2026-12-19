# Fase 0: estructura del proyecto y descarga del dataset

**Estado:** hecha.
**Subagente responsable:** ninguno (fase de preparación manual).
**Notebook:** ninguno.
**Lee primero:** `docs/especificaciones.md`.

## Objetivo

Dejar un esqueleto de carpetas ordenado y los datos originales descargados, sin modificar, para poder repetir todo el pipeline desde cero si algo sale mal.

## Entradas y salidas

| | |
|---|---|
| Entrada | El dataset CARE to Compare (parque B) descargado desde Zenodo |
| Salida | Carpetas `Data/raw`, `Data/processed`, `notebooks`, `src`, `models`; un `README.md` mínimo en la raíz; los datos descomprimidos en `Data/raw/` |

## Preguntas resueltas

| Pregunta | Respuesta |
|---|---|
| ¿De dónde salen los datos? | Del dataset CARE to Compare (Zenodo, Fraunhofer IEE), parque eólico B, en su versión más reciente |
| ¿Qué se descargó? | La carpeta `Wind Farm B`, con `datasets/` (los CSV de datos), `event_info.csv` y `feature_description.csv`, junto con el README del dataset |
| ¿Cómo se creó la estructura? | A mano, desde el explorador de archivos |
| ¿Cómo se llama la carpeta de datos? | `Data`, con mayúscula. Todas las rutas del proyecto usan ese nombre |

## Decisiones y su porqué

- **Separar `Data/raw` de `Data/processed`.** Los datos originales nunca se modifican; los datos limpios los genera el código. Así el proceso es repetible.
- **Separar `notebooks` de `src`.** Los notebooks sirven para explorar y leer resultados; el código reutilizable (funciones, pipelines) vive en `src/`.
- **Un `README.md` en la raíz**, mínimo al principio, que se actualiza al terminar el proyecto.

## Supuestos sin confirmar

Ninguno.

## Reglas y avisos técnicos

- `Data/raw/` es de solo lectura para todo el proyecto.
- Falta `src/__init__.py` si no se ha creado: debe existir, vacío, para que `src` sea un paquete.
- Los archivos `.py` se crean como archivos de texto, no renombrando notebooks.
- Al listar CSV aparecen copias dentro de `.ipynb_checkpoints`, que crea Jupyter al abrir archivos: hay que ignorarlas.

## Funciones de `src/`

Ninguna en esta fase.

## Criterios de terminado

- Existen las carpetas del plano y `README.md`.
- En `Data/raw/Wind Farm B/` están `event_info.csv`, `feature_description.csv` y la carpeta `datasets/` con los CSV de datos.
- Existe `src/__init__.py`.
