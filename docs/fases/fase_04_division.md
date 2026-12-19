# Fase 4: división en train, validation y test

**Estado:** hecha (2026-11-23). Revisada y aprobada (`docs/informes/fase_04_revisor_01.md`).
**Subagente responsable:** `modelador`.
**Notebook:** al final de `02_limpieza_y_target.ipynb`.
**Lee primero:** `docs/especificaciones.md` y `docs/fases/fase_03_limpieza.md`.

## Objetivo

Dividir el dataset en train, validation y test **independientes**, de forma que las métricas reflejen cómo se comportaría el modelo con una turbina que no ha visto.

## Entradas y salidas

| | |
|---|---|
| Entrada | El dataset de la fase 3 (una fila por instante físico) |
| Salida | La asignación de cada turbina o grupo a su conjunto, y los conjuntos guardados en `Data/processed/` |

## Lo que ya sabemos que afecta a esta fase

- **Dividir por filas al azar infla las métricas.** Las filas contiguas son casi idénticas.
- **Dividir por evento no basta.** Los dos eventos de una misma turbina comparten casi todas sus lecturas (ver fase 3): el evento 19 en train y el 74 en test compartirían datos.
- **Propuesta: dividir por turbina (`asset_id`).** Es lo único que garantiza que un instante físico no aparezca en dos conjuntos, y que el test simula una turbina nueva.
- **Solo 6 turbinas tienen positivos** (6, 7, 11, 12, 13 y 14). Las turbinas 0, 2 y 5 solo aportan negativos.
- **Positivos por turbina:** 6: 6.048; 7: 8.785; 11: 2.881; 12: 8.641; 13: 4.465; 14: 3.169.
- **El `train_test` oficial no sirve** como división supervisada: su `train` no contiene ningún positivo.
- **Cada anomalía es de un tipo** (transformador o rodamiento), y los tipos pueden depender de sensores distintos. Un test con 1 o 2 turbinas tendría muy pocas anomalías y métricas muy inestables.

## Decisiones tomadas (usuario, 2026-11-23)

1. **Esquema:** test reservado por turbinas y validación cruzada por turbinas sobre el resto.
2. **Estructura:** el test y cada bloque de validación llevan exactamente 1 turbina de transformador, 1 de rodamiento y 1 sana.
3. **Sorteo al azar** con esa estructura y semilla fija (`SEMILLA_DIVISION = 42`), no a mano.
4. **Validación cruzada:** las 6 turbinas restantes se parten en 2 bloques de 3 estratificados. Se usan las 4 particiones posibles, entrenando con un bloque y validando con el otro y al revés: 8 ajustes. No hay partición principal: se usan las 4 por igual.
5. **El umbral de decisión** se elige con la validación cruzada (criterio en la fase 6).
6. **Código** en `src/division.py`.
7. **El test sorteado (turbinas 0, 6 y 14) se acepta.** No se cambia la semilla.

## Asignación resultante

| Conjunto | Turbinas | Filas | Positivos | % |
|---|---|---|---|---|
| train_validacion | 2, 5, 7, 11, 12, 13 | 367.487 | 24.772 | 6,74 |
| test | 0, 6, 14 | 188.263 | 9.217 | 4,90 |

| Partición | Bloque A | Bloque B |
|---|---|---|
| 0 | 2, 7, 11 | 5, 12, 13 |
| 1 | 5, 7, 11 | 2, 12, 13 |
| 2 | 2, 11, 12 | 5, 7, 13 |
| 3 | 5, 11, 12 | 2, 7, 13 |

**Salidas en `Data/processed/`:** `asignacion_turbinas.json`, `train_validacion.parquet` y `test.parquet`. No hay un `validation.parquet` fijo: la validación son los bloques de las particiones. Los dos parquet conservan las 72 columnas, incluida `conflicto_etiqueta`.

## Consecuencias para las fases siguientes

- **`conflicto_etiqueta` y las 2.618 filas de la turbina 13 posteriores al fallo** quedan todas en `train_validacion` (turbinas 7 y 13); el test no tiene ninguna. La comprobación de sensibilidad de la fase 8 se hace sobre la validación cruzada.
- **NaN concentrados en la turbina 5** (2.014 de 2.263 filas con NaN), que está en `train_validacion`. A tener en cuenta en la fase 5 si se añade un indicador de NaN.
- **Limitación aceptada (2026-11-26): ventanas de avería simultáneas.** Las ventanas de las turbinas 14 (test) y 7 se solapan 14 días, y las de la 12 y la 13, 30 días (julio de 2023). Como el parque comparte el clima, el modelo podría aprender las condiciones de esas semanas en lugar de la avería, y las métricas saldrían algo optimistas (particiones 2 y 3 y turbina 14 del test). La turbina 6 del test es, además, posterior a todo `train_validacion`. No se cambia la división; se revisa en las fases 7 y 8 cuánto pesan el viento y la temperatura exterior.
- **Cada ajuste entrena con solo 3 turbinas** (un evento de transformador y uno de rodamiento), y el test tiene 2 eventos: las métricas serán ruidosas.

## Reglas y avisos técnicos

- La división nunca se hace por filas al azar.
- Ningún instante físico (turbina + fecha) puede estar en dos conjuntos.
- Se fija una semilla y se guarda la asignación de turbinas a conjuntos, para poder reproducirla.
- Se comprueba cuántos positivos tiene cada conjunto: un conjunto sin positivos no permite calcular precisión ni *recall*.
- El test no se toca hasta la fase 8.
- La columna `conflicto_etiqueta` se conserva en los conjuntos, para la comprobación de sensibilidad.

## Funciones de `src/`

En `src/division.py`:

| Función | Qué hace |
|---|---|
| `sortear_test` | Elige al azar una turbina de cada grupo para test |
| `generar_particiones` | Devuelve las 4 particiones estratificadas de las turbinas restantes |
| `sortear_asignacion` | Hace todo el sorteo y devuelve la asignación (guardable en JSON) |
| `validar_asignacion` | Comprueba la estructura 1 + 1 + 1 de cada conjunto |
| `guardar_asignacion` / `cargar_asignacion` | Escriben y leen `asignacion_turbinas.json` |
| `separar_test` | Separa `train_validacion` y test por turbina |
| `pares_validacion_cruzada` | Devuelve los 8 ajustes con sus índices de train y validación |
| `resumen_conjuntos` | Filas, positivos y % por conjunto |
| `comprobar_division` | Falla si hay turbinas o instantes compartidos, o conjuntos sin las dos clases |
| `guardar_division` | Separa, comprueba y guarda la asignación y los dos parquet |

Las rutas por defecto (`CARPETA_SALIDA`) son relativas a la raíz del proyecto: desde un notebook hay que pasar `PROJECT_ROOT / CARPETA_SALIDA`.

## Criterios de terminado

- Ninguna turbina aparece en más de un conjunto.
- Cada conjunto de evaluación tiene positivos y negativos, o se justifica por qué no.
- La asignación está guardada y es reproducible.
- El informe del subagente está redactado.
