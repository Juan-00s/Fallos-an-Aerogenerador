# Informe: fase 08, revisor, ejecución 02

> Guardado por el agente principal: el `revisor` no puede escribir archivos. El texto es su respuesta final, sin cambios.

**Fecha:** 2026-12-19
**Especificaciones leídas:** `CLAUDE.md`, `docs/especificaciones.md` (apartados 6, 9 y 14), `docs/fases/fase_08_evaluacion.md` (con las decisiones del 2026-12-02, del 2026-12-10 y del 2026-12-19), `docs/informes/fase_08_revisor_01.md` y `docs/informes/fase_08_evaluador_01.md`.

**Cómo lo comprobé:**
- Comparé el índice con el árbol de trabajo (`git diff`). Comparé el notebook celda a celda con `nbformat`: fuente, salidas, metadatos y `execution_count`, tomando como versión de referencia `git show :notebooks/04_evaluacion.ipynb`.
- Leí `mlflow.db` con `sqlite3` en `?mode=ro`.
- Llamé a `tracking.run_test_existente`, `evaluation.tablas_test_registrado` y `tracking.figuras_run` sobre una **copia** de `mlflow.db` guardada en `C:\Users\Usuario\AppData\Local\Temp\claude\s\522271936527\scratchpad\rev08b\raiz\`. El script es `C:\Users\Usuario\AppData\Local\Temp\claude\s\522271936527\scratchpad\rev08b\probar.py`.
- Calculé correlaciones de Spearman sobre `train_validacion.parquet`.
- **No cargué ni leí `test.parquet` de ninguna forma**, ni siquiera su huella. No ejecuté ninguna celda del notebook y no escribí nada en el proyecto. El SHA-256 de `mlflow.db` sigue siendo `b2b8a460...694be`, con fecha de modificación 2026-12-02 23:20:23.
- Efecto secundario fuera del proyecto: `figuras_run` dejó la carpeta temporal `C:\Users\Usuario\AppData\Local\Temp\figuras_run_7kvi83ze`, con los 5 PNG del run.

---

## Resumen

- **No hay nada crítico.** El código nuevo no puede abrir el test cuando existe el run. La rama sin run conserva todas las comprobaciones anteriores, sin cambios. `tablas_test_registrado` reconstruye exactamente las 123 métricas del run `test_final`.
- **A2 y A3 quedan resueltos.** Las cifras coinciden con las celdas 3, 6, 10, 12 y 13 y con el informe del evaluador.
- **A1 queda resuelto en lo que pedía, pero el texto nuevo exagera en el otro sentido.** Presenta la permutación como si corrigiera el sesgo de la impureza y concluye "nada en el RF". La temperatura exterior está muy correlacionada con otras temperaturas que el RF sí usa, y en ese caso la permutación de una sola variable reparte mal el peso entre las correlacionadas (aviso B1).
- **Para cerrar la fase falta poco, y es todo texto:** el viento en las conclusiones (lo pide la especificación), A4, la nota sobre las salidas guardadas, el dashboard y el apartado 9 de la especificación.

---

## 1. Críticos

Ninguno.

## 2. Avisos

**B1 (moderado). Conclusión 3 y `README.md`: la permutación no "corrige" el sesgo cuando hay variables correlacionadas, así que "nada en el RF" exagera en el otro sentido.**

- **Qué dice el texto.**
  - Celda 17, conclusión 3: "Por permutación, que corrige el sesgo de la impureza, pesa algo en el árbol [...] y nada en el RF (−0,006, puesto 65 de 66)".
  - `README.md`: "poco o nada por permutación".
- **Qué comprobé.** Correlación de Spearman de `sensor_8_avg` (temperatura exterior) en `train_validacion` con:
  - `sensor_22_avg` (buje): 0,873;
  - `sensor_53_avg` (anillo rozante): 0,787;
  - `sensor_31_avg`: 0,738;
  - `sensor_48_avg`: 0,712;
  - `sensor_49_avg`: 0,688;
  - `sensor_50_avg`: 0,682.
- **Por qué importa.** Varias de esas variables están arriba en el RF, tanto por permutación (salida de la celda 10: `sensor_50` es la 6.ª, `sensor_53` la 7.ª, `sensor_49` la 8.ª y `sensor_22` la 12.ª) como por impureza (`sensor_53` es la 4.ª). Al permutar solo `sensor_8`, el RF puede recuperar la misma información de las temperaturas correlacionadas. Una caída nula no prueba que el RF no use la señal de clima o estación. El grupo `clima` permutado no incluye esas temperaturas internas.
- **El matiz de "poco" en el README.** En el árbol, `sensor_8` es la **2.ª** variable suelta por permutación (0,0151, frente a 0,0179 de la 1.ª). En el boosting es la 3.ª. "Poco" se queda corto. Lo que sí es cierto es que es **inestable**: la desviación es mayor que la media y la caída es positiva solo en 4 y 5 de 8 ajustes.
- **Redacción propuesta.**
  - Celda 17: "Por permutación (que evita el sesgo de la impureza hacia las variables con muchos cortes, pero reparte el peso entre variables correlacionadas) es la 2.ª variable en el árbol y la 3.ª en el boosting, con mucha variación entre ajustes, y en el RF no pesa sola, aunque el RF usa otras temperaturas muy correlacionadas con ella (buje, anillo rozante, motores; ρ de 0,68 a 0,87)."
  - `README.md`: "pesa mucho por impureza y de forma inestable por permutación".
- **No cambia la conclusión de fondo.** La evidencia es mixta y el efecto estacional no está demostrado.

**B2 (leve). Conclusión 4: "sin los conflictos los modelos ordenan igual o algo mejor" es cierto con la PR-AUC dividida por la prevalencia, pero no con la ROC-AUC del boosting.**
- En la celda 12, variante (b), la diferencia de ROC-AUC media es −0,0044 en el árbol, +0,0469 en el RF y **−0,0375 en el boosting** (sube en 4 de 8 ajustes).
- Propuesta: "ordenan parecido (la PR-AUC dividida por la prevalencia sube en los tres; la ROC-AUC sube en el RF y baja 0,04 en el boosting)".
- El resto de la conclusión 4 está bien: cifras exactas y el matiz que pedía A2.

**B3 (leve; lo pide la especificación). El viento sigue sin aparecer en las conclusiones (S2 de la revisión anterior).**
- La fase 8, en "Lo que ya sabemos", pide: "Revisar el peso del viento y la temperatura exterior en la importancia de variables, y citarlo en las conclusiones".
- Ni la celda 17 ni el README lo mencionan.
- Dato de la celda 10: el grupo `viento` da una caída de 0,0000 en el árbol y en el boosting y de −0,0006 en el RF.
- Basta con una frase en la conclusión 3.

**B4 (leve). Las salidas guardadas de las celdas 1, 15 y 16 no las produjo el código que se ve ahora.**
- La comparación con `nbformat` lo confirma: cambia la fuente de las celdas 0, 1, 15, 16 y 17, y no cambian sus salidas ni su `execution_count`.
- La lógica de la rama que cargó el test es idéntica: el diff de la celda 15 solo la indenta dentro del `else`. Aun así, quien lea el notebook ve un código con dos ramas y una salida que no dice cuál se ejecutó.
- La celda 17 solo declara el cambio de redacción.
- Propuesta: una línea en la celda 14 o en la 17: "Las salidas de las celdas 1, 15 y 16 son de la ejecución del 2026-12-02. Ese día el código de esas celdas no tenía la rama del run existente, que se añadió el 2026-12-19 sin reejecutar."

**B5 (leve). `reports/dashboard.html` (2026-12-10), que el README enlaza, ha quedado desfasado.**
- Dice: "La lectura oficial de esta comprobación (a, b o las dos) está pendiente de decidir."
- Ya está decidida (decisión del usuario 1 del 2026-12-19).
- No encontré en él el texto del "atajo climático" ni el de `sensor_47` "con poco peso". Sus cifras de sensibilidad coinciden (0,439 → 0,292, etc.).

**B6 (leve). A4 sigue pendiente.**
- La celda 14 dice "3.ª y 4.ª por permutación en el árbol y en el boosting" contando las filas de grupos. Entre variables sueltas es la 2.ª en el árbol y la 3.ª en el boosting.
- Tampoco menciona que en el RF la permutación es negativa.
- Como la celda se declara "escrito antes de ver el test", conviene no reescribirla. Mejor una nota fechada debajo o en la celda 17.

**B7 (leve; especificación, la cambia solo el usuario). Dos textos de la especificación han quedado desfasados.**
- El apartado 9 de `docs/especificaciones.md` dice "faltan las correcciones de redacción del revisor" en la fase 8.
- La tabla "Funciones de `src/`" de la fase 8 no tiene `tablas_test_registrado` ni `mostrar_png`. Lo comprobé recorriendo los `def` de `src/evaluation.py`: son las dos únicas que faltan. Las de `tracking.py` (`run_test_existente`, `figuras_run`) no tienen tabla.

## 3. Sugerencias

- **S1. `tablas_test_registrado` rellena con NaN en silencio si falta una métrica.**
  - `propias.get(m, np.nan)` para las globales, y `TIPO_DE_TURBINA.get(t)` da `None` para una turbina desconocida.
  - Con el run real no ocurre: las 123 métricas se usan todas (41 por modelo, como detallo en el apartado 4).
  - El apartado 6 de la especificación pide fallar pronto. Bastaría con comprobar que están las 9 globales de cada modelo y que las turbinas son las de la asignación de test (0, 6 y 14), y lanzar `ValueError` si no.
- **S2. Sufijo repetido.** `"_frente_negativos_pr_auc"` aparece como literal en `metricas_test_planas` (línea 538) y en `tablas_test_registrado` (líneas 562 y 563). Conviene una constante, como ya se hizo con `METRICAS_GRUPO_TEST`.
- **S3. Carpetas temporales.** `figuras_run` crea una carpeta con `tempfile.mkdtemp` en cada reejecución y no la borra. Se puede aceptar, o descargar a una carpeta fija del sistema.
- **S4. Tablas del test reconstruidas.** No incluyen `filas`, `positivos` ni `pct_filas_marcadas` (no se registraron), ni las medias de validación que mostraba la salida original. El % de filas marcadas de la tabla de la celda 17 sí se deduce de VN/FP/FN/VP: 55,0, 45,1 y 47,9, que lo recalculé. Si se quiere, se puede añadir esa columna calculada a `resumen`.
- **S5. Conclusión 2.** "La única que pesa" es casi exacto. En el RF, `sensor_41_avg` (transformador L1) es la 9.ª por permutación (0,0018, positiva en 5 de 8), y por impureza el grupo del transformador suma 0,112 frente a 0,045 de `sensor_47`. Bastaría con "la que más pesa".

## 4. Verificado sin problemas

**Cifras nuevas frente a las salidas del notebook y el informe del evaluador:**
- **Conclusión 2 (A3)** frente a la celda 10:
  - `sensor_47` es la 3.ª por impureza en el árbol (0,1737);
  - es la 3.ª por permutación en el RF (0,0083, positiva en 8 de 8);
  - en el boosting está en el puesto 8.
- **Conclusión 3 (A1)** frente a la celda 10:
  - impureza: 0,3673 en el árbol y 0,1126 en el RF;
  - permutación: 0,0151 (4 de 8) en el árbol, 0,0077 (5 de 8) en el boosting y −0,006 (puesto 65 de 66, 1 de 8) en el RF.
  - Coincide también con las líneas 153 a 164 del informe del evaluador.
- **Conclusión 4 (A2):**
  - recall conjunto de la base (celda 3): 0,4391, 0,5345 y 0,5722;
  - recall conjunto de (b) (celda 12): 0,2920, 0,2586 y 0,2378;
  - turbina 12, base (celda 6): 0,4948, 0,8186 y 0,8634;
  - turbina 12 en (b) (celda 12): 0,3043, 0,3591 y 0,2256.
- **El orden de los modelos por PR-AUC no cambia:**
  - en (a): RF 0,0785 > boosting 0,0771 > árbol 0,0658;
  - en (b): 0,0845 > 0,0773 > 0,0681;
  - el criterio de la decisión 2 da "ninguno" en las dos variantes;
  - la PR-AUC dividida por la prevalencia sube en los tres modelos y en las dos variantes.
- **Filas posteriores al fallo:** las proporciones 42,90/16,99, 51,01/16,06 y 60,72/18,99 dan de 2,5 a 3,2. El efecto en la PR-AUC va de +0,0012 a +0,0016.
- **README:** "de 0,44–0,57 a 0,24–0,29" es correcto.
- **Tabla del test de la celda 17 y del README:** coincide con las métricas del run.

**Decisiones del 2026-12-19 reflejadas:**
- Las lecturas (a) y (b) aparecen como oficiales en la conclusión 4 y en el README.
- La celda 17 declara la corrección de redacción.

**El test no puede abrirse si existe el run:**
- `test.parquet` solo aparece en la celda 15, dentro del `else` de `if run_test is not None`. En `src/` no hay ningún `read_parquet` del test.
- `run_test_existente` busca con `ViewType.ALL` en todos los experimentos y falla (`ValueError`, sin cargar nada):
  - si hay más de un run de test;
  - si el que hay no está `FINISHED` o no está `active`.
- Si no encuentra `mlflow.db`, devuelve `None`. Entonces la rama `else` exige 81 runs de la fase 8 y se para antes de leer el test.
- La celda 1 ya no se para en una reejecución; la decisión 3 del 2026-12-10 lo permite.

**La rama sin run conserva las comprobaciones:** el diff de la celda 15 solo añade indentación a las comprobaciones de `globals()`, de los 81 runs y de `comprobar_sin_run_test`, a la carga, a `evaluar_test` y al registro. Al final añade `run_test = run_test_existente(...)`.

**`tablas_test_registrado` con el run real** (`5b6d0f1b...`, `test_final`, `FINISHED`, `active`, único con `conjunto = test`):
- Resumen: igual a la salida guardada de la celda 16.
  - Árbol: PR-AUC 0,1534, ROC-AUC 0,5758, precisión 0,0692, recall 0,7773, F1 0,1270, VN/FP/FN/VP 82.615 / 96.431 / 2.053 / 7.164.
  - RF y boosting: también idénticos.
- Tablas por turbina (0, 6 y 14) y por tipo, y PR-AUC de cada tipo frente a los negativos: idénticas a la celda 16 con 4 decimales. Tipos: `str` y `float64`.
- Las 123 métricas se usan todas: por modelo, 9 globales, 3 de la turbina 0, 6 de la 6, 6 de la 14, 3 de `sana`, 6 de rodamiento, 6 de transformador y 2 de tipo frente a negativos.
- Parseo:
  - no hay colisiones de prefijos de modelo;
  - las globales (`pr_auc`, `precision`...) no casan con `_m` y se saltan;
  - `transformador` no se confunde con `t<dígitos>`;
  - `pr_auc` y `roc_auc` no se confunden.
- Comprobación de umbral y combinación:
  - un umbral alterado en 1e-6 lanza `ValueError`;
  - una combinación alterada lanza `ValueError`;
  - un parámetro ausente da NaN y también falla.
  - Los umbrales del run son exactamente los de `models/`.
- `figuras_run` devuelve los 5 PNG (curvas PR y ROC y tres matrices). El `artifact_uri` es un `file://` local, así que no hace falta servidor.

**Fugas y reglas:**
- `Data/raw` no tiene nada modificado después del 2026-11-27.
- Desde el 2026-12-11 solo han cambiado los 5 archivos del diff y `src/__pycache__`. Los `.pyc` son de las 12:55, anteriores a mi revisión.
- `mlflow.db` sin cambios desde el 2026-12-02. No hay runs posteriores al de test.
- Lo nuevo de `src/tracking.py` es coherente con el apartado 14, que pide tener el código de MLflow en un solo sitio.

## 5. No pude verificar

- **La ejecución real en el notebook de la rama del run existente:** `display`, `mostrar_png` y la reejecución de las celdas 3 a 13, por indicación de no reejecutar el notebook entero. Sí verifiqué las funciones que llama, una a una, con el run real.
- **Que la reejecución de las celdas 12 y 13 no cree runs nuevos de sensibilidad.** Las salidas guardadas ("ya registrada (coincide)") lo sugieren, pero no lo reproduje.
- **Las gráficas:** no las miré.

## Preguntas para el usuario

1. **B1 y B2:** ¿se autoriza matizar la conclusión 3 (correlación de la temperatura exterior con otras temperaturas y "inestable" en lugar de "poco") y la 4 (ROC-AUC del boosting)? Es solo redacción.
2. **B3 (viento), B4 (nota sobre las salidas guardadas) y B6 (A4):** ¿se añaden como notas fechadas, sin reescribir la celda 14?
3. **B5:** ¿se actualiza la frase "pendiente de decidir" de `reports/dashboard.html`?
4. **B7:** actualizar el apartado 9 de `docs/especificaciones.md` y añadir `tablas_test_registrado` y `mostrar_png` a la tabla "Funciones de `src/`" de la fase 8. Si se quiere, también las de `tracking.py`.
5. **S1:** ¿se endurece `tablas_test_registrado` para que falle si faltan métricas o turbinas?

## Veredicto

**La fase 8 se puede cerrar** después de los retoques de texto B1 a B3 y B7. B4 a B6 son recomendables. Ninguno exige ejecutar código ni tocar el test.

El código nuevo cumple la decisión 3 del 2026-12-10 sin riesgo de volver a abrir el test, y A2 y A3 están bien resueltos. A1 está resuelto en lo que pedía, pero conviene el matiz de B1 para no pasar de "atajo climático" a "el RF no usa el clima", que tampoco está demostrado.
