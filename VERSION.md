# Versión 1 del pipeline reentrenado (adoptada el 4 de diciembre de 2026)

Único cambio respecto de la versión 0 (`pipeline_reentrenado`): cuatro variables que entraban solo con el valor del mes
pasan a tener historia (valor de 1 y 2 meses atrás, cambio de 1 y 2 meses, promedio, mínimo, máximo y pendiente de 6 meses):
`mprestamos_personales`, `cprestamos_personales`, `ccaja_ahorro`, `ccaja_seguridad`. El modelo pasa de 813 a 845 variables.
`motor.py`, `preparar.py`, `operar.py` y `config.json` son copias sin cambios de la versión 0; solo cambia `listas_2019.json`.

Medición en 2019 (tres cortes, 3 semillas, ganancia por banda): 250,6 M contra 247,0 M de la versión 0 (+3,6 M, desvío 2,2 M),
8 de 9 comparaciones a favor; por corte: agosto -0,3 M, septiembre +7,3 M, octubre +3,8 M. No cumple la regla de mejorar en
los tres cortes. `correr_v1.py` la corre mes a mes de 202001 a 202010 para comparar contra la versión 0; 2020 no decide.

## Decisión

Adoptada como el modelo que se presenta, en lugar de la versión 0. La versión 0 queda intacta en `pipeline_reentrenado`.

Motivos: mejora en 2019 (+3,6 M de banda, 8 de 9 comparaciones), tiene una razón de negocio (cancelar un préstamo o cerrar una
caja es un cambio, y sin historia el modelo no lo veía) y no agrega tiempo ni complejidad. Se adopta sabiendo que no cumple la
regla estricta de mejorar en los tres cortes: en agosto de 2019 empata (-0,3 M).

## Cómo se comportó en 2020 (para mostrar, no para elegir)

Corrida mes a mes, 202001-202008, una semilla, 8 CPU. Entre paréntesis, la versión 0.

| | Aciertos a 3.750 | Ganancia a 3.750 (M) | Ganancia con política adaptativa (M) |
| --- | --- | --- | --- |
| Reentrenado | 2.065 (2.049) | 1.446,5 (1.428,9) | 1.426,4 (1.390,4) |
| Fijo | 2.001 (1.960) | 1.376,1 (1.331,0) | 1.356,7 (1.294,2) |

Porcentaje inicial de envíos: 3,16 % (3,36 %). Tiempo por mes: 111 a 156 s. Preparación: 351 s. Detalle en `resultados/`.

## Lo que se probó y no se sumó (resultados negativos, tres cortes de 2019, 3 semillas, banda)

| Cambio sobre las 813 variables | Diferencia (M) | A favor |
| --- | --- | --- |
| Comparación contra la propia historia, en percentiles (405 columnas) | -1,2 | 4 de 9 |
| Cocientes propios en pesos (243 columnas) | -1,6 | 4 de 9 |
| Cocientes propios en pesos pasados a percentil del mes | -1,3 | 4 de 9 |
| Las 813 sin percentiles, en pesos | -1,6 | 4 de 9 |

Código y resultados de esas pruebas: carpeta `historia_propia`.
