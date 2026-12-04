# Pipeline reentrenado de churn · v1 (845 variables)

Pipeline mensual productivo para DMEyF 2026 (Segunda Competencia). Procesa un CSV mensual desde `input/<yyyymm>.csv`, aplica control de calidad dinámico, transforma a percentiles con signo, construye historia de 6 meses, reentrena un LightGBM mensual con ventana móvil de 12 meses y genera la campaña (`output/churn_<yyyymm>.csv`) junto con un reporte acumulativo (`reporte.html`).

> **Sin datos privados:** este repositorio contiene únicamente código, esquemas congelados con 2019 y tablas agregadas de resultados (sin identificadores de clientes ni modelos entrenados).

---

## Qué contiene

- `motor.py`: motor completo del pipeline (ingesta y validación de entrada, control de calidad dinámico, variables de negocio, percentil con signo, historia de 6 meses, cierre de clase `m-2`, entrenamiento con límite de tiempo, evaluación madura y reporte HTML).
- `preparar.py`: inicialización única de una instancia con la historia de 2019 (`--hasta 201912` para operación desde 202001, o `--hasta 201907` para el banco de 2019).
- `operar.py`: interfaz CLI mensual (`estado`, `procesar`, `reporte`).
- `config.json`: hiperparámetros, ventana móvil (12 meses), política de envíos y presupuesto de tiempo (`900 s` con `150 s` de reserva).
- `listas_2019.json`: clasificación de variables congelada con datos de 2019 (845 columnas finales).
- `evaluar_banco_2019.py`: script reproducible para correr `v1` sobre el banco de 2019 (`201908`–`201910`) con las mismas reglas y economía que `experimentos/01_banco_2019` de `tp3-pipeline`.
- `VERSION.md`: registro de cambios de `v1` respecto de `v0` y experimentos negativos descartados.
- `resultados/`: tablas agregadas de la corrida 2020 (`registro_meses.csv` y `alertas_calidad.csv` cubren `202001`–`202010`; `resultados_maduros.csv` cubre `202001`–`202008`, los 8 meses con clase `BAJA+2` madura a `t+2`) y del banco de 2019 (`resultados_banco_2019.csv`).

---

## Instalación rápida

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso mensual (producción / ensayo 2020)

1. Preparar instancia una sola vez (con datos hasta `201912`):

```bash
python preparar.py --parquet /ruta/competencia_02_crudo.parquet --instancia /ruta/privada/instancia_v1
```

2. Procesar un mes nuevo:

```bash
python operar.py estado   --instancia /ruta/privada/instancia_v1
cp /ruta/202001.csv /ruta/privada/instancia_v1/input/
python operar.py procesar --instancia /ruta/privada/instancia_v1
```

---

## Reproducción en el banco de 2019 (`201908`–`201910`)

```bash
python evaluar_banco_2019.py --parquet /ruta/competencia_02_crudo.parquet --semillas 1 3 --hilos 8
```

### Resultados en el banco 2019 vs línea de base (`tp_main_optuna27` estático, 20 semillas, 4.500 envíos)

> **Advertencia metodológica:** `201908`–`201910` **no es una prueba fuera de muestra para `v1`**. Las listas de variables (`listas_2019.json`, incluida `senal_2019`) se definieron con `201901`–`201910`, y las 4 variables con historia agregadas en `v1` se eligieron mirando justamente esos tres cortes (`201908`–`201910`). Esta tabla sirve para contrastar el comportamiento operativo y el manejo de `201910` roto bajo el mismo protocolo del banco, no como una validación ciega.

Misma historia (`201901`–`201907`), sin máscaras hardcodeadas en `201908`–`201910` (en `201910` el detector dinámico anula automáticamente las 14 columnas en cero) y misma economía (`+1.072.500` por `BAJA+2`, `-27.500` por otro contacto). Los valores de `MAIN` corresponden a `experimentos/01_banco_2019/resultados/linea_de_base_por_mes.csv` en `thenseler-gmail/dmeyf2026` (`tp3-pipeline`, commit `dc107dd`).

| Mes | `MAIN` estático 20 sem (4.500 env) | `Clara845 v1` 1 sem (publicado) | `Clara845 v1` 3 sem (a 4.500 env) | Anuladas en `v1` |
| --- | ---: | ---: | ---: | ---: |
| `201908` | **216,15 M** | 207,79 M | 204,05 M | 0 |
| `201909` | 252,45 M | **255,86 M** | **261,25 M** | 0 |
| `201910` (roto) | 292,05 M | **298,95 M** | **300,85 M** | **14** |
| **Total 3 meses** | **760,65 M** | **762,60 M (+1,95 M)** | **766,15 M (+5,50 M)** | |
| **Tiempo / mes (8 hilos)** | 475 s (~8 min) | **88 s (~1,5 min)** | **250 s (~4 min)** | |

Detalle completo en `resultados/resultados_banco_2019.csv`. Para la corrida 2020: `resultados/registro_meses.csv` cubre `202001`–`202010` y `resultados/resultados_maduros.csv` cubre `202001`–`202008` (meses con clase madura).

