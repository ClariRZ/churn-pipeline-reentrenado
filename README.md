# Pipeline reentrenado de churn · v2 (modular · Colab Pro)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ClariRZ/churn-pipeline-reentrenado/blob/v2/notebooks/colab_pro_v2.ipynb)

Rama `v2` del pipeline productivo de churn (la versión `v1` original permanece intacta en la rama `main`). Incorpora todas las mejoras levantadas en la revisión técnica de `v1` y está lista para ejecutarse en **Google Colab Pro** o en máquina local.

> **Sin datos privados:** contiene únicamente código, configuración, pruebas automáticas y notebook reproducible.

---

## Qué cambia en la v2 (punto por punto frente a la revisión de v1)

1. **Arquitectura modular y explicable en el oral (`pipeline_v2/`):**
   - `ingesta.py`: lectura tolerante a fallos (**nunca frena el mes**). Limpia filas con ID inválido, deduplica clientes repetidos conservando la fila más completa y continúa aunque falten >20 % de columnas, dejando aviso explícito.
   - `calidad.py`: detector dinámico con **referencia sana persistente** (si una columna llega rota 5+ meses seguidos, no se normaliza), **alerta de colapso de cardinalidad** (ej. continua → binaria 0/1) y **chequeo de columnas mezcladas entre clientes** (correlación de Spearman intermensual en variables ancla).
   - `features.py`: variables de negocio, percentiles con signo e historia de 6 meses con **puente opcional para meses anulados (`puente_rotas`)**.
   - `modelo.py`: LightGBM **determinístico** (`deterministic=True`, `force_col_wise=True`), 3 semillas por defecto para Colab Pro, presupuesto de tiempo por semilla (`TopeTiempo`) y **peso configurable de `BAJA+2`** (`peso_baja2 = 1.0` o `3.0`).
   - `politica.py`: políticas de envío desacopladas (`porcentaje_fijo`, `baja1_adelantada` usando la tasa de `BAJA+1` de `m-1` que se conoce un mes antes, `adaptativa_acotada`, `fija`) y **selector de campeón con histéresis** sobre banda madura (nunca conmuta mirando 1 solo mes).
   - `seleccion.py`: selección de variables estrictamente **sin fuga temporal** (`--recalcular-listas` en `preparar_v2.py`).
   - `reporte.py`: reporte HTML acumulativo de **doble audiencia** (*Vista Negocio* + *Vista Data Science y Operación*) informando siempre **las tres medidas** (publicado, corte a 4.500 y banda 3.000–6.000).
   - `orquestador.py`: flujo paso a paso con escrituras atómicas y rollback ante errores inesperados.
2. **Suite de pruebas automáticas (`tests/test_pipeline_v2.py`):** 10 pruebas unitarias y de integración (incluye reproducibilidad exacta byte a byte, falla persistente de 6 meses, colapso de cardinalidad, columna mezclada, ingesta sucia sin freno y política `BAJA+1` de `m-1`).
3. **Banco 2019 sin fuga y por piezas (`experimentos/evaluar_v2_banco_2019.py`):** recalcula listas y `p0` usando únicamente datos `≤ 201907`, evalúa `201908`–`201910` e informa siempre publicado, corte 4.500 y banda 3.000–6.000 para cada pieza por separado (fijo sin detector, fijo con detector, reentrenado base, peso 3 de `BAJA+2`, puente de rotas y política `BAJA+1`).

---

## Resultados verificados de v2

### 1. Ablación SIN FUGA en el banco de 2019 (`201908`–`201910`, 3 semillas, `deterministic=True`)

Listas de variables y porcentaje inicial `p0` recalculados **estrictamente con datos `≤ 201907`** (cero fuga de `201908`–`201910`). Se informan siempre las tres medidas (`resultados_v2/banco_2019_ablacion_resumen.csv`):

| Escenario | `p0` | Publicado (3m) | Corte 4.500 (3m) | Banda 3k–6k (media) | AUC medio | Seg/mes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_fijo_sin_detector` | 4,21 % | 706,88 M | 717,75 M | 237,35 M | 0,915 | 5 s |
| `02_fijo_con_detector` | 3,99 % | 725,25 M | 728,75 M | 240,40 M | 0,915 | 5 s |
| `03_reentrenado_base` | 3,99 % | 738,46 M | 754,05 M | 248,06 M | 0,919 | 85 s |
| **`04_reentrenado_peso3`** | **3,61 %** | **751,76 M** | **752,95 M** | **249,29 M** | **0,920** | **79 s** |
| `05_reentrenado_puente` | 4,18 % | 732,90 M | 749,65 M | 247,47 M | 0,920 | 58 s |
| **`06_reentrenado_baja1`** | **3,99 %** | **747,04 M** | **754,05 M** | **248,06 M** | **0,919** | **91 s** |

Con esta evidencia (100 % sin fuga de 2019) se adoptó en `config_v2.json`: `peso_baja2 = 3.0`, `politica = "baja1_adelantada"` y `puente_rotas = false`.

### 2. Corrida operativa completa `202001`–`202010` (`resultados_v2/2020_resultados_maduros.csv`)

Con `config_v2.json` congelado por la evidencia de 2019 (3 semillas, `deterministic=True`, 10/10 meses en plazo entre 247 y 300 s):

| Estrategia (8 meses maduros `202001`–`202008`) | Ganancia publicada (`baja1_adelantada`) | Ganancia a 3.750 | Ganancia a 4.500 | Techo acumulado | AUC medio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lgbm_reentrenado` (`v2`, 845 cols) | 1.410,03 M | **1.487,20 M** | **1.461,90 M** | **1.523,3 M** | **0,9345** |
| `lgbm_fijo` (`v2`, 201903–201910) | 1.336,33 M | — | 1.376,10 M | 1.413,1 M | 0,9310 |

**Hallazgos clave del ensayo 2020:**
- **Ranking récord:** `v2` reentrenado alcanzó **1.487,20 M a 3.750 envíos** y **1.461,90 M a 4.500 envíos** (techo `1.523,3 M`, AUC `0,9345`), superando a `v1` (`1.446,5 M` a 3.750) y a `MAIN` fijo/reentrenado en el mismo corte.
- **Calidad en 202006 y 202010:** anuló automáticamente las 47 variables rotas en junio 2020 (`265,65 M` a 4.500) y en octubre 2020 detectó con la nueva regla `cardinalidad` el colapso de `cmobile_app_trx` a binario 0/1 sin reglas hardcodeadas.
- **Nota honesta sobre la política de envíos:** aunque `baja1_adelantada` ganó +8,6 M en 2019, en 2020 rindió `1.410,0 M` (por debajo de cortes fijos de `3.750`–`4.500`) porque `p0` arrancó en 3,40 % y el shock exógeno de abril afectó a `BAJA+1` de marzo con desfase de un mes. Reporte interactivo de doble audiencia disponible en `resultados_v2/reporte_v2_2020.html`.

---

## Cómo correr en Colab Pro

1. Abrir el notebook con un clic:
   - https://colab.research.google.com/github/ClariRZ/churn-pipeline-reentrenado/blob/v2/notebooks/colab_pro_v2.ipynb
2. Seleccionar entorno **High-RAM / CPU** en Colab Pro.
3. Ajustar la ruta `PARQUET` en la celda 2 hacia tu `competencia_02_crudo.parquet` en Google Drive.
4. Ejecutar en orden: pruebas automáticas → ablación sin fuga en 2019 → corrida operativa 2020 (`202001`–`202010`) → descarga del `reporte.html` de doble audiencia.

## Cómo correr en local

```bash
python -m unittest discover -s tests -v

# Ablación sin fuga por piezas en banco 2019 (201908–201910)
python experimentos/evaluar_v2_banco_2019.py --parquet /ruta/competencia_02_crudo.parquet --semillas 3 --hilos 8

# Corrida operativa completa 202001–202010
python correr_v2.py --parquet /ruta/competencia_02_crudo.parquet --instancia /ruta/instancia_v2 --salida /ruta/resultados_v2
```
