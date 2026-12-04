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
