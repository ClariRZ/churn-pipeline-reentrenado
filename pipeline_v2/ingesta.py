"""Ingesta tolerante a fallos: nunca frena la entrega de campaña ante datos raros."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .constantes import ID, MES
from .util import mes_mas


class ErrorEntradaFatal(Exception):
    """Solo para archivos irrecuperables (nombre inválido, repetido, vacío o sin columna ID)."""


def leer_csv_tolerante(
    ruta: Path,
    originales: list[str],
    meses_procesados: list[int],
    ultimo_ids: np.ndarray | None = None,
) -> tuple[int, np.ndarray, np.ndarray, list[str]]:
    """Lee un CSV mensual limpiando anomalías recuperables sin frenar el pipeline.

    Política de no-detención (lección de auditoría):
    - Filas con `numero_de_cliente` inválido/nulo -> se descartan con aviso.
    - Clientes duplicados -> se deduplican conservando la fila con más valores no nulos.
    - Faltan columnas (incluso > 20 %) -> quedan como NaN con aviso crítico.
    - `foto_mes` distinto en algunas filas -> se filtran con aviso (si todas difieren, avisa y sigue).
    - `clase_ternaria` presente -> se ignora con aviso.
    """
    nombre = Path(ruta).name
    match = re.fullmatch(r"(\d{6})\.csv", nombre)
    if not match:
        raise ErrorEntradaFatal(f"NOMBRE_INVALIDO: {nombre}. Se espera <yyyymm>.csv")

    mes = int(match.group(1))
    avisos: list[str] = []

    if mes in meses_procesados:
        raise ErrorEntradaFatal(f"MES_YA_PROCESADO: {mes}. Cada archivo se procesa una sola vez.")
    if meses_procesados:
        esperado = mes_mas(meses_procesados[-1], 1)
        if mes != esperado:
            raise ErrorEntradaFatal(f"EN_ESPERA_DE_MES: llegó {mes} y corresponde {esperado}")

    try:
        df = pd.read_csv(ruta, sep=",", low_memory=False)
    except Exception as exc:
        raise ErrorEntradaFatal(f"CSV_ILEGIBLE: {exc}") from exc

    if len(df) == 0:
        raise ErrorEntradaFatal("ARCHIVO_VACIO")
    if ID not in df.columns:
        raise ErrorEntradaFatal(f"FALTA_COLUMNA_OBLIGATORIA: {ID}")

    # 1. Validar y limpiar numero_de_cliente (sin frenar el mes)
    ids_num = pd.to_numeric(df[ID], errors="coerce")
    invalidos = ids_num.isna() | ~np.isfinite(ids_num)
    if invalidos.any():
        n_inv = int(invalidos.sum())
        avisos.append(f"FILAS_ID_INVALIDO: se descartaron {n_inv} filas sin numero_de_cliente válido")
        df = df.loc[~invalidos].copy()
        ids_num = ids_num.loc[~invalidos]

    if len(df) == 0:
        raise ErrorEntradaFatal("SIN_CLIENTES_VALIDOS")

    df = df.copy()
    df["_id_clean"] = ids_num.to_numpy(dtype=np.int64)

    # 2. Revisar foto_mes (tolerante: NUNCA descarta clientes presentes para no fabricar bajas falsas)
    if MES not in df.columns:
        avisos.append(f"FALTA_COLUMNA_FOTO_MES: se asume {mes} por nombre de archivo")
    else:
        fm = pd.to_numeric(df[MES], errors="coerce")
        distintos = fm != mes
        if distintos.any():
            n_dist = int(distintos.sum())
            if n_dist < len(df):
                avisos.append(
                    f"FOTO_MES_MIXTO: {n_dist} filas con foto_mes distinto de {mes}; "
                    "se conservan para no fabricar bajas falsas"
                )
            else:
                avisos.append(f"FOTO_MES_DISTINTO_TOTAL: todas las filas difieren de {mes}; se procesa igual")

    # 3. Deduplicar clientes repetidos de forma determinística (conserva fila más completa)
    if df["_id_clean"].duplicated().any():
        n_dup = int(df["_id_clean"].duplicated().sum())
        avisos.append(f"CLIENTES_REPETIDOS: se deduplicaron {n_dup} filas repetidas (fila más completa)")
        df["_nnz"] = df.notna().sum(axis=1)
        df = (
            df.sort_values(["_id_clean", "_nnz"], ascending=[True, True], kind="mergesort")
            .drop_duplicates(subset=["_id_clean"], keep="last")
            .drop(columns=["_nnz"])
        )

    # 4. Ignorar clase_ternaria si llegó por error
    if "clase_ternaria" in df.columns:
        avisos.append("CLASE_IGNORADA: el archivo trae clase_ternaria; se ignora")

    # 5. Control de esquema (nunca frena aunque falten > 20 % de columnas)
    faltan = [c for c in originales if c not in df.columns]
    if faltan:
        pct_f = 100.0 * len(faltan) / max(1, len(originales))
        prefijo = "ALERTA_CRITICA_COLUMNAS_FALTANTES" if pct_f > 20.0 else "COLUMNAS_FALTANTES"
        avisos.append(f"{prefijo}: faltan {len(faltan)}/{len(originales)} ({pct_f:.1f} %): {', '.join(faltan[:8])}")

    sobran = [c for c in df.columns if c not in originales and c not in (ID, MES, "clase_ternaria", "_id_clean")]
    if sobran:
        avisos.append(f"COLUMNAS_DESCONOCIDAS: se ignoran {len(sobran)} columnas extra")

    # 6. Cambio brusco de tamaño de cartera
    ids = df["_id_clean"].to_numpy(dtype=np.int64)
    if ultimo_ids is not None and len(ultimo_ids) > 0:
        cambio = len(ids) / len(ultimo_ids) - 1.0
        if abs(cambio) > 0.30:
            avisos.append(f"CAMBIO_POBLACION: {100.0 * cambio:+.1f} % respecto del mes anterior")

    # 7. Construir matriz numérica ordenada por cliente
    X = np.full((len(df), len(originales)), np.nan, dtype=np.float32)
    for j, col in enumerate(originales):
        if col in df.columns:
            X[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
    X[~np.isfinite(X)] = np.nan

    orden = np.argsort(ids, kind="mergesort")
    return mes, ids[orden], X[orden], avisos
