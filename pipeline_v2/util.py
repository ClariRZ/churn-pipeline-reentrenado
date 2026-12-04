"""Utilidades matemáticas, métricas económicas y escritura atómica."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .constantes import BANDA_EVAL


def mes_mas(mes: int, delta: int) -> int:
    """Suma o resta `delta` meses calendario a un entero YYYYMM."""
    total = (mes // 100) * 12 + (mes % 100 - 1) + delta
    return (total // 12) * 100 + (total % 12) + 1


def percentil_signo(valores: np.ndarray) -> np.ndarray:
    """Transforma a percentil dentro del mes preservando cero y signo: [-1, 0), 0, (0, 1]."""
    salida = np.full(valores.shape, np.nan, dtype=np.float32)
    finitos = np.isfinite(valores)
    salida[finitos & (valores == 0)] = 0.0

    pos = finitos & (valores > 0)
    n_pos = int(pos.sum())
    if n_pos > 0:
        salida[pos] = rankdata(valores[pos], method="average") / n_pos

    neg = finitos & (valores < 0)
    n_neg = int(neg.sum())
    if n_neg > 0:
        salida[neg] = -rankdata(-valores[neg], method="average") / n_neg

    return salida


def ordenar(score: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Orden descendente por score, desempatando determinísticamente por numero_de_cliente."""
    return np.lexsort((ids, -score))


def curva_ganancia(y_ord: np.ndarray, premio: float, costo: float) -> np.ndarray:
    """Ganancia acumulada en pesos al contactar los primeros k clientes ordenados."""
    y_bool = np.asarray(y_ord, dtype=bool)
    return np.cumsum(np.where(y_bool, premio - costo, -costo).astype(np.float64))


def meseta(y_ord: np.ndarray, premio: float, costo: float, ventana: int = 1000) -> tuple[float, int]:
    """Máximo de la curva de ganancia suavizada con media móvil centrada de `ventana` clientes."""
    g = curva_ganancia(y_ord, premio, costo)
    if len(g) == 0:
        return 0.0, 0
    if len(g) < ventana:
        idx = int(np.argmax(g))
        return float(g[idx]), idx + 1
    acum = np.cumsum(np.r_[0.0, g])
    suavizada = (acum[ventana:] - acum[:-ventana]) / ventana
    idx = int(np.argmax(suavizada))
    return float(suavizada[idx]), idx + ventana // 2


def banda_media(y_ord: np.ndarray, premio: float, costo: float, banda: tuple[int, int] = BANDA_EVAL) -> float:
    """Ganancia media entre los cortes `banda[0]` y `banda[1]` (inclusive, 1-indexed)."""
    g = curva_ganancia(y_ord, premio, costo)
    ini = max(0, banda[0] - 1)
    fin = min(len(g), banda[1])
    if fin <= ini:
        return float(g[-1]) if len(g) else 0.0
    return float(g[ini:fin].mean())


def ganancia_corte(y_ord: np.ndarray, k: int, premio: float, costo: float) -> tuple[int, float]:
    """Devuelve (aciertos, ganancia) contactando los primeros `k` clientes."""
    y_bool = np.asarray(y_ord, dtype=bool)
    n = min(int(k), len(y_bool))
    if n <= 0:
        return 0, 0.0
    aciertos = int(y_bool[:n].sum())
    return aciertos, float(aciertos * premio - n * costo)


def auc_binario(y: np.ndarray, score: np.ndarray) -> float:
    """AUC ROC exacto sobre etiquetas booleanas (sin riesgo de overflow entero)."""
    y_bool = np.asarray(y, dtype=bool)
    n1 = int(y_bool.sum())
    n0 = len(y_bool) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    rangos = rankdata(score, method="average")
    return float((rangos[y_bool].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def guardar_json(ruta: Path, obj: dict) -> None:
    """Escritura atómica de JSON vía archivo temporal + os.replace."""
    tmp = Path(f"{ruta}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, ruta)


def agregar_csv(ruta: Path, filas: list[dict], mes: int | None = None) -> None:
    """Agrega filas a un CSV reemplazando previamente ese `foto_mes` si existía (idempotente)."""
    if not filas:
        return
    nuevo = pd.DataFrame(filas)
    if ruta.exists():
        anterior = pd.read_csv(ruta)
        if mes is not None and "foto_mes" in anterior.columns:
            anterior = anterior[anterior["foto_mes"] != mes]
        nuevo = pd.concat([anterior, nuevo], ignore_index=True)
    tmp = Path(f"{ruta}.tmp")
    nuevo.to_csv(tmp, index=False)
    os.replace(tmp, ruta)
