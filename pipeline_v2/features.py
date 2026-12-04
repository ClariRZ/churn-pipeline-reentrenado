"""Transformaciones de negocio, percentiles con signo e historia de 6 meses (con puente opcional)."""

import warnings

import numpy as np

from .constantes import NEG, RATIOS
from .util import mes_mas, percentil_signo


def transformar_mes(
    Xm: np.ndarray,
    rota: np.ndarray,
    col_map: dict[str, int],
    n_orig: int,
    n_total: int,
    es_binaria: np.ndarray,
) -> np.ndarray:
    """Agrega variables de negocio y transforma las continuas a percentil con signo dentro del mes."""
    n_filas = len(Xm)
    Z = np.full((n_filas, n_total), np.nan, dtype=np.float32)
    Z[:, :n_orig] = Xm

    rt = np.zeros(n_total, dtype=bool)
    rt[:n_orig] = rota

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for nombre, (op, comps) in NEG.items():
            cs = [col_map[c] for c in comps if c in col_map]
            if not cs:
                continue
            bloque = Z[:, cs]
            val = np.nansum(bloque, axis=1) if op == "suma" else np.nanmax(bloque, axis=1)
            val = np.where(np.isfinite(bloque).any(axis=1), val, np.nan)
            if rt[cs].any():
                val[:] = np.nan
                rt[col_map[nombre]] = True
            Z[:, col_map[nombre]] = val

    for nombre, (num, den, usar_abs) in RATIOS.items():
        if num not in col_map or den not in col_map:
            continue
        denominador = np.abs(Z[:, col_map[den]]) if usar_abs else Z[:, col_map[den]]
        with np.errstate(divide="ignore", invalid="ignore"):
            val = Z[:, col_map[num]] / denominador
        val[~np.isfinite(val)] = np.nan
        Z[:, col_map[nombre]] = val

    for j in np.flatnonzero(~es_binaria):
        Z[:, j] = percentil_signo(Z[:, j])

    return Z


def construir_historia(
    Z: np.ndarray,
    ids_m: np.ndarray,
    mes: int,
    bcols: list[int],
    hcols: list[int],
    cargar_mes_fn,
    tiene_mes_fn,
    puente_rotas: bool = False,
) -> np.ndarray:
    """Construye matriz final: variables base + 8 resúmenes históricos de 6 meses.

    Si `puente_rotas=True`, cuando una columna quedó completamente anulada (100 % NaN)
    en m-1, `lag1` puentea con m-2 (y `lag2` con m-3) para evitar que el impacto de un
    mes roto borre los deltas del mes siguiente.
    """
    n_filas = len(Z)
    nb = len(bcols)
    nh = len(hcols)
    n_feats = nb + 8 * nh

    actual = Z[:, hcols]
    W = np.full((6, n_filas, nh), np.nan, dtype=np.float32)
    W[0] = actual

    for k in range(1, 6):
        mk = mes_mas(mes, -k)
        if not tiene_mes_fn(mk):
            continue
        prev_ids = cargar_mes_fn(mk, "ids")
        pos = np.searchsorted(prev_ids, ids_m)
        pos[pos >= len(prev_ids)] = 0
        ok = prev_ids[pos] == ids_m
        W[k][ok] = cargar_mes_fn(mk, "pct", mmap=True)[pos[ok]]

    lag1 = W[1].copy()
    lag2 = W[2].copy()
    if puente_rotas:
        # Si toda la columna en lag1 está vacía (mes m-1 anulado por calidad), puentear con m-2 / m-3
        vacia_1 = ~np.isfinite(lag1).any(axis=0)
        for j in np.flatnonzero(vacia_1):
            for k_alt in (2, 3):
                if np.isfinite(W[k_alt, :, j]).any():
                    lag1[:, j] = W[k_alt, :, j]
                    break
        vacia_2 = ~np.isfinite(lag2).any(axis=0)
        for j in np.flatnonzero(vacia_2):
            for k_alt in (3, 4):
                if np.isfinite(W[k_alt, :, j]).any():
                    lag2[:, j] = W[k_alt, :, j]
                    break

    fin = np.isfinite(W)
    nobs = fin.sum(axis=0)
    W0 = np.where(fin, W, 0.0)
    tk = -np.arange(6, dtype=np.float32)[:, None, None]

    sx = W0.sum(axis=0)
    st = (fin * tk).sum(axis=0)
    stx = (W0 * tk).sum(axis=0)
    stt = (fin * tk * tk).sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        avg6 = np.where(nobs > 0, sx / nobs, np.nan)
        den = nobs * stt - st * st
        slope6 = np.where((nobs >= 3) & (den > 0), (nobs * stx - st * sx) / den, np.nan)

    min6 = np.where(nobs > 0, np.where(fin, W, np.inf).min(axis=0), np.nan)
    max6 = np.where(nobs > 0, np.where(fin, W, -np.inf).max(axis=0), np.nan)

    blk = np.empty((n_filas, n_feats), dtype=np.float32)
    blk[:, :nb] = Z[:, bcols]

    resumenes = (lag1, lag2, actual - lag1, actual - lag2, avg6, min6, max6, slope6)
    for q, arr in enumerate(resumenes):
        blk[:, nb + q * nh : nb + (q + 1) * nh] = arr

    return blk
