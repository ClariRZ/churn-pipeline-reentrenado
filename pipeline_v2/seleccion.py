"""Selección de variables sin fuga temporal, calculada estrictamente hasta un mes dado."""

import numpy as np

from .util import auc_binario


def seleccionar_listas_sin_fuga(
    meses_con_clase: list[int],
    originales: list[str],
    cargar_raw_fn,
    cargar_y2_fn,
    cargar_rota_fn,
    umbral_senal: float = 0.05,
    umbral_desvio: float = 0.05,
) -> dict:
    """Clasifica las 152 variables usando únicamente los meses con clase conocida (sin fuga).

    Para cada variable y cada mes sano (no anulado por calidad), calcula |AUC - 0.5| contra BAJA+2.
    - `inestables`: señal >= umbral_senal pero desvío mensual > umbral_desvio.
    - `senal`: señal >= umbral_senal, desvío <= umbral_desvio y sin cruzar 0.5 (mismo signo).
    """
    n_cols = len(originales)
    aucs_por_col: list[list[float]] = [[] for _ in range(n_cols)]

    for mes in meses_con_clase:
        X = cargar_raw_fn(mes)
        y2 = cargar_y2_fn(mes).astype(bool)
        rota = cargar_rota_fn(mes)
        if int(y2.sum()) < 20:
            continue
        for j in range(n_cols):
            if rota[j]:
                continue
            col = X[:, j]
            fin = np.isfinite(col)
            if int(fin.sum()) < 500:
                continue
            y_sub = y2[fin]
            if int(y_sub.sum()) < 20:
                continue
            c_sub = col[fin]
            if np.nanmin(c_sub) == np.nanmax(c_sub):
                continue
            a = auc_binario(y_sub, c_sub)
            if np.isfinite(a):
                aucs_por_col[j].append(a)

    inestables = []
    senal = []
    for j, nombre in enumerate(originales):
        vals = aucs_por_col[j]
        if len(vals) < 2:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        desv = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        media = float(np.mean(arr))
        fuerza = abs(media - 0.5)
        cruza = bool((arr.min() < 0.5) and (arr.max() > 0.5))
        if fuerza >= umbral_senal:
            if desv > umbral_desvio:
                inestables.append(nombre)
            elif not cruza:
                senal.append(nombre)

    return {
        "meses_medidos": list(meses_con_clase),
        "inestables": inestables,
        "senal": senal,
    }
