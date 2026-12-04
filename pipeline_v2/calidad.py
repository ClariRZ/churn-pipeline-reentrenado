"""Control de calidad dinámico v2: referencia sana persistente, cardinalidad y chequeo de mezcla."""

import warnings

import numpy as np
from scipy.stats import spearmanr

from .constantes import VARS_MEZCLA


def _contar_unicos(col: np.ndarray, tope: int = 50) -> int:
    """Cuenta valores finitos distintos en una columna (acotado para velocidad)."""
    fin = col[np.isfinite(col)]
    if len(fin) == 0:
        return 0
    # Muestreo determinístico si hay muchas filas para mantener latencia < 0.1 s
    if len(fin) > 10000:
        paso = max(1, len(fin) // 10000)
        fin = fin[::paso]
    return int(min(tope, len(np.unique(fin))))


def evaluar_calidad(
    Xm: np.ndarray,
    mes: int,
    originales: list[str],
    perfiles: dict,
    activo: bool = True,
    anular_cardinalidad: bool = False,
    ids_actual: np.ndarray | None = None,
    ids_previo: np.ndarray | None = None,
    X_previo_clave: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, list[dict]]:
    """Detecta variables rotas comparando contra los últimos 6 meses SANOS de cada variable.

    Mejoras respecto de v1:
    1. Referencia solo con meses aceptados (sanos) por columna -> una falla persistente
       de 5+ meses NO se normaliza.
    2. Regla de cambio de cardinalidad -> detecta colapsos de variables continuas a binarias (0/1).
    3. Chequeo de correlación intermensual en variables ancla -> detecta columnas mezcladas entre clientes.
    """
    n_cols = Xm.shape[1]
    fin = np.isfinite(Xm)
    nz = fin & (Xm != 0)
    z = 1.0 - nz.mean(axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mn = np.nanmin(Xm, axis=0)
        mx = np.nanmax(Xm, axis=0)
        md = np.nanmedian(np.where(nz, Xm, np.nan), axis=0)

    cst = ~(mx > mn)
    uniq = np.array([_contar_unicos(Xm[:, j]) for j in range(n_cols)], dtype=np.int16)

    rota = np.zeros(n_cols, dtype=bool)
    alertas: list[dict] = []

    idx_prev = [i for i, mm in enumerate(perfiles["meses"]) if mm < mes]
    if len(idx_prev) >= 2:
        # Construir referencia por columna usando los últimos hasta 6 meses ACEPTADOS (sanos)
        rz = np.full(n_cols, np.nan, dtype=np.float64)
        rc = np.zeros(n_cols, dtype=bool)
        rm = np.full(n_cols, np.nan, dtype=np.float64)
        ru = np.full(n_cols, np.nan, dtype=np.float64)
        tiene_ref = np.zeros(n_cols, dtype=bool)

        pz_hist = perfiles["pz"]
        pc_hist = perfiles["pc"]
        pm_hist = perfiles["pm"]
        pu_hist = perfiles["pu"]
        ok_hist = perfiles["ok"]

        for j in range(n_cols):
            sanos = [i for i in idx_prev if ok_hist[i][j]][-6:]
            if len(sanos) < 2:
                # Respaldo si aún no hay 2 meses sanos registrados
                sanos = idx_prev[-6:]
            if len(sanos) < 2:
                continue
            tiene_ref[j] = True
            rz[j] = float(np.median([pz_hist[i][j] for i in sanos]))
            rc[j] = float(np.median([float(pc_hist[i][j]) for i in sanos])) >= 0.5
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rm[j] = float(np.nanmedian([pm_hist[i][j] for i in sanos]))
                ru[j] = float(np.nanmedian([pu_hist[i][j] for i in sanos]))

        muerta = tiene_ref & (z >= 0.999) & (rz < 0.99)
        const = tiene_ref & cst & ~rc & ~muerta
        parcial = tiene_ref & ((z - rz) > 0.30) & ~muerta & ~const
        cardinalidad = tiene_ref & (ru >= 20) & (uniq <= 2) & ~(muerta | const | parcial)

        with np.errstate(divide="ignore", invalid="ignore"):
            esc = np.abs(md) / np.abs(rm)
        escala = tiene_ref & np.isfinite(esc) & ((esc > 3.0) | (esc < 1.0 / 3.0)) & ~(muerta | const | parcial)

        rota = muerta | const | parcial | (cardinalidad if anular_cardinalidad else False)

        reglas = (
            ("muerta", muerta, True),
            ("constante", const, True),
            ("parcial", parcial, True),
            ("cardinalidad", cardinalidad, bool(anular_cardinalidad)),
            ("escala", escala, False),
        )
        for regla, mascara, anula in reglas:
            for j in np.flatnonzero(mascara):
                alertas.append(
                    {
                        "foto_mes": mes,
                        "variable": originales[j],
                        "regla": regla,
                        "anulada": bool(anula and activo),
                        "ceros_o_na": round(float(z[j]), 4),
                        "referencia": round(float(rz[j]), 4) if np.isfinite(rz[j]) else None,
                    }
                )

    # Chequeo de columnas mezcladas entre clientes en variables ancla
    if ids_actual is not None and ids_previo is not None and X_previo_clave:
        col_idx = {c: i for i, c in enumerate(originales)}
        comunes, idx_a, idx_p = np.intersect1d(ids_actual, ids_previo, return_indices=True)
        if len(comunes) >= 1000:
            paso = max(1, len(comunes) // 5000)
            ia, ip = idx_a[::paso], idx_p[::paso]
            for var in VARS_MEZCLA:
                if var not in col_idx or var not in X_previo_clave:
                    continue
                j = col_idx[var]
                if rota[j]:
                    continue
                va = Xm[ia, j]
                vp = X_previo_clave[var][ip]
                m_ok = np.isfinite(va) & np.isfinite(vp)
                if int(m_ok.sum()) < 500:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho = spearmanr(va[m_ok], vp[m_ok]).statistic
                if np.isfinite(rho) and rho < 0.25:
                    alertas.append(
                        {
                            "foto_mes": mes,
                            "variable": var,
                            "regla": "posible_mezcla_clientes",
                            "anulada": False,
                            "ceros_o_na": round(float(z[j]), 4),
                            "referencia": round(float(rho), 4),
                        }
                    )

    Xm_out = Xm.copy()
    if activo:
        Xm_out[:, rota] = np.nan
    else:
        rota[:] = False

    aceptada = ~rota
    perfil_mes = {
        "pz": z.astype(np.float32),
        "pc": cst.astype(bool),
        "pm": md.astype(np.float32),
        "pu": uniq,
        "ok": aceptada,
    }
    return Xm_out, rota, perfil_mes, alertas
