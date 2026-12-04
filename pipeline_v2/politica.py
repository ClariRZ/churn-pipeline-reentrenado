"""Políticas de envío (incluyendo señal rápida BAJA+1 de m-1) y selector de campeón con histéresis."""

import numpy as np

from .constantes import ESTR
from .util import mes_mas


def calcular_envios(
    estrategia: str,
    mes: int,
    n_clientes: int,
    cfg: dict,
    est: dict,
) -> tuple[int, float | None, str]:
    """Decide la cantidad de envíos para una estrategia en el mes `mes`.

    Políticas soportadas:
    - `fija`: cantidad fija `k_fijo`.
    - `porcentaje_fijo`: porcentaje fijo `p0` calibrado en entrenamiento (sin latigazo).
    - `baja1_adelantada`: escala `p0` con la tasa de BAJA+1 de `m-1` (disponible 1 mes antes
      que BAJA+2) relativa a su mediana histórica, con amortiguación y límites duros.
    - `adaptativa_acotada`: mediana de `p0` y óptimos de `t-2..t-4`, acotada en torno a `p0`.
    """
    politica = cfg["politica"]
    p0 = float(est["p0"])

    if politica == "fija":
        k = min(n_clientes, int(cfg["k_fijo"]))
        return k, None, f"fija ({k})"

    if politica == "porcentaje_fijo":
        k = max(1, min(n_clientes, int(round(p0 * n_clientes))))
        return k, p0, f"porcentaje_fijo ({100 * p0:.2f} %)"

    if politica == "baja1_adelantada":
        tasa_b1 = est.get("tasa_baja1", {})
        m_prev = str(mes_mas(mes, -1))
        actual = tasa_b1.get(m_prev)
        hist = [v for k_m, v in sorted(tasa_b1.items()) if int(k_m) < int(m_prev) and v is not None and v > 0]
        if actual is not None and actual > 0 and len(hist) >= 3:
            ref = float(np.median(hist[-6:]))
            ratio = actual / ref if ref > 0 else 1.0
            alpha = float(cfg.get("baja1_alpha", 0.5))
            f_min = float(cfg.get("baja1_min_factor", 0.70))
            f_max = float(cfg.get("baja1_max_factor", 1.35))
            factor = float(np.clip(ratio ** alpha, f_min, f_max))
            pct = float(np.clip(p0 * factor, 0.01, 0.12))
            k = max(1, min(n_clientes, int(round(pct * n_clientes))))
            return k, pct, f"baja1_m-1 ({100*actual:.3f}% vs ref {100*ref:.3f}%, factor {factor:.2f})"
        k = max(1, min(n_clientes, int(round(p0 * n_clientes))))
        return k, p0, f"baja1_inicial ({100 * p0:.2f} %)"

    if politica == "adaptativa_acotada":
        conocidos = [est["pct_opt"].get(estrategia, {}).get(str(mes_mas(mes, -k))) for k in (2, 3, 4)]
        vals = [p0] + [x for x in conocidos if x is not None]
        med = float(np.median(vals))
        delta = float(cfg.get("adaptativa_delta_max", 0.005))
        pct = float(np.clip(med, max(0.005, p0 - delta), p0 + delta))
        k = max(1, min(n_clientes, int(round(pct * n_clientes))))
        return k, pct, f"adaptativa_acotada ({100 * pct:.2f} %)"

    # Compatibilidad con adaptativa libre (v1)
    conocidos = [est["pct_opt"].get(estrategia, {}).get(str(mes_mas(mes, -k))) for k in (2, 3, 4)]
    pct = float(np.median([p0] + [x for x in conocidos if x is not None]))
    k = max(1, min(n_clientes, int(round(pct * n_clientes))))
    return k, pct, f"adaptativa ({100 * pct:.2f} %)"


def elegir_campeon(mes: int, cfg: dict, est: dict) -> tuple[str, str]:
    """Elige qué estrategia firma la campaña con histéresis real con estado (recuerda el campeón previo)."""
    modo = cfg.get("selector_campeon", "histeresis")
    principal = ESTR[0]
    actual = est.get("campeon_actual") or principal
    if actual not in ESTR:
        actual = principal

    if modo == "siempre_reentrenado":
        return principal, "regla fija: principal reentrenado"

    # Comparar en métrica desacoplada de la política de envíos (banda 3.000–6.000)
    ventana = [str(mes_mas(mes, -k)) for k in (2, 3, 4)]
    metrica = est.get("banda_real") or est.get("gan_real", {})
    maduros = [x for x in ventana if all(x in metrica.get(e, {}) for e in ESTR)]
    min_meses = int(cfg.get("min_meses_maduros_campeon", 2))

    if len(maduros) < min_meses:
        return actual, f"menos de {min_meses} meses maduros ({len(maduros)}); se mantiene {actual}"

    prom = {e: float(np.mean([metrica[e][x] for x in maduros])) for e in ESTR}
    margen = float(cfg.get("margen_histeresis_M", 2.0)) * 1e6
    mejor = max(ESTR, key=lambda e: prom[e])

    # Histéresis simétrica con estado: solo cambia desde `actual` si `mejor` lo supera por >= margen
    if mejor != actual:
        ventaja = prom[mejor] - prom[actual]
        if ventaja < margen:
            return actual, f"histéresis mantiene {actual} en {', '.join(maduros[::-1])} (ventaja {mejor} +{ventaja/1e6:.2f} M < margen)"
        return mejor, f"cambio a {mejor} en {', '.join(maduros[::-1])} (+{ventaja/1e6:.2f} M >= margen)"

    return actual, f"se mantiene {actual} en {', '.join(maduros[::-1])}"
