"""Entrenamiento reproducible de LightGBM con presupuesto de tiempo y peso configurable BAJA+2."""

import time

import lightgbm as lgb
import numpy as np


class TopeTiempo:
    """Callback de LightGBM que detiene el entrenamiento de forma limpia al vencer el límite."""

    def __init__(self, limite_epoch: float):
        self.limite_epoch = limite_epoch

    def __call__(self, env):
        if time.time() > self.limite_epoch:
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list or [])


def armar_muestra(
    meses: list[int],
    semilla: int,
    fraccion_continua: float,
    peso_baja2: float,
    cargar_mes_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Submuestrea CONTINUA y asigna peso configurable a BAJA+2 vs BAJA+1/CONTINUA."""
    rng = np.random.default_rng(semilla)
    Xs, ys, ws = [], [], []
    for mm in meses:
        y1 = cargar_mes_fn(mm, "y1").astype(bool)
        y2 = cargar_mes_fn(mm, "y2").astype(bool)
        sel = np.flatnonzero(y1 | (rng.random(len(y1)) < fraccion_continua))
        Xs.append(cargar_mes_fn(mm, "blk", mmap=True)[sel])
        ys.append(y1[sel].astype(np.float32))
        w = np.ones(len(sel), dtype=np.float32)
        if peso_baja2 != 1.0:
            w[y2[sel]] = float(peso_baja2)
        ws.append(w)
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def entrenar_ensamble(
    meses: list[int],
    cfg: dict,
    hilos: int,
    cargar_mes_fn,
    limite_epoch: float | None = None,
    semillas: int | None = None,
) -> dict | None:
    """Entrena un ensamble determinístico de LightGBM repartiendo el presupuesto de tiempo por semilla."""
    inicio = time.time()
    n_semillas = int(semillas or cfg["semillas"])
    peso_baja2 = float(cfg.get("peso_baja2", 1.0))

    params_base = {
        "objective": "binary",
        "learning_rate": cfg["tasa_aprendizaje"],
        "num_leaves": cfg["hojas"],
        "min_data_in_leaf": cfg["min_por_hoja"],
        "feature_fraction": cfg["fraccion_variables"],
        "lambda_l2": cfg["lambda_l2"],
        "max_bin": cfg["max_bin"],
        "num_threads": hilos,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }

    modelos = []
    arboles = []
    filas = 0

    for s in range(n_semillas):
        if limite_epoch is not None and time.time() > limite_epoch:
            break
        Xtr, ytr, wtr = armar_muestra(
            meses=meses,
            semilla=1000 + s,
            fraccion_continua=cfg["fraccion_continua"],
            peso_baja2=peso_baja2,
            cargar_mes_fn=cargar_mes_fn,
        )
        filas = len(ytr)
        callbacks = None
        if limite_epoch is not None:
            cupo_s = inicio + (limite_epoch - inicio) * (s + 1) / n_semillas
            callbacks = [TopeTiempo(cupo_s)]

        ds = lgb.Dataset(Xtr, label=ytr, weight=wtr if peso_baja2 != 1.0 else None)
        params = {
            **params_base,
            "seed": s,
            "feature_fraction_seed": 2000 + s,
            "bagging_seed": 3000 + s,
            "data_random_seed": 4000 + s,
        }
        booster = lgb.train(params, ds, num_boost_round=cfg["arboles"], callbacks=callbacks)
        n_arb = booster.num_trees()
        arboles.append(n_arb)
        if n_arb >= cfg["arboles_minimos"]:
            modelos.append(booster)

    if not modelos:
        return None

    return {
        "modelos": modelos,
        "arboles": arboles,
        "seg": round(time.time() - inicio, 2),
        "filas": filas,
        "desde": meses[0],
        "hasta": meses[-1],
        "peso_baja2": peso_baja2,
    }


def puntuar_ensamble(mod: dict, X: np.ndarray, hilos: int) -> np.ndarray:
    """Promedio determinístico de probabilidades del ensamble."""
    preds = [b.predict(X, num_threads=hilos) for b in mod["modelos"]]
    return np.mean(preds, axis=0).astype(np.float64)
