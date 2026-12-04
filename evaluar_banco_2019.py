#!/usr/bin/env python3
"""Reproduce la evaluación de pipeline_reentrenado_v1 sobre el banco de 2019 (201908–201910).

Simula exactamente las reglas de `experimentos/01_banco_2019` de tp3-pipeline:
- Historia cargada antes de empezar: 201901–201907.
- Meses evaluados uno por uno como nuevos (sin clase, sin máscaras hardcodeadas): 201908, 201909, 201910.
- Economía: +1.072.500 por BAJA+2 estimulado, -27.500 por cualquier otro contacto.

Uso:
  python evaluar_banco_2019.py --parquet /ruta/competencia_02_crudo.parquet --semillas 1 3 --hilos 8
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import motor


ACIERTO = 1_072_500.0
OTRO = -27_500.0


def evaluar_mes(y_bool, score, enviar):
    enviar = enviar.astype(bool)
    hits = int(y_bool[enviar].sum())
    sends = int(enviar.sum())
    orden = np.lexsort((np.arange(len(score)), -score))
    g = np.cumsum(np.where(y_bool[orden], ACIERTO, OTRO))
    banda = g[2999:6000]
    k = int(np.argmax(g))
    h4500 = int(y_bool[orden[:4500]].sum())
    h3750 = int(y_bool[orden[:3750]].sum())
    return dict(
        envios=sends,
        b2_pub=hits,
        gan_pub_M=round((hits * ACIERTO + (sends - hits) * OTRO) / 1e6, 2),
        b2_4500=h4500,
        gan_4500_M=round((h4500 * ACIERTO + (4500 - h4500) * OTRO) / 1e6, 2),
        gan_3750_M=round((h3750 * ACIERTO + (3750 - h3750) * OTRO) / 1e6, 2),
        auc=round(float(motor.auc(y_bool, score)), 4),
        max_curva_M=round(float(g[k]) / 1e6, 2),
        en_max=k + 1,
        banda_M=round(float(banda.mean()) / 1e6, 2),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="Ruta a competencia_02_crudo.parquet")
    ap.add_argument("--trabajo", default="runs/banco_2019_v1", help="Carpeta temporal para la corrida")
    ap.add_argument("--semillas", type=int, nargs="+", default=[1, 3], help="Cantidades de semillas a probar")
    ap.add_argument("--hilos", type=int, default=8, help="Hilos de CPU para LightGBM")
    ap.add_argument("--p0", type=float, default=0.0316, help="Porcentaje inicial de envíos")
    a = ap.parse_args()

    aqui = Path(__file__).resolve().parent
    work = Path(a.trabajo).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    con = duckdb.connect()
    cols = [x[0] for x in con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [a.parquet]).description]
    raw_cols = [c for c in cols if c != "clase_ternaria" and not c.startswith("__")]
    col_sql = ", ".join(f'"{c}"' for c in raw_cols)

    csv_dir = work / "csv"
    csv_dir.mkdir()
    for m in (201908, 201909, 201910):
        out = csv_dir / f"{m}.csv"
        con.execute(
            f"COPY (SELECT {col_sql} FROM read_parquet(?) WHERE foto_mes = ?) TO '{out}' (FORMAT CSV, HEADER true, DELIMITER ',')",
            [a.parquet, m],
        )

    ids_by_m = {
        m: con.execute("SELECT numero_de_cliente FROM read_parquet(?) WHERE foto_mes = ? ORDER BY 1", [a.parquet, m])
        .fetchnumpy()["numero_de_cliente"]
        .astype(np.int64)
        for m in (201908, 201909, 201910, 201911, 201912)
    }
    y_true = {}
    for m, m1, m2 in ((201908, 201909, 201910), (201909, 201910, 201911), (201910, 201911, 201912)):
        a0, a1, a2 = ids_by_m[m], ids_by_m[m1], ids_by_m[m2]
        y_true[m] = dict(zip(a0, (np.isin(a0, a1) & ~np.isin(a0, a2))))

    rows = []
    for ns in a.semillas:
        cfg = json.loads((aqui / "config.json").read_text(encoding="utf-8"))
        cfg["semillas"] = ns
        cfg["hilos"] = a.hilos
        cfg_path = work / f"config_s{ns}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        inst_dir = work / f"inst_s{ns}"

        subprocess.run(
            [
                sys.executable,
                str(aqui / "preparar.py"),
                "--parquet",
                a.parquet,
                "--instancia",
                str(inst_dir),
                "--config",
                str(cfg_path),
                "--listas",
                str(aqui / "listas_2019.json"),
                "--hasta",
                "201907",
                "--p0",
                str(a.p0),
            ],
            check=True,
        )
        inst = motor.Instancia(inst_dir)
        for m in (201908, 201909, 201910):
            shutil.copy(csv_dir / f"{m}.csv", inst_dir / "input" / f"{m}.csv")
            t0 = time.time()
            fila = motor.procesar(inst, inst_dir / "input" / f"{m}.csv")
            dt = time.time() - t0
            out_df = pd.read_csv(inst_dir / "output" / f"churn_{m}.csv").sort_values("numero_de_cliente")
            ids = out_df["numero_de_cliente"].to_numpy(dtype=np.int64)
            y_bool = np.array([y_true[m][i] for i in ids], dtype=bool)
            sc_re = np.load(inst_dir / "meses" / str(m) / "score_lgbm_reentrenado.npy")
            ev = evaluar_mes(y_bool, sc_re, out_df["enviar"].to_numpy())
            ev.update(modelo=f"clara845_re_s{ns}", mes=m, anuladas=fila["variables_anuladas"], seg=round(dt, 1))
            rows.append(ev)

    df = pd.DataFrame(rows)
    out_csv = work / "resultados_banco_2019.csv"
    df.to_csv(out_csv, index=False)
    print("\n=== Resultados Clara845 v1 en el banco 2019 ===")
    print(df.to_string(index=False))
    print(f"\nGuardado en: {out_csv}")


if __name__ == "__main__":
    main()
