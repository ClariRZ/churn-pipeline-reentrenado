#!/usr/bin/env python3
"""Ejecuta el ensayo operativo v2 mes a mes (202001–202010) en Colab Pro o local.

Uso:
  python correr_v2.py --parquet /content/competencia_02_crudo.parquet --instancia /content/instancia_v2 --salida /content/resultados_v2
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd


MESES_DEFAULT = [202001, 202002, 202003, 202004, 202005, 202006, 202007, 202008, 202009, 202010]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--instancia", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--config", default=str(Path(__file__).with_name("config_v2.json")))
    ap.add_argument("--listas", default=str(Path(__file__).with_name("listas_2019.json")))
    ap.add_argument("--meses", type=int, nargs="+", default=MESES_DEFAULT)
    a = ap.parse_args()

    raiz = Path(__file__).resolve().parent
    inst = Path(a.instancia)
    dest = Path(a.salida)
    dest.mkdir(parents=True, exist_ok=True)

    def copiar_agregados():
        for fn in (
            "registro_meses.csv",
            "resultados_maduros.csv",
            "curvas.csv",
            "alertas_calidad.csv",
            "config.json",
            "esquema.json",
            "reporte.html",
        ):
            src = inst / fn
            if src.exists():
                shutil.copy(src, dest / fn)

    if not (inst / "estado.json").exists():
        shutil.rmtree(inst, ignore_errors=True)
        t0 = time.time()
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(raiz / "preparar_v2.py"),
                "--parquet",
                a.parquet,
                "--instancia",
                str(inst),
                "--config",
                a.config,
                "--listas",
                a.listas,
                "--hasta",
                "201912",
            ],
            check=True,
        )
        print(f"[v2] preparar_v2 completado en {time.time() - t0:.1f} s", flush=True)
        copiar_agregados()

    con = duckdb.connect()
    cols = [c[0] for c in con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [a.parquet]).description]
    raw_cols = [c for c in cols if c != "clase_ternaria" and not c.startswith("__")]
    col_sql = ", ".join(f'"{c}"' for c in raw_cols)

    for m in a.meses:
        est = subprocess.run(
            [sys.executable, str(raiz / "operar_v2.py"), "estado", "--instancia", str(inst)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if f"proximo_mes: {m}" not in est:
            print(f"[v2] {m}: ya procesado o fuera de orden; se saltea", flush=True)
            continue

        tmp_csv = inst.parent / f"_{m}_tmp.csv"
        con.execute(
            f"COPY (SELECT {col_sql} FROM read_parquet(?) WHERE foto_mes = ?) TO '{tmp_csv}' (FORMAT CSV, HEADER true, DELIMITER ',')",
            [a.parquet, m],
        )
        shutil.move(str(tmp_csv), str(inst / "input" / f"{m}.csv"))

        t1 = time.time()
        r = subprocess.run(
            [sys.executable, str(raiz / "operar_v2.py"), "procesar", "--instancia", str(inst)],
            capture_output=True,
            text=True,
        )
        ultima = (r.stdout.strip().splitlines() or ["?"])[-1]
        print(f"[v2] {m} ({time.time() - t1:.1f} s) | {ultima}", flush=True)
        if r.returncode != 0:
            print(r.stderr[-1500:], flush=True)
            sys.exit(r.returncode)
        copiar_agregados()

    con.close()
    res_path = inst / "resultados_maduros.csv"
    if res_path.exists():
        R = pd.read_csv(res_path)
        print("\n=== Resumen maduros v2 (ganancia publicada, corte 4.500 y banda 3.000–6.000) ===")
        print(
            R.groupby("estrategia", as_index=False)
            .agg(
                meses=("foto_mes", "count"),
                gan_pub_M=("ganancia_M", "sum"),
                gan_4500_M=("ganancia_ref_M", "sum"),
                banda_media_M=("banda_M", "mean"),
                auc_medio=("auc", "mean"),
            )
            .round(2)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
