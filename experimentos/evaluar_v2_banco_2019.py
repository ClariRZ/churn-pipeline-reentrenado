#!/usr/bin/env python3
"""Evaluación SIN FUGA de las piezas de v2 en el banco de 2019 (201908–201910).

Cumple exactamente las recomendaciones de la revisión de v1:
1. Sin fuga: recalcula listas de variables y porcentaje inicial p0 usando ÚNICAMENTE
   datos hasta 201907 (meses con clase cerrada 201901–201905).
2. Informa SIEMPRE las tres medidas: lo publicado, corte a 4.500 envíos y banda 3.000–6.000.
3. Mide las piezas de a una:
   - 01_fijo_sin_detector
   - 02_fijo_con_detector
   - 03_reentrenado_s3 (porcentaje_fijo sin fuga)
   - 04_reentrenado_peso3 (peso_baja2 = 3.0)
   - 05_reentrenado_puente (puente_rotas = True)
   - 06_reentrenado_baja1 (política con tasa BAJA+1 de m-1)

Uso:
  python experimentos/evaluar_v2_banco_2019.py --parquet /ruta/competencia_02_crudo.parquet --hilos 8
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

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from pipeline_v2.constantes import DEFAULT_CONFIG
from pipeline_v2.orquestador import InstanciaV2, procesar_mes_v2
from pipeline_v2.util import auc_binario, banda_media, ganancia_corte, meseta, ordenar


ACIERTO = 1_072_500.0
OTRO = -27_500.0


def evaluar_prediccion(y_bool: np.ndarray, score: np.ndarray, enviar: np.ndarray) -> dict:
    enviar_b = enviar.astype(bool)
    hits_pub = int(y_bool[enviar_b].sum())
    sends_pub = int(enviar_b.sum())
    gan_pub = hits_pub * ACIERTO + (sends_pub - hits_pub) * OTRO

    yo = y_bool[ordenar(score, np.arange(len(score)))]
    h4500, g4500 = ganancia_corte(yo, 4500, 1_100_000.0, 27_500.0)
    banda = banda_media(yo, 1_100_000.0, 27_500.0)
    techo, en_techo = meseta(yo, 1_100_000.0, 27_500.0)

    return {
        "envios": sends_pub,
        "b2_pub": hits_pub,
        "gan_pub_M": round(gan_pub / 1e6, 2),
        "b2_4500": h4500,
        "gan_4500_M": round(g4500 / 1e6, 2),
        "banda_M": round(banda / 1e6, 2),
        "techo_M": round(techo / 1e6, 2),
        "en_techo": int(en_techo),
        "auc": round(auc_binario(y_bool, score), 4),
    }


ESCENARIOS = [
    ("01_fijo_sin_detector", dict(calidad_activa=False, reentrenar=False, peso_baja2=1.0, puente_rotas=False, politica="porcentaje_fijo", selector_campeon="siempre_reentrenado")),
    ("02_fijo_con_detector", dict(calidad_activa=True, reentrenar=False, peso_baja2=1.0, puente_rotas=False, politica="porcentaje_fijo", selector_campeon="siempre_reentrenado")),
    ("03_reentrenado_base", dict(calidad_activa=True, reentrenar=True, peso_baja2=1.0, puente_rotas=False, politica="porcentaje_fijo", selector_campeon="histeresis")),
    ("04_reentrenado_peso3", dict(calidad_activa=True, reentrenar=True, peso_baja2=3.0, puente_rotas=False, politica="porcentaje_fijo", selector_campeon="histeresis")),
    ("05_reentrenado_puente", dict(calidad_activa=True, reentrenar=True, peso_baja2=1.0, puente_rotas=True, politica="porcentaje_fijo", selector_campeon="histeresis")),
    ("06_reentrenado_baja1", dict(calidad_activa=True, reentrenar=True, peso_baja2=1.0, puente_rotas=False, politica="baja1_adelantada", selector_campeon="histeresis")),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--trabajo", default="runs/ablacion_v2_banco_2019")
    ap.add_argument("--semillas", type=int, default=3)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--solo", nargs="*", help="Nombres de escenarios específicos a correr")
    a = ap.parse_args()

    work = Path(a.trabajo).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # 1. Exportar CSV crudos 201908-201910 sin clase y construir y_true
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
    con.close()

    y_true = {}
    for m, m1, m2 in ((201908, 201909, 201910), (201909, 201910, 201911), (201910, 201911, 201912)):
        a0, a1, a2 = ids_by_m[m], ids_by_m[m1], ids_by_m[m2]
        y_true[m] = dict(zip(a0, np.isin(a0, a1) & ~np.isin(a0, a2)))

    elegidos = [(n, ov) for n, ov in ESCENARIOS if not a.solo or n in a.solo]
    filas = []

    for nombre, overrides in elegidos:
        print(f"\n================ {nombre} ================", flush=True)
        cfg = {**DEFAULT_CONFIG, "semillas": a.semillas, "hilos": a.hilos, **overrides}
        cfg_path = work / f"cfg_{nombre}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        inst_dir = work / f"inst_{nombre}"

        subprocess.run(
            [
                sys.executable,
                str(RAIZ / "preparar_v2.py"),
                "--parquet",
                a.parquet,
                "--instancia",
                str(inst_dir),
                "--config",
                str(cfg_path),
                "--hasta",
                "201907",
                "--recalcular-listas",
            ],
            check=True,
        )
        inst = InstanciaV2(inst_dir)
        for m in (201908, 201909, 201910):
            shutil.copy(csv_dir / f"{m}.csv", inst_dir / "input" / f"{m}.csv")
            t0 = time.time()
            fila = procesar_mes_v2(inst, inst_dir / "input" / f"{m}.csv")
            dt = time.time() - t0
            out_df = pd.read_csv(inst_dir / "output" / f"churn_{m}.csv").sort_values("numero_de_cliente")
            ids = out_df["numero_de_cliente"].to_numpy(dtype=np.int64)
            y_bool = np.array([y_true[m][i] for i in ids], dtype=bool)
            ev = evaluar_prediccion(y_bool, out_df["probabilidad"].to_numpy(), out_df["enviar"].to_numpy())
            ev.update(
                escenario=nombre,
                mes=m,
                p0_pct=round(100.0 * inst.est["p0"], 2),
                anuladas=fila["variables_anuladas"],
                campeon=fila["campeon"],
                seg=round(dt, 1),
            )
            filas.append(ev)

    df = pd.DataFrame(filas)
    df.to_csv(work / "ablacion_por_mes.csv", index=False)

    resumen = (
        df.groupby("escenario", as_index=False)
        .agg(
            p0_pct=("p0_pct", "first"),
            pub_total_M=("gan_pub_M", "sum"),
            pub_media_M=("gan_pub_M", "mean"),
            c4500_total_M=("gan_4500_M", "sum"),
            c4500_media_M=("gan_4500_M", "mean"),
            banda_media_M=("banda_M", "mean"),
            auc_medio=("auc", "mean"),
            seg_medio=("seg", "mean"),
        )
        .round(2)
    )
    resumen.to_csv(work / "ablacion_resumen.csv", index=False)

    print("\n=== RESUMEN SIN FUGA (201908–201910, listas y p0 calculados solo con <= 201907) ===")
    print(resumen.to_string(index=False))
    print("\n=== DETALLE POR MES ===")
    print(df[["escenario", "mes", "anuladas", "envios", "gan_pub_M", "gan_4500_M", "banda_M", "auc", "seg"]].to_string(index=False))
    print(f"\nArchivos guardados en: {work}")


if __name__ == "__main__":
    main()
