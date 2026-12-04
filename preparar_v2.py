#!/usr/bin/env python3
"""Prepara una instancia v2 con historia hasta `--hasta` (sin fuga temporal).

Uso producción (historia completa 2019):
  python preparar_v2.py --parquet /ruta/competencia_02_crudo.parquet --instancia /ruta/instancia_v2

Uso banco 2019 sin fuga (recalcula listas y p0 solo con datos <= 201907):
  python preparar_v2.py --parquet /ruta/competencia_02_crudo.parquet --instancia runs/inst_b19 --hasta 201907 --recalcular-listas
"""

import argparse
import json
import shutil
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np

from pipeline_v2.constantes import DEFAULT_CONFIG, H_NEGOCIO, ID, MES
from pipeline_v2.orquestador import InstanciaV2
from pipeline_v2.seleccion import seleccionar_listas_sin_fuga
from pipeline_v2.util import agregar_csv, guardar_json, mes_mas, meseta, ordenar


def _cargar_meses_parquet(pq: str, orig: list[str], hasta: int):
    con = duckdb.connect()
    meses = [
        int(r[0])
        for r in con.execute(
            f"SELECT DISTINCT {MES} FROM read_parquet(?) WHERE {MES} <= ? ORDER BY 1",
            [pq, hasta],
        ).fetchall()
    ]
    q_bin = ", ".join(
        f'bool_and(try_cast("{c}" AS DOUBLE) IN (0, 1) OR "{c}" IS NULL) AND count("{c}") > 0'
        for c in orig
    )
    bin_flags = con.execute(f"SELECT {q_bin} FROM read_parquet(?) WHERE {MES} <= ?", [pq, hasta]).fetchone()
    binarias = [c for c, es_bin in zip(orig, bin_flags) if es_bin]

    sel = ", ".join([f'"{ID}"'] + [f'try_cast("{c}" AS FLOAT) AS "{c}"' for c in orig])
    datos = {}
    for m in meses:
        t = con.execute(
            f"SELECT {sel} FROM read_parquet(?) WHERE {MES} = ? ORDER BY {ID}",
            [pq, m],
        ).fetchnumpy()
        ids = np.asarray(t[ID]).astype(np.int64)
        X = np.column_stack([np.ma.filled(np.ma.asarray(t[c], dtype=np.float32), np.nan) for c in orig]).astype(np.float32)
        X[~np.isfinite(X)] = np.nan
        datos[m] = (ids, X)
    con.close()
    return meses, binarias, datos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", required=True, help="Ruta a competencia_02_crudo.parquet")
    ap.add_argument("--instancia", required=True, help="Carpeta nueva para la instancia")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config_v2.json")))
    ap.add_argument("--listas", default=str(Path(__file__).with_name("listas_2019.json")))
    ap.add_argument("--hasta", type=int, default=201912, help="Último mes de historia inicial")
    ap.add_argument("--recalcular-listas", action="store_true", help="Recalcula listas estrictamente con meses <= hasta (sin fuga)")
    ap.add_argument("--p0", type=float, default=None, help="Porcentaje inicial opcional (omite cortes internos)")
    a = ap.parse_args()

    t0 = time.time()
    d = Path(a.instancia)
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f"La carpeta {d} ya existe y no está vacía. Usar una carpeta nueva.")

    for sub in ("meses", "modelos", "input", "output"):
        (d / sub).mkdir(parents=True, exist_ok=True)

    cfg = {**DEFAULT_CONFIG, **json.loads(Path(a.config).read_text(encoding="utf-8"))}
    guardar_json(d / "config.json", cfg)

    con = duckdb.connect()
    cols = [x[0] for x in con.execute("SELECT * FROM read_parquet(?) LIMIT 0", [a.parquet]).description]
    con.close()
    orig = [c for c in cols if c not in (ID, MES, "clase_ternaria") and not c.startswith("__")]

    meses, binarias, datos = _cargar_meses_parquet(a.parquet, orig, a.hasta)

    # Si se pide --recalcular-listas, hacemos una pasada previa de calidad y cierre de clases <= hasta (cero fuga)
    if a.recalcular_listas:
        from pipeline_v2.calidad import evaluar_calidad

        perf_tmp = {"meses": [], "pz": [], "pc": [], "pm": [], "pu": [], "ok": []}
        rotas_tmp = {}
        for m in meses:
            ids_m, Xm = datos[m]
            _, rota, perf_m, _ = evaluar_calidad(Xm, m, orig, perf_tmp, activo=bool(cfg["calidad_activa"]))
            rotas_tmp[m] = rota
            perf_tmp["meses"].append(m)
            for k in ("pz", "pc", "pm", "pu", "ok"):
                perf_tmp[k].append(perf_m[k])

        y2_tmp = {}
        meses_set = set(meses)
        for m in meses:
            m1, m2 = mes_mas(m, 1), mes_mas(m, 2)
            if m1 in meses_set and m2 in meses_set:
                a0, a1, a2 = datos[m][0], datos[m1][0], datos[m2][0]
                y2_tmp[m] = np.isin(a0, a1) & ~np.isin(a0, a2)

        meses_clase = sorted(y2_tmp)
        sel_res = seleccionar_listas_sin_fuga(
            meses_con_clase=meses_clase,
            originales=orig,
            cargar_raw_fn=lambda mm: datos[mm][1],
            cargar_y2_fn=lambda mm: y2_tmp[mm],
            cargar_rota_fn=lambda mm: rotas_tmp[mm],
        )
        guardar_json(d / "listas_calculadas.json", sel_res)
        fuera = sel_res["inestables"]
        con_hist = [v for v in sel_res["senal"] if v not in fuera] + H_NEGOCIO
        print(f"Listas recalculadas SIN FUGA con {meses_clase}: {len(sel_res['senal'])} señal, {len(fuera)} inestables", flush=True)
    else:
        L = json.loads(Path(a.listas).read_text(encoding="utf-8"))
        fuera = [v for v in L["inestables_2019"] if v in orig]
        con_hist = [v for v in L["senal_2019"] if v in orig and v not in fuera] + H_NEGOCIO

    guardar_json(
        d / "esquema.json",
        {"originales": orig, "binarias": binarias, "fuera": fuera, "con_historia": con_hist},
    )
    guardar_json(
        d / "estado.json",
        {
            "procesados": [],
            "p0": a.p0 or 0.0,
            "pct_opt": {},
            "gan_real": {},
            "banda_real": {},
            "tasa_baja1": {},
            "envios": {},
            "historia_hasta": a.hasta,
        },
    )

    inst = InstanciaV2(d)
    print(f"{len(orig)} originales, {len(binarias)} binarias, {inst.F} variables v2; historia {meses[0]}-{meses[-1]}", flush=True)

    for m in meses:
        ids_m, Xm = datos[m]
        blk, pct, perf_mes, ancla, alertas, _ = inst.construir_mes(Xm, ids_m, m)
        inst.guardar_mes(m, ids_m, pct, blk, perf_mes, ancla, rota=~perf_mes["ok"])
        inst.est["procesados"].append(m)
        agregar_csv(d / "alertas_calidad.csv", alertas, m)
        inst.actualizar_clases(m)
        print(f"  {m}: {len(ids_m)} clientes, {sum(1 for x in alertas if x['anulada'])} anuladas", flush=True)

    guardar_json(d / "estado.json", inst.est)

    con_clase = [m for m in meses if (inst.carpeta_mes(m) / "y1.npy").exists()]
    tf = [m for m in con_clase if cfg["fijo_desde"] <= m <= cfg["fijo_hasta"]]
    if not tf:
        tf = con_clase
    fijo = inst.entrenar(tf)
    inst.guardar_modelos(fijo, "fijo")
    print(f"Modelo fijo {tf[0]}-{tf[-1]}: {fijo['filas']} filas, {fijo['seg']:.1f} s ({len(fijo['modelos'])} semillas)", flush=True)

    imp = np.mean([b.feature_importance(importance_type="gain") for b in fijo["modelos"]], axis=0)
    agregar_csv(
        d / "importancia_modelo_fijo.csv",
        [{"variable": v, "importancia_gain": float(g)} for v, g in sorted(zip(inst.feats, imp), key=lambda x: -x[1])],
    )

    if a.p0 is None:
        cortes = []
        # Valida únicamente sobre meses con clase dentro de `<= hasta` (respetando hueco t-2)
        candidatos_val = [v for v in con_clase if any(tr <= mes_mas(v, -2) for tr in con_clase)][-3:]
        for val in candidatos_val:
            tr = [m for m in con_clase if m <= mes_mas(val, -2)]
            mod = inst.entrenar(tr, semillas=1)
            sc = inst.puntuar(mod, inst.cargar(val, "blk"))
            yo = inst.cargar(val, "y2").astype(bool)[ordenar(sc, inst.cargar(val, "ids"))]
            g, n = meseta(yo, cfg["premio"], cfg["costo"])
            cortes.append({"entrena_hasta": tr[-1], "valida": val, "envios_optimos": n, "pct": n / len(yo), "ganancia_techo": g})
            print(f"  corte p0 {val}: opt={n} ({100*n/len(yo):.2f}%), techo={g/1e6:.1f} M", flush=True)
        if cortes:
            agregar_csv(d / "cortes_p0.csv", cortes)
            inst.est["p0"] = float(np.median([x["pct"] for x in cortes]))
        else:
            inst.est["p0"] = 0.0325
    else:
        inst.est["p0"] = float(a.p0)

    guardar_json(d / "estado.json", inst.est)
    print(
        f"LISTA v2. p0={100 * inst.est['p0']:.2f} %. Próximo mes: {inst.siguiente()}. Total: {time.time() - t0:.1f} s",
        flush=True,
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
