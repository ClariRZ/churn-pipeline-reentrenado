#!/usr/bin/env python3
"""Prepara una instancia nueva con la historia de 2019. Se corre una sola vez.

Lee el parquet histórico mes por mes hasta 201912, construye las variables, entrena el modelo
fijo y calcula el porcentaje inicial de envíos con tres cortes de 2019. No usa meses posteriores.
"""
import argparse, json, shutil, time, warnings
from pathlib import Path
import numpy as np, duckdb
import motor
from motor import ID, MES, Instancia, mes_mas, meseta, ordenar, guardar_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True); ap.add_argument("--instancia", required=True)
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json"))); ap.add_argument("--listas", default=str(Path(__file__).with_name("listas_2019.json")))
    ap.add_argument("--hasta", type=int, default=201912); ap.add_argument("--p0", type=float, default=None, help="porcentaje inicial ya conocido; evita los tres cortes")
    a = ap.parse_args(); t0 = time.time(); d = Path(a.instancia)
    if d.exists() and any(d.iterdir()): raise SystemExit(f"La carpeta {d} ya existe y no está vacía. Usar una carpeta nueva.")
    for s in ("meses", "modelos", "input", "output"): (d / s).mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(a.config)); L = json.load(open(a.listas)); shutil.copy(a.config, d / "config.json")
    con = duckdb.connect(); pq = a.parquet
    cols = [x[0] for x in con.execute("select * from read_parquet(?) limit 0", [pq]).description]
    orig = [c for c in cols if c not in (ID, MES, "clase_ternaria") and not c.startswith("__")]
    meses = [r[0] for r in con.execute(f"select distinct {MES} from read_parquet(?) where {MES} <= ? order by 1", [pq, a.hasta]).fetchall()]
    q = ", ".join(f'bool_and(try_cast("{c}" as double) in (0, 1) or "{c}" is null) and count("{c}") > 0' for c in orig)
    binarias = [c for c, b in zip(orig, con.execute(f"select {q} from read_parquet(?) where {MES} <= ?", [pq, a.hasta]).fetchone()) if b]
    fuera = [v for v in L["inestables_2019"] if v in orig]
    con_hist = [v for v in L["senal_2019"] if v in orig and v not in fuera] + motor.H_NEGOCIO
    guardar_json(d / "esquema.json", {"originales": orig, "binarias": binarias, "fuera": fuera, "con_historia": con_hist})
    guardar_json(d / "estado.json", {"procesados": [], "p0": a.p0 or 0.0, "pct_opt": {}, "gan_real": {}, "envios": {}, "historia_hasta": a.hasta})
    inst = Instancia(d); print(f"{len(orig)} variables originales, {len(binarias)} binarias, {inst.F} variables del modelo; meses {meses[0]}-{meses[-1]}", flush=True)
    sel = ", ".join([f'"{ID}"'] + [f'try_cast("{c}" as float) as "{c}"' for c in orig])
    for m in meses:
        t = con.execute(f"select {sel} from read_parquet(?) where {MES} = ? order by {ID}", [pq, m]).fetchnumpy()
        ids = np.asarray(t[ID]).astype(np.int64)
        X = np.column_stack([np.ma.filled(np.ma.asarray(t[c], dtype=np.float32), np.nan) for c in orig]).astype(np.float32); X[~np.isfinite(X)] = np.nan
        blk, pct, perf, alertas, _ = inst.construir_mes(X, ids, m); inst.guardar_mes(m, ids, pct, blk, perf); inst.est["procesados"].append(m)
        motor.agregar_csv(d / "alertas_calidad.csv", alertas); inst.cerrar_clase(m)
        print(f"  {m}: {len(ids)} clientes, {sum(x['anulada'] for x in alertas)} variables anuladas", flush=True)
    guardar_json(d / "estado.json", inst.est)
    con_clase = [m for m in meses if (inst.carpeta_mes(m) / "y1.npy").exists()]
    tf = [m for m in con_clase if cfg["fijo_desde"] <= m <= cfg["fijo_hasta"]]
    fijo = inst.entrenar(tf); inst.guardar_modelos(fijo, "fijo"); print(f"modelo fijo {tf[0]}-{tf[-1]}: {fijo['filas']} filas, {fijo['seg']:.0f} s", flush=True)
    imp = np.mean([b.feature_importance(importance_type="gain") for b in fijo["modelos"]], axis=0)
    motor.agregar_csv(d / "importancia_modelo_fijo.csv", [{"variable": v, "importancia_gain": float(g)} for v, g in sorted(zip(inst.feats, imp), key=lambda x: -x[1])])
    if a.p0 is None:
        cortes = []
        for k in (2, 1, 0):                       # valida en los tres últimos meses con clase, con hueco de dos meses
            val = con_clase[-1 - k]; tr = [m for m in con_clase if m <= mes_mas(val, -2)]
            mod = inst.entrenar(tr); sc = inst.puntuar(mod, inst.cargar(val, "blk")); yo = inst.cargar(val, "y2")[ordenar(sc, inst.cargar(val, "ids"))]
            g, n = meseta(yo, cfg["premio"], cfg["costo"]); cortes.append({"entrena_hasta": tr[-1], "valida": val, "envios_optimos": n, "pct": n / len(yo), "ganancia_techo": g})
            print(f"  corte {cortes[-1]}", flush=True)
        motor.agregar_csv(d / "cortes_2019.csv", cortes); inst.est["p0"] = float(np.median([x["pct"] for x in cortes]))
    guardar_json(d / "estado.json", inst.est)
    print(f"LISTA. Porcentaje inicial {100 * inst.est['p0']:.2f} %. Próximo mes esperado: {inst.siguiente()}. {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); main()
