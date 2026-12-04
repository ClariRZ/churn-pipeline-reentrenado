"""Motor del pipeline reentrenado: etapas, estado en disco, entrenamiento, evaluación y reporte.

Un mes se procesa una sola vez y en orden. Todo lo que se decide para el mes m usa solo el mes m
y los anteriores. El estado vive en la carpeta de la instancia, fuera del repositorio.
"""
import html, json, os, re, shutil, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
import lightgbm as lgb

ID, MES = "numero_de_cliente", "foto_mes"
NEG = {
 "tc_saldo_total": ("suma", ["Visa_msaldototal", "Master_msaldototal"]),
 "tc_limite_total": ("suma", ["Visa_mlimitecompra", "Master_mlimitecompra"]),
 "tc_consumo_total": ("suma", ["Visa_mconsumototal", "Master_mconsumototal"]),
 "tc_pagominimo_total": ("suma", ["Visa_mpagominimo", "Master_mpagominimo"]),
 "tc_delinquency_max": ("max", ["Visa_delinquency", "Master_delinquency"]),
 "tc_status_max": ("max", ["Visa_status", "Master_status"]),
 "payroll_total": ("suma", ["mpayroll", "mpayroll2"]),
 "prestamos_total": ("suma", ["mprestamos_personales", "mprestamos_prendarios", "mprestamos_hipotecarios"]),
 "inversion_total": ("suma", ["mplazo_fijo_pesos", "mplazo_fijo_dolares", "minversion1_pesos", "minversion1_dolares", "minversion2"]),
 "seguros_total": ("suma", ["cseguro_vida", "cseguro_auto", "cseguro_vivienda", "cseguro_accidentes_personales"]),
 "trx_canales": ("suma", ["chomebanking_transacciones", "cmobile_app_trx", "ccajas_transacciones", "catm_trx", "catm_trx_other", "ctarjeta_debito_transacciones"]),
}
RATIOS = {
 "tc_uso_limite": ("tc_saldo_total", "tc_limite_total", False),
 "tc_consumo_limite": ("tc_consumo_total", "tc_limite_total", False),
 "tc_pagominimo_saldo": ("tc_pagominimo_total", "tc_saldo_total", False),
 "saldo_sobre_payroll": ("mcuentas_saldo", "payroll_total", False),
 "comisiones_sobre_saldo": ("mcomisiones", "mcuentas_saldo", True),
}
H_NEGOCIO = ["tc_saldo_total", "tc_consumo_total", "payroll_total", "trx_canales", "saldo_sobre_payroll"]
SUF = ["_lag1", "_lag2", "_d1", "_d2", "_avg6", "_min6", "_max6", "_slope6"]
ESTR = ["lgbm_reentrenado", "lgbm_fijo"]
PASO = 250


class ErrorEntrada(Exception):
    """El archivo recibido no se puede procesar. No se toca el estado."""


def mes_mas(m, k):
    c = (m // 100) * 12 + (m % 100 - 1) + k
    return (c // 12) * 100 + c % 12 + 1


def percentil_signo(v):
    out = np.full(v.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(v); out[ok & (v == 0)] = 0.0
    pos = ok & (v > 0); k = int(pos.sum())
    if k: out[pos] = rankdata(v[pos], method="average") / k
    neg = ok & (v < 0); k = int(neg.sum())
    if k: out[neg] = -rankdata(-v[neg], method="average") / k
    return out


def meseta(y_ord, premio, costo, ventana=1000):
    g = np.cumsum(np.where(y_ord, premio - costo, -costo).astype(np.float64))
    if len(g) < ventana: return float(g.max()), int(g.argmax()) + 1
    c = np.cumsum(np.r_[0.0, g]); s = (c[ventana:] - c[:-ventana]) / ventana
    i = int(s.argmax()); return float(s[i]), i + ventana // 2


def auc(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ordenar(score, ids): return np.lexsort((ids, -score))


class Tope:
    def __init__(self, limite): self.limite = limite
    def __call__(self, env):
        if time.time() > self.limite:
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list or [])


def guardar_json(ruta, obj):
    tmp = Path(str(ruta) + ".tmp"); tmp.write_text(json.dumps(obj, indent=1, default=str)); os.replace(tmp, ruta)


class Instancia:
    def __init__(self, carpeta):
        self.dir = Path(carpeta); self.meses = self.dir / "meses"; self.modelos = self.dir / "modelos"
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.esq = json.loads((self.dir / "esquema.json").read_text())
        self.est = json.loads((self.dir / "estado.json").read_text())
        self.orig = self.esq["originales"]; self.nombres = self.orig + list(NEG) + list(RATIOS)
        self.col = {c: i for i, c in enumerate(self.nombres)}; self.p0n, self.p = len(self.orig), len(self.nombres)
        self.binaria = np.zeros(self.p, bool); self.binaria[[self.col[c] for c in self.esq["binarias"]]] = True
        fuera = set(self.esq["fuera"]); self.H = self.esq["con_historia"]
        self.bnom = [v for v in self.nombres if v not in fuera]; self.bcols = [self.col[v] for v in self.bnom]; self.hcols = [self.col[v] for v in self.H]
        self.feats = self.bnom + [v + s for s in SUF for v in self.H]; self.F, self.nb, self.nh = len(self.feats), len(self.bnom), len(self.H)
        pf = self.dir / "perfiles.npz"
        if pf.exists():
            z = np.load(pf); self.perf = {"meses": z["meses"].tolist(), "pz": list(z["pz"]), "pc": list(z["pc"]), "pm": list(z["pm"])}
        else: self.perf = {"meses": [], "pz": [], "pc": [], "pm": []}
        ok = [i for i, mm in enumerate(self.perf["meses"]) if mm in self.est["procesados"]]      # descarta restos de un mes no confirmado
        self.perf = {k: [v[i] for i in ok] for k, v in self.perf.items()}
        self.hilos = self.cfg["hilos"] or os.cpu_count() or 1

    # ---------------- estado
    def procesados(self): return self.est["procesados"]
    def siguiente(self): return mes_mas(self.est["procesados"][-1], 1)
    def carpeta_mes(self, m): return self.meses / str(m)
    def tiene(self, m): return m in self.est["procesados"]
    def cargar(self, m, que, mmap=False): return np.load(self.carpeta_mes(m) / f"{que}.npy", mmap_mode="r" if mmap else None)

    def limpiar_restos(self):
        for d in self.meses.glob("*"):
            if d.name.endswith(".tmp") or (d.is_dir() and d.name.isdigit() and int(d.name) not in self.est["procesados"]): shutil.rmtree(d, ignore_errors=True)
        for f in list((self.dir / "output").glob("*.tmp")) + list(self.modelos.glob("*.tmp")): f.unlink()

    # ---------------- etapas 2 a 4
    def etapa_calidad(self, Xm, m, activo=True):
        fin = np.isfinite(Xm); nz = fin & (Xm != 0); z = 1.0 - nz.mean(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mn, mx = np.nanmin(Xm, axis=0), np.nanmax(Xm, axis=0); md = np.nanmedian(np.where(nz, Xm, np.nan), axis=0)
        cst = ~(mx > mn); rota = np.zeros(Xm.shape[1], bool); alertas = []
        prev = [i for i, mm in enumerate(self.perf["meses"]) if mm < m][-6:]
        if len(prev) >= 2:
            rz = np.median(np.array([self.perf["pz"][i] for i in prev]), axis=0)
            rc = np.median(np.array([self.perf["pc"][i] for i in prev]).astype(float), axis=0) >= 0.5
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); rm = np.nanmedian(np.array([self.perf["pm"][i] for i in prev]), axis=0)
            muerta = (z >= 0.999) & (rz < 0.99); const = cst & ~rc & ~muerta; parcial = (z - rz > 0.30) & ~muerta & ~const
            with np.errstate(divide="ignore", invalid="ignore"): esc = np.abs(md) / np.abs(rm)
            escala = np.isfinite(esc) & ((esc > 3) | (esc < 1 / 3)) & ~(muerta | const | parcial)
            rota = muerta | const | parcial
            for regla, msk, anula in (("muerta", muerta, True), ("constante", const, True), ("parcial", parcial, True), ("escala", escala, False)):
                for j in np.flatnonzero(msk):
                    alertas.append({"foto_mes": m, "variable": self.orig[j], "regla": regla, "anulada": bool(anula and activo),
                                    "ceros_o_na": round(float(z[j]), 4), "referencia": round(float(rz[j]), 4)})
        if activo: Xm[:, rota] = np.nan
        else: rota[:] = False
        return Xm, rota, (z, cst, md), alertas

    def etapa_transformar(self, Xm, rota):
        nm = len(Xm); Z = np.full((nm, self.p), np.nan, dtype=np.float32); Z[:, :self.p0n] = Xm; rt = np.zeros(self.p, bool); rt[:self.p0n] = rota
        col = self.col
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for nom, (op, comp) in NEG.items():
                cs = [col[c] for c in comp]; B = Z[:, cs]
                v = np.nansum(B, axis=1) if op == "suma" else np.nanmax(B, axis=1)
                v = np.where(np.isfinite(B).any(axis=1), v, np.nan)
                if rt[cs].any(): v[:] = np.nan; rt[col[nom]] = True
                Z[:, col[nom]] = v
        for nom, (num, den, absd) in RATIOS.items():
            d = np.abs(Z[:, col[den]]) if absd else Z[:, col[den]]
            with np.errstate(divide="ignore", invalid="ignore"): v = Z[:, col[num]] / d
            v[~np.isfinite(v)] = np.nan; Z[:, col[nom]] = v
        for j in np.flatnonzero(~self.binaria): Z[:, j] = percentil_signo(Z[:, j])
        return Z

    def etapa_historia(self, Z, ids_m, m):
        nh, nb = self.nh, self.nb
        cur = Z[:, self.hcols]; W = np.full((6, len(Z), nh), np.nan, dtype=np.float32); W[0] = cur
        for k in range(1, 6):
            mk = mes_mas(m, -k)
            if not self.tiene(mk): continue
            prev = self.cargar(mk, "ids"); pos = np.searchsorted(prev, ids_m); pos[pos >= len(prev)] = 0; ok = prev[pos] == ids_m
            W[k][ok] = self.cargar(mk, "pct", mmap=True)[pos[ok]]
        blk = np.empty((len(Z), self.F), dtype=np.float32); blk[:, :nb] = Z[:, self.bcols]
        fin = np.isfinite(W); nobs = fin.sum(axis=0); W0 = np.where(fin, W, 0.0); tk = -np.arange(6, dtype=np.float32)[:, None, None]
        sx = W0.sum(axis=0); st = (fin * tk).sum(axis=0); stx = (W0 * tk).sum(axis=0); stt = (fin * tk * tk).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            avg = np.where(nobs > 0, sx / nobs, np.nan); den = nobs * stt - st * st
            slope = np.where((nobs >= 3) & (den > 0), (nobs * stx - st * sx) / den, np.nan)
        mn = np.where(nobs > 0, np.where(fin, W, np.inf).min(axis=0), np.nan); mx = np.where(nobs > 0, np.where(fin, W, -np.inf).max(axis=0), np.nan)
        for q, arr in enumerate((W[1], W[2], cur - W[1], cur - W[2], avg, mn, mx, slope)): blk[:, nb + q * nh: nb + (q + 1) * nh] = arr
        return blk

    def construir_mes(self, Xm, ids_m, m, calidad=True):
        """Etapas 2 a 4 sobre la matriz original del mes, ordenada por cliente."""
        tm = {}; r = time.time()
        Xm, rota, perf, alertas = self.etapa_calidad(Xm, m, calidad); tm["calidad"] = time.time() - r; r = time.time()
        Z = self.etapa_transformar(Xm, rota); tm["transformar"] = time.time() - r; r = time.time()
        blk = self.etapa_historia(Z, ids_m, m); tm["historia"] = time.time() - r
        return blk, Z[:, self.hcols], perf, alertas, tm

    def guardar_mes(self, m, ids_m, pct, blk, perf, extra=None):
        d = self.meses / f"{m}.tmp"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        np.save(d / "ids.npy", ids_m); np.save(d / "pct.npy", pct); np.save(d / "blk.npy", blk)
        for k, v in (extra or {}).items(): np.save(d / f"{k}.npy", v)
        os.replace(d, self.carpeta_mes(m))
        self.perf["meses"].append(m); self.perf["pz"].append(perf[0]); self.perf["pc"].append(perf[1]); self.perf["pm"].append(perf[2])
        np.savez(self.dir / "perfiles.tmp.npz", meses=np.array(self.perf["meses"]), pz=np.array(self.perf["pz"]), pc=np.array(self.perf["pc"]), pm=np.array(self.perf["pm"]))
        os.replace(self.dir / "perfiles.tmp.npz", self.dir / "perfiles.npz")

    # ---------------- clase y modelos
    def cerrar_clase(self, m):
        """Con el mes m ya guardado se conoce la clase de m-2."""
        m2, m1 = mes_mas(m, -2), mes_mas(m, -1)
        if not (self.tiene(m2) and self.tiene(m1)): return None
        a0, a1, a2 = self.cargar(m2, "ids"), self.cargar(m1, "ids"), self.cargar(m, "ids")
        e1, e2 = np.isin(a0, a1), np.isin(a0, a2)
        np.save(self.carpeta_mes(m2) / "y1.npy", ~(e1 & e2)); np.save(self.carpeta_mes(m2) / "y2.npy", e1 & ~e2)
        return m2

    def muestra(self, meses, semilla):
        rng = np.random.default_rng(semilla); Xs, ys = [], []
        for mm in meses:
            y = self.cargar(mm, "y1"); sel = np.flatnonzero(y | (rng.random(len(y)) < self.cfg["fraccion_continua"]))
            Xs.append(self.cargar(mm, "blk", mmap=True)[sel]); ys.append(y[sel])
        return np.concatenate(Xs), np.concatenate(ys)

    def entrenar(self, meses, limite=None, semillas=None):
        c = self.cfg; ini = time.time(); ms, arb = [], []; ns = semillas or c["semillas"]
        par = {"objective": "binary", "learning_rate": c["tasa_aprendizaje"], "num_leaves": c["hojas"], "min_data_in_leaf": c["min_por_hoja"],
               "feature_fraction": c["fraccion_variables"], "lambda_l2": c["lambda_l2"], "max_bin": c["max_bin"], "num_threads": self.hilos, "verbose": -1}
        filas = 0
        for s in range(ns):
            if limite is not None and time.time() > limite: break
            Xtr, ytr = self.muestra(meses, 1000 + s); filas = len(ytr)
            cb = [Tope(ini + (limite - ini) * (s + 1) / ns)] if limite is not None else None
            b = lgb.train({**par, "seed": s}, lgb.Dataset(Xtr, label=ytr.astype(np.float32)), num_boost_round=c["arboles"], callbacks=cb)
            k = b.num_trees(); arb.append(k)
            if k >= c["arboles_minimos"]: ms.append(b)
        if not ms: return None
        return {"modelos": ms, "arboles": arb, "seg": time.time() - ini, "filas": filas, "desde": meses[0], "hasta": meses[-1]}

    def guardar_modelos(self, mod, prefijo):
        self.modelos.mkdir(exist_ok=True)
        for f in self.modelos.glob(f"{prefijo}_*.txt"): f.unlink()
        for s, b in enumerate(mod["modelos"]): b.save_model(str(self.modelos / f"{prefijo}_{s}.txt"))
        guardar_json(self.modelos / f"{prefijo}.json", {k: v for k, v in mod.items() if k != "modelos"})

    def cargar_modelos(self, prefijo):
        fs = sorted(self.modelos.glob(f"{prefijo}_*.txt"))
        if not fs: return None
        meta = json.loads((self.modelos / f"{prefijo}.json").read_text())
        return {**meta, "modelos": [lgb.Booster(model_file=str(f)) for f in fs]}

    def puntuar(self, mod, M): return np.mean([b.predict(M, num_threads=self.hilos) for b in mod["modelos"]], axis=0)

    # ---------------- evaluación de un mes cuya clase ya se conoce
    def evaluar(self, m):
        c = self.cfg; d = self.carpeta_mes(m); filas, curvas = [], []
        if not (d / "y2.npy").exists() or str(m) not in self.est["envios"]: return filas, curvas
        y = self.cargar(m, "y2"); ids_m = self.cargar(m, "ids")
        for e in ESTR:
            f = d / f"score_{e}.npy"
            if not f.exists(): continue
            sc = np.load(f); yo = y[ordenar(sc, ids_m)]; cum = np.cumsum(yo); gm, nm_ = meseta(yo, c["premio"], c["costo"])
            N = int(self.est["envios"][str(m)][e]); hN = int(cum[N - 1]); K = min(c["k_fijo"], len(cum)); hK = int(cum[K - 1])
            self.est["pct_opt"].setdefault(e, {})[str(m)] = nm_ / len(y); self.est["gan_real"].setdefault(e, {})[str(m)] = c["premio"] * hN - c["costo"] * N
            filas.append({"foto_mes": m, "estrategia": e, "clientes": len(y), "baja2": int(y.sum()), "auc": round(auc(y, sc), 4), "envios": N, "aciertos": hN,
                          "ganancia": c["premio"] * hN - c["costo"] * N, f"aciertos_{c['k_fijo']}": hK, f"ganancia_{c['k_fijo']}": c["premio"] * hK - c["costo"] * K,
                          "ganancia_techo": round(gm), "envios_techo": nm_})
            for N2 in range(PASO, min(len(cum), 20000) + 1, PASO): curvas.append({"foto_mes": m, "estrategia": e, "envios": N2, "aciertos": int(cum[N2 - 1])})
        return filas, curvas

    def porcentaje(self, estrategia, m):
        """Porcentaje de la base a contactar en el mes m para una estrategia."""
        c = self.cfg
        if c["politica"] == "fija": return None
        conocidos = [self.est["pct_opt"].get(estrategia, {}).get(str(mes_mas(m, -k))) for k in (2, 3, 4)]
        return float(np.median([self.est["p0"]] + [x for x in conocidos if x is not None]))

    def campeon(self, m):
        ms = [str(mes_mas(m, -k)) for k in (2, 3, 4)]; g = self.est["gan_real"]
        con = [x for x in ms if all(x in g.get(e, {}) for e in ESTR)]
        if not con: return ESTR[0], "sin resultados conocidos"
        tot = {e: sum(g[e][x] for x in con) for e in ESTR}
        return max(ESTR, key=lambda e: tot[e]), "ganancia real en " + ", ".join(con[::-1])


# ---------------- lectura de un archivo mensual
def leer_csv(ruta, inst):
    nombre = Path(ruta).name; mm = re.fullmatch(r"(\d{6})\.csv", nombre)
    if not mm: raise ErrorEntrada(f"NOMBRE_INVALIDO: {nombre}. Se espera <yyyymm>.csv")
    m = int(mm.group(1)); avisos = []
    if inst.tiene(m): raise ErrorEntrada(f"MES_YA_PROCESADO: {m}. Cada archivo se procesa una sola vez")
    if m != inst.siguiente(): raise ErrorEntrada(f"EN_ESPERA_DE_MES: llegó {m} y corresponde {inst.siguiente()}")
    try: df = pd.read_csv(ruta, sep=",", low_memory=False)
    except Exception as e: raise ErrorEntrada(f"CSV_ILEGIBLE: {e}")
    for c in (ID, MES):
        if c not in df.columns: raise ErrorEntrada(f"FALTA_COLUMNA_OBLIGATORIA: {c}")
    if len(df) == 0: raise ErrorEntrada("ARCHIVO_VACIO")
    ids = pd.to_numeric(df[ID], errors="coerce")
    if ids.isna().any(): raise ErrorEntrada("CLIENTES_SIN_NUMERO")
    ids = ids.to_numpy().astype(np.int64)
    if len(np.unique(ids)) != len(ids): raise ErrorEntrada("CLIENTES_REPETIDOS")
    fm = pd.to_numeric(df[MES], errors="coerce").to_numpy()
    if not np.all(fm == m): raise ErrorEntrada(f"FOTO_MES_DISTINTO: el archivo se llama {m} y contiene otros meses")
    if "clase_ternaria" in df.columns: avisos.append("el archivo trae clase_ternaria: se ignora")
    faltan = [c for c in inst.orig if c not in df.columns]
    if len(faltan) > 0.2 * inst.p0n: raise ErrorEntrada(f"FALTAN_DEMASIADAS_COLUMNAS: {len(faltan)} de {inst.p0n}")
    if faltan: avisos.append(f"faltan {len(faltan)} columnas, quedan como faltante: {', '.join(faltan[:8])}")
    sobran = [c for c in df.columns if c not in inst.orig and c not in (ID, MES, "clase_ternaria")]
    if sobran: avisos.append(f"{len(sobran)} columnas desconocidas, se ignoran")
    ant = mes_mas(m, -1)
    if inst.tiene(ant):
        n_ant = len(inst.cargar(ant, "ids"))
        if abs(len(ids) / n_ant - 1) > 0.3: avisos.append(f"la cantidad de clientes cambió {100 * (len(ids) / n_ant - 1):+.0f} % respecto del mes anterior")
    X = np.full((len(df), inst.p0n), np.nan, dtype=np.float32)
    for j, c in enumerate(inst.orig):
        if c in df.columns: X[:, j] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
    X[~np.isfinite(X)] = np.nan
    o = np.argsort(ids, kind="stable")
    return m, ids[o], X[o], avisos


# ---------------- proceso de un mes
def procesar(inst, ruta, t_ref=None, registrar=print):
    c = inst.cfg; ahora = time.time(); t_ref = min(t_ref or ahora, ahora); tm = {}; resp = []; inst.limpiar_restos()
    r = time.time(); m, ids_m, Xm, avisos = leer_csv(ruta, inst); tm["entrada"] = time.time() - r
    registrar(f"{m}: entrada correcta, {len(ids_m)} clientes")
    blk, pct, perf, alertas, tb = inst.construir_mes(Xm, ids_m, m); tm.update(tb); del Xm
    n_rotas = sum(a["anulada"] for a in alertas)
    inst.guardar_mes(m, ids_m, pct, blk, perf); inst.est["procesados"].append(m)       # en memoria; se confirma al final
    confirmado = False
    try:
        r = time.time(); m2 = inst.cerrar_clase(m); filas_ev, curvas = inst.evaluar(m2) if m2 else ([], []); tm["clase_y_evaluacion"] = time.time() - r
        # reentrenamiento con el tiempo que queda
        r = time.time(); fijo = inst.cargar_modelos("fijo"); re = None
        hasta = mes_mas(m, -2); meses_tr = [x for x in (mes_mas(hasta, -k) for k in range(c["ventana_meses"] - 1, -1, -1)) if (inst.carpeta_mes(x) / "y1.npy").exists()]
        limite = t_ref + c["limite_seg"] - c["reserva_seg"]
        if limite - time.time() < 60: resp.append("sin tiempo para reentrenar")
        elif len(meses_tr) < 3: resp.append("menos de 3 meses con clase para reentrenar")
        else:
            try:
                re = inst.entrenar(meses_tr, limite)
                if re is None: resp.append("el reentrenamiento no llegó al mínimo de árboles")
                elif min(re["arboles"]) < c["arboles"] or len(re["arboles"]) < c["semillas"]: resp.append(f"reentrenamiento cortado por tiempo: árboles {re['arboles']}")
            except Exception as e:
                re = None; resp.append(f"falló el reentrenamiento: {type(e).__name__}")
        nuevo = re is not None
        if re is None:
            re = inst.cargar_modelos("re")
            if re is not None: resp.append(f"se usa el reentrenado anterior (hasta {re['hasta']})")
            else: re = fijo; resp.append("se usa el modelo fijo en lugar del reentrenado")
        tm["reentrenar"] = time.time() - r; r = time.time()
        sc = {"lgbm_reentrenado": inst.puntuar(re, blk), "lgbm_fijo": inst.puntuar(fijo, blk)}; tm["predecir"] = time.time() - r; r = time.time()
        env, pcts = {}, {}
        for e in ESTR:
            pcts[e] = inst.porcentaje(e, m); env[e] = min(len(blk), c["k_fijo"]) if pcts[e] is None else max(1, int(round(pcts[e] * len(blk))))
        camp, motivo = inst.campeon(m)
        if camp != ESTR[0]: resp.append("campeón: lgbm_fijo")
        o = ordenar(sc[camp], ids_m); enviar = np.zeros(len(blk), np.int8); enviar[o[:env[camp]]] = 1; pos = np.empty(len(blk), np.int64); pos[o] = np.arange(1, len(blk) + 1)
        sal = pd.DataFrame({ID: ids_m, "probabilidad": np.round(sc[camp], 6), "enviar": enviar, "posicion": pos, "estrategia": camp})
        assert len(sal) == len(ids_m) and sal[ID].is_unique and set(np.unique(enviar)) <= {0, 1} and int(enviar.sum()) == env[camp]
        assert np.isfinite(sal["probabilidad"]).all() and sal["probabilidad"].between(0, 1).all()
        (inst.dir / "output").mkdir(exist_ok=True); f_out = inst.dir / "output" / f"churn_{m}.csv"; tmp = Path(str(f_out) + ".tmp")
        sal.to_csv(tmp, index=False); chk = pd.read_csv(tmp); assert len(chk) == len(sal) and list(chk.columns[:3]) == [ID, "probabilidad", "enviar"]
        tm["campana"] = time.time() - r; r = time.time()
        # confirmación: puntajes, modelos, estado, salida y reporte
        for e in ESTR: np.save(inst.carpeta_mes(m) / f"score_{e}.npy", sc[e].astype(np.float32))
        if nuevo: inst.guardar_modelos(re, "re")
        inst.est["envios"][str(m)] = env
        fila = {"foto_mes": m, "clientes": len(blk), "variables_anuladas": n_rotas, "campeon": camp, "motivo_campeon": motivo, "politica": c["politica"],
                "pct_envio": None if pcts[camp] is None else round(100 * pcts[camp], 3), "envios": env[camp], "envios_alternativa": env[[e for e in ESTR if e != camp][0]],
                "arboles": "/".join(map(str, re.get("arboles", []))), "entrena_desde": re["desde"], "entrena_hasta": re["hasta"], "filas_entrenamiento": re["filas"],
                "avisos_entrada": "; ".join(avisos), "respaldos": "; ".join(resp)}
        agregar_csv(inst.dir / "alertas_calidad.csv", alertas, m); agregar_csv(inst.dir / "resultados_maduros.csv", filas_ev, m2); agregar_csv(inst.dir / "curvas.csv", curvas, m2)
        os.replace(tmp, f_out)
        total = time.time() - t_ref
        fila.update({f"seg_{k}": round(v, 1) for k, v in tm.items()}); fila["seg_total"] = round(total, 1); fila["en_plazo"] = "si" if total <= c["limite_seg"] else "NO"
        agregar_csv(inst.dir / "registro_meses.csv", [fila], m); guardar_json(inst.dir / "estado.json", inst.est); confirmado = True
        try: escribir_reporte(inst)
        except Exception as e: registrar(f"{m}: AVISO, el mes quedó procesado pero falló el reporte ({type(e).__name__}: {e}). Ejecutar: operar.py reporte")
        registrar(f"{m}: campeón {camp}, envíos {env[camp]}, anuladas {n_rotas}, total {time.time() - t_ref:.0f} s" + (" | " + "; ".join(resp) if resp else ""))
        return fila
    except Exception:
        if confirmado: raise
        inst.est["procesados"].remove(m); shutil.rmtree(inst.carpeta_mes(m), ignore_errors=True)
        if inst.perf["meses"] and inst.perf["meses"][-1] == m:
            for k in ("meses", "pz", "pc", "pm"): inst.perf[k].pop()
            np.savez(inst.dir / "perfiles.tmp.npz", meses=np.array(inst.perf["meses"]), pz=np.array(inst.perf["pz"]), pc=np.array(inst.perf["pc"]), pm=np.array(inst.perf["pm"]))
            os.replace(inst.dir / "perfiles.tmp.npz", inst.dir / "perfiles.npz")
        raise


def agregar_csv(ruta, filas, mes=None):
    """Agrega filas a un CSV. Si se indica el mes, primero quita las filas de ese mes (reintentos)."""
    if not filas: return
    d = pd.DataFrame(filas)
    if Path(ruta).exists():
        v = pd.read_csv(ruta)
        if mes is not None and "foto_mes" in v.columns: v = v[v.foto_mes != mes]
        d = pd.concat([v, d], ignore_index=True)
    d.to_csv(str(ruta) + ".tmp", index=False); os.replace(str(ruta) + ".tmp", ruta)


# ---------------- reporte acumulativo
def _tabla(df, cols=None):
    if df is None or len(df) == 0: return "<p>Todavía no hay datos.</p>"
    df = df[cols] if cols else df
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape('' if pd.isna(v) else str(v))}</td>" for v in fila) + "</tr>" for fila in df.itertuples(index=False))
    return f"<table><tr>{th}</tr>{tr}</table>"


def _curva_svg(cur, m, premio, costo):
    d = cur[cur.foto_mes == m]
    if len(d) == 0: return ""
    d = d.assign(g=(premio * d.aciertos - costo * d.envios) / 1e6); W, Hh, ml, mb = 720, 260, 60, 30
    xm, lo, hi = d.envios.max(), min(0, d.g.min()), d.g.max() * 1.05 or 1
    X = lambda v: ml + (W - ml - 10) * v / xm; Y = lambda v: 10 + (Hh - mb - 10) * (1 - (v - lo) / (hi - lo))
    col = {"lgbm_reentrenado": "#1f6feb", "lgbm_fijo": "#b35900"}; partes = [f'<line x1="{ml}" y1="{Y(0):.0f}" x2="{W-10}" y2="{Y(0):.0f}" stroke="#999"/>']
    for e, dd in d.groupby("estrategia"):
        pts = " ".join(f"{X(a):.0f},{Y(b):.0f}" for a, b in zip(dd.envios, dd.g)); partes.append(f'<polyline fill="none" stroke="{col.get(e, "#333")}" stroke-width="2" points="{pts}"/>')
    for v in np.linspace(lo, hi, 5): partes.append(f'<text x="5" y="{Y(v)+4:.0f}" font-size="11">{v:.0f} M</text>')
    for v in range(0, int(xm) + 1, 2500): partes.append(f'<text x="{X(v)-12:.0f}" y="{Hh-8}" font-size="11">{v}</text>')
    ley = " · ".join(f'<span style="color:{col[e]}">■ {e}</span>' for e in col)
    return f'<p>Ganancia según cantidad de envíos, {m}. {ley}</p><svg width="{W}" height="{Hh}" role="img" aria-label="Curva de ganancia de {m}">{"".join(partes)}</svg>'


def escribir_reporte(inst):
    c = inst.cfg; lee = lambda n: pd.read_csv(inst.dir / n) if (inst.dir / n).exists() else pd.DataFrame()
    reg, res, cur, ale = lee("registro_meses.csv"), lee("resultados_maduros.csv"), lee("curvas.csv"), lee("alertas_calidad.csv")
    k = c["k_fijo"]; partes = ["<h1>Pipeline reentrenado: reporte acumulativo</h1>",
        f"<p>Último mes procesado: <b>{inst.est['procesados'][-1]}</b>. Próximo esperado: <b>{inst.siguiente()}</b>. Política de envíos: {c['politica']}. "
        f"Porcentaje inicial: {100 * inst.est['p0']:.2f} %. Semillas: {c['semillas']}. Generado: {time.strftime('%Y-%m-%d %H:%M:%S')}.</p>"]
    partes.append("<h2>1. Campaña de cada mes</h2><p>Qué estrategia firmó, cuántos contactos y qué respaldos actuaron.</p>")
    partes.append(_tabla(reg, ["foto_mes", "clientes", "campeon", "motivo_campeon", "pct_envio", "envios", "variables_anuladas", "arboles", "entrena_hasta", "avisos_entrada", "respaldos"]))
    partes.append(f"<h2>2. Tiempos</h2><p>Segundos por etapa. El límite es de {c['limite_seg']} s desde que se copió el archivo.</p>")
    if len(reg): partes.append(_tabla(reg, ["foto_mes"] + [x for x in reg.columns if x.startswith("seg_")] + ["en_plazo"]))
    partes.append("<h2>3. Resultados cuando madura la clase</h2><p>La clase de un mes se conoce dos meses después. Ganancia real de cada estrategia con los envíos que decidió, "
                  f"con {k} contactos fijos y en el techo (mejor corte conociendo la clase, no es una política).</p>")
    if len(res):
        r2 = res.assign(ganancia_M=(res.ganancia / 1e6).round(1), **{f"ganancia_{k}_M": (res[f"ganancia_{k}"] / 1e6).round(1)}, techo_M=(res.ganancia_techo / 1e6).round(1))
        partes.append(_tabla(r2, ["foto_mes", "estrategia", "baja2", "auc", "envios", "aciertos", "ganancia_M", f"aciertos_{k}", f"ganancia_{k}_M", "techo_M", "envios_techo"]))
        ac = r2.groupby("estrategia").agg(meses=("foto_mes", "count"), aciertos=("aciertos", "sum"), ganancia_M=("ganancia_M", "sum"), **{f"ganancia_{k}_M": (f"ganancia_{k}_M", "sum")}, techo_M=("techo_M", "sum")).round(1).reset_index()
        partes.append("<h3>Acumulado por estrategia</h3>" + _tabla(ac))
        firm = reg.merge(res, left_on=["foto_mes", "campeon"], right_on=["foto_mes", "estrategia"])
        if len(firm): partes.append(f"<p>Campaña efectivamente enviada (la del campeón de cada mes): <b>{firm.ganancia.sum() / 1e6:.1f} M</b> en {len(firm)} meses, "
                                    f"{100 * firm.ganancia.sum() / max(1, firm.ganancia_techo.sum()):.1f} % del techo.</p>")
        partes.append(_curva_svg(cur, int(res.foto_mes.max()), c["premio"], c["costo"]))
    else: partes.append("<p>Todavía no maduró ningún mes operado.</p>")
    partes.append("<h2>4. Calidad de datos</h2><p>Variables anuladas (pasan a faltante) y avisos de escala, por mes.</p>")
    if len(ale):
        a2 = ale.groupby(["foto_mes", "regla"]).agg(variables=("variable", "count"), ejemplos=("variable", lambda s: ", ".join(list(s)[:6]))).reset_index()
        partes.append(_tabla(a2[a2.foto_mes >= int(reg.foto_mes.min())] if len(reg) else a2))
    else: partes.append("<p>Sin alertas.</p>")
    css = "body{font-family:system-ui,sans-serif;margin:24px;max-width:1200px}table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}th{background:#f0f0f0}td:first-child,th:first-child{text-align:left}"
    (inst.dir / "reporte.tmp.html").write_text(f"<!doctype html><html lang='es'><meta charset='utf-8'><title>Reporte pipeline reentrenado</title><style>{css}</style><body>{''.join(partes)}</body></html>", encoding="utf-8")
    os.replace(inst.dir / "reporte.tmp.html", inst.dir / "reporte.html")
