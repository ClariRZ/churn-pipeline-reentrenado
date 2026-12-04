"""Orquestador mensual de la versión 2: estado en disco, flujo paso a paso y rollback atómico."""

import json
import os
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .calidad import evaluar_calidad
from .constantes import DEFAULT_CONFIG, ESTR, ID, NEG, PASO_CURVA, RATIOS, SUF, VARS_MEZCLA
from .features import construir_historia, transformar_mes
from .ingesta import leer_csv_tolerante
from .modelo import entrenar_ensamble, puntuar_ensamble
from .politica import calcular_envios, elegir_campeon
from .reporte import escribir_reporte_v2
from .util import agregar_csv, auc_binario, banda_media, ganancia_corte, guardar_json, mes_mas, meseta, ordenar


class InstanciaV2:
    """Gestiona una instancia operativa del pipeline v2 fuera del repositorio."""

    def __init__(self, carpeta: Path | str):
        self.dir = Path(carpeta)
        self.meses_dir = self.dir / "meses"
        self.modelos_dir = self.dir / "modelos"

        cfg_raw = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.cfg = {**DEFAULT_CONFIG, **cfg_raw}
        self.esq = json.loads((self.dir / "esquema.json").read_text(encoding="utf-8"))
        self.est = json.loads((self.dir / "estado.json").read_text(encoding="utf-8"))

        self.orig: list[str] = self.esq["originales"]
        self.nombres: list[str] = self.orig + list(NEG) + list(RATIOS)
        self.col: dict[str, int] = {c: i for i, c in enumerate(self.nombres)}
        self.p0n = len(self.orig)
        self.p = len(self.nombres)

        self.binaria = np.zeros(self.p, dtype=bool)
        for c in self.esq["binarias"]:
            if c in self.col:
                self.binaria[self.col[c]] = True

        fuera = set(self.esq["fuera"])
        self.H: list[str] = [v for v in self.esq["con_historia"] if v in self.col]
        self.bnom = [v for v in self.nombres if v not in fuera]
        self.bcols = [self.col[v] for v in self.bnom]
        self.hcols = [self.col[v] for v in self.H]
        self.feats = self.bnom + [v + s for s in SUF for v in self.H]
        self.F = len(self.feats)

        self.hilos = int(self.cfg["hilos"]) or os.cpu_count() or 1
        self._cargar_perfiles()

    def _cargar_perfiles(self) -> None:
        pf = self.dir / "perfiles.npz"
        if pf.exists():
            z = np.load(pf)
            self.perf = {
                "meses": z["meses"].tolist(),
                "pz": list(z["pz"]),
                "pc": list(z["pc"]),
                "pm": list(z["pm"]),
                "pu": list(z["pu"]),
                "ok": list(z["ok"]),
            }
        else:
            self.perf = {"meses": [], "pz": [], "pc": [], "pm": [], "pu": [], "ok": []}

        validos = [i for i, mm in enumerate(self.perf["meses"]) if mm in self.est["procesados"]]
        self.perf = {k: [v[i] for i in validos] for k, v in self.perf.items()}

    def _guardar_perfiles(self) -> None:
        tmp = self.dir / "perfiles.tmp.npz"
        np.savez(
            tmp,
            meses=np.array(self.perf["meses"], dtype=np.int32),
            pz=np.array(self.perf["pz"], dtype=np.float32),
            pc=np.array(self.perf["pc"], dtype=bool),
            pm=np.array(self.perf["pm"], dtype=np.float32),
            pu=np.array(self.perf["pu"], dtype=np.int16),
            ok=np.array(self.perf["ok"], dtype=bool),
        )
        os.replace(tmp, self.dir / "perfiles.npz")

    # ---------------- utilidades de estado
    def procesados(self) -> list[int]:
        return list(self.est["procesados"])

    def siguiente(self) -> int:
        return mes_mas(self.est["procesados"][-1], 1)

    def carpeta_mes(self, mes: int) -> Path:
        return self.meses_dir / str(mes)

    def tiene(self, mes: int) -> bool:
        return mes in self.est["procesados"]

    def cargar(self, mes: int, que: str, mmap: bool = False) -> np.ndarray:
        return np.load(self.carpeta_mes(mes) / f"{que}.npy", mmap_mode="r" if mmap else None)

    def limpiar_restos(self) -> None:
        for d in self.meses_dir.glob("*"):
            if d.name.endswith(".tmp") or (d.is_dir() and d.name.isdigit() and int(d.name) not in self.est["procesados"]):
                shutil.rmtree(d, ignore_errors=True)
        for f in list((self.dir / "output").glob("*.tmp")) + list(self.modelos_dir.glob("*.tmp")):
            f.unlink(missing_ok=True)

    # ---------------- etapas 2 a 4
    def construir_mes(self, Xm: np.ndarray, ids_m: np.ndarray, mes: int) -> tuple[np.ndarray, np.ndarray, dict, dict, list[dict], dict]:
        tm = {}

        # Datos ancla del mes anterior para detectar columnas mezcladas entre clientes
        m_prev = mes_mas(mes, -1)
        ids_prev = None
        x_prev_clave = None
        if self.tiene(m_prev) and (self.carpeta_mes(m_prev) / "ancla.npz").exists():
            ids_prev = self.cargar(m_prev, "ids")
            ancla_npz = np.load(self.carpeta_mes(m_prev) / "ancla.npz")
            x_prev_clave = {k: ancla_npz[k] for k in ancla_npz.files}

        t0 = time.time()
        Xm_sano, rota, perf_mes, alertas = evaluar_calidad(
            Xm=Xm,
            mes=mes,
            originales=self.orig,
            perfiles=self.perf,
            activo=bool(self.cfg["calidad_activa"]),
            anular_cardinalidad=bool(self.cfg["anular_cardinalidad"]),
            ids_actual=ids_m,
            ids_previo=ids_prev,
            X_previo_clave=x_prev_clave,
        )
        tm["calidad"] = time.time() - t0

        t0 = time.time()
        Z = transformar_mes(
            Xm=Xm_sano,
            rota=rota,
            col_map=self.col,
            n_orig=self.p0n,
            n_total=self.p,
            es_binaria=self.binaria,
        )
        tm["transformar"] = time.time() - t0

        t0 = time.time()
        blk = construir_historia(
            Z=Z,
            ids_m=ids_m,
            mes=mes,
            bcols=self.bcols,
            hcols=self.hcols,
            cargar_mes_fn=self.cargar,
            tiene_mes_fn=self.tiene,
            puente_rotas=bool(self.cfg["puente_rotas"]),
        )
        tm["historia"] = time.time() - t0

        ancla_actual = {v: Xm_sano[:, self.col[v]].astype(np.float32) for v in VARS_MEZCLA if v in self.col}
        return blk, Z[:, self.hcols], perf_mes, ancla_actual, alertas, tm

    def guardar_mes(
        self,
        mes: int,
        ids_m: np.ndarray,
        pct: np.ndarray,
        blk: np.ndarray,
        perf_mes: dict,
        ancla: dict[str, np.ndarray],
        rota: np.ndarray | None = None,
    ) -> None:
        d_tmp = self.meses_dir / f"{mes}.tmp"
        shutil.rmtree(d_tmp, ignore_errors=True)
        d_tmp.mkdir(parents=True)
        np.save(d_tmp / "ids.npy", ids_m)
        np.save(d_tmp / "pct.npy", pct)
        np.save(d_tmp / "blk.npy", blk)
        if rota is not None:
            np.save(d_tmp / "rota.npy", rota.astype(bool))
        if ancla:
            np.savez(d_tmp / "ancla.npz", **ancla)
        os.replace(d_tmp, self.carpeta_mes(mes))

        self.perf["meses"].append(mes)
        for k in ("pz", "pc", "pm", "pu", "ok"):
            self.perf[k].append(perf_mes[k])
        self._guardar_perfiles()

    # ---------------- cierre de clases (BAJA+1 en m-1 y BAJA+2 en m-2)
    def actualizar_clases(self, mes: int) -> int | None:
        """Al llegar `mes`:
        1. Se conoce la tasa de BAJA+1 de `mes - 1` (clientes presentes en m-1 que ya no están en m).
        2. Se cierra la clase completa (y1 = BAJA+1|BAJA+2, y2 = BAJA+2) de `mes - 2`.
        """
        m1 = mes_mas(mes, -1)
        m2 = mes_mas(mes, -2)

        if self.tiene(m1):
            a1 = self.cargar(m1, "ids")
            a0 = self.cargar(mes, "ids")
            tasa_b1 = float((~np.isin(a1, a0)).mean()) if len(a1) else 0.0
            self.est.setdefault("tasa_baja1", {})[str(m1)] = round(tasa_b1, 6)

        if self.tiene(m2) and self.tiene(m1):
            a2 = self.cargar(m2, "ids")
            a1 = self.cargar(m1, "ids")
            a0 = self.cargar(mes, "ids")
            e1 = np.isin(a2, a1)
            e2 = np.isin(a2, a0)
            np.save(self.carpeta_mes(m2) / "y1.npy", ~(e1 & e2))
            np.save(self.carpeta_mes(m2) / "y2.npy", e1 & ~e2)
            return m2
        return None

    # ---------------- modelos
    def guardar_modelos(self, mod: dict, prefijo: str) -> None:
        self.modelos_dir.mkdir(exist_ok=True)
        for f in self.modelos_dir.glob(f"{prefijo}_*.txt"):
            f.unlink()
        for s, b in enumerate(mod["modelos"]):
            b.save_model(str(self.modelos_dir / f"{prefijo}_{s}.txt"))
        guardar_json(self.modelos_dir / f"{prefijo}.json", {k: v for k, v in mod.items() if k != "modelos"})

    def cargar_modelos(self, prefijo: str) -> dict | None:
        fs = sorted(self.modelos_dir.glob(f"{prefijo}_*.txt"))
        if not fs:
            return None
        meta = json.loads((self.modelos_dir / f"{prefijo}.json").read_text(encoding="utf-8"))
        return {**meta, "modelos": [lgb.Booster(model_file=str(f)) for f in fs]}

    def entrenar(self, meses: list[int], limite_epoch: float | None = None, semillas: int | None = None) -> dict | None:
        return entrenar_ensamble(meses, self.cfg, self.hilos, self.cargar, limite_epoch=limite_epoch, semillas=semillas)

    def puntuar(self, mod: dict, X: np.ndarray) -> np.ndarray:
        return puntuar_ensamble(mod, X, self.hilos)

    # ---------------- evaluación madura (informa SIEMPRE las 3 medidas)
    def evaluar_maduro(self, mes: int) -> tuple[list[dict], list[dict]]:
        c = self.cfg
        d = self.carpeta_mes(mes)
        filas, curvas = [], []
        if not (d / "y2.npy").exists() or str(mes) not in self.est["envios"]:
            return filas, curvas

        y = self.cargar(mes, "y2").astype(bool)
        ids_m = self.cargar(mes, "ids")
        k_ref = int(c["k_referencia_reporte"])
        tasa_base = float(y.mean()) if len(y) else 0.0

        for est in ESTR:
            f_sc = d / f"score_{est}.npy"
            if not f_sc.exists():
                continue
            sc = np.load(f_sc)
            yo = y[ordenar(sc, ids_m)]
            cum = np.cumsum(yo)

            gm, nm_ = meseta(yo, c["premio"], c["costo"])
            banda = banda_media(yo, c["premio"], c["costo"])
            n_env = int(self.est["envios"][str(mes)][est])
            h_pub, g_pub = ganancia_corte(yo, n_env, c["premio"], c["costo"])
            h_ref, g_ref = ganancia_corte(yo, k_ref, c["premio"], c["costo"])

            self.est.setdefault("pct_opt", {}).setdefault(est, {})[str(mes)] = nm_ / len(y)
            self.est.setdefault("gan_real", {}).setdefault(est, {})[str(mes)] = g_pub
            self.est.setdefault("banda_real", {}).setdefault(est, {})[str(mes)] = banda

            lift = ((h_pub / n_env) / tasa_base) if (n_env > 0 and tasa_base > 0) else 0.0
            pct_techo = (100.0 * g_pub / gm) if gm > 0 else 0.0

            filas.append(
                {
                    "foto_mes": mes,
                    "estrategia": est,
                    "clientes": int(len(y)),
                    "baja2": int(y.sum()),
                    "auc": round(auc_binario(y, sc), 4),
                    "envios": n_env,
                    "aciertos": h_pub,
                    "ganancia": g_pub,
                    "ganancia_M": round(g_pub / 1e6, 2),
                    f"aciertos_{k_ref}": h_ref,
                    "ganancia_ref_M": round(g_ref / 1e6, 2),
                    "banda_M": round(banda / 1e6, 2),
                    "ganancia_techo": round(gm),
                    "techo_M": round(gm / 1e6, 2),
                    "envios_techo": int(nm_),
                    "pct_techo": round(pct_techo, 1),
                    "lift": round(lift, 2),
                }
            )
            for n2 in range(PASO_CURVA, min(len(cum), 20000) + 1, PASO_CURVA):
                curvas.append({"foto_mes": mes, "estrategia": est, "envios": n2, "aciertos": int(cum[n2 - 1])})

        return filas, curvas


def procesar_mes_v2(inst: InstanciaV2, ruta: Path | str, t_ref: float | None = None, registrar=print) -> dict:
    """Procesa un mes nuevo de principio a fin sin frenarse ante datos sucios y respetando el tope de tiempo."""
    c = inst.cfg
    ahora = time.time()
    t_ref = min(t_ref or ahora, ahora)
    tm = {}
    respaldos: list[str] = []
    inst.limpiar_restos()

    # 1. Ingesta tolerante
    t0 = time.time()
    ultimo_ids = inst.cargar(inst.procesados()[-1], "ids") if inst.procesados() else None
    mes, ids_m, Xm, avisos = leer_csv_tolerante(Path(ruta), inst.orig, inst.procesados(), ultimo_ids=ultimo_ids)
    tm["entrada"] = time.time() - t0
    registrar(f"{mes}: entrada leída ({len(ids_m)} clientes)" + (f" | avisos: {len(avisos)}" if avisos else ""))

    # 2-4. Calidad, transformaciones e historia
    blk, pct, perf_mes, ancla, alertas, tb = inst.construir_mes(Xm, ids_m, mes)
    tm.update(tb)
    rota_mask = ~perf_mes["ok"]
    del Xm

    n_rotas = sum(1 for a in alertas if a["anulada"])
    inst.guardar_mes(mes, ids_m, pct, blk, perf_mes, ancla, rota=rota_mask)
    inst.est["procesados"].append(mes)
    confirmado = False

    try:
        # 5-6. Clases (BAJA+1 de m-1 y BAJA+2 de m-2) + evaluación madura
        t0 = time.time()
        m2 = inst.actualizar_clases(mes)
        filas_ev, curvas = inst.evaluar_maduro(m2) if m2 else ([], [])
        tm["clase_y_evaluacion"] = time.time() - t0

        # 7. Reentrenamiento con presupuesto de tiempo y respaldos
        t0 = time.time()
        fijo = inst.cargar_modelos("fijo")
        re = None
        if not c.get("reentrenar", True):
            re = fijo
            respaldos.append("modo fijo (reentrenamiento desactivado)")
        else:
            hasta = mes_mas(mes, -2)
            meses_tr = [
                x
                for x in (mes_mas(hasta, -k) for k in range(int(c["ventana_meses"]) - 1, -1, -1))
                if (inst.carpeta_mes(x) / "y1.npy").exists()
            ]
            limite = t_ref + float(c["limite_seg"]) - float(c["reserva_seg"])
            if limite - time.time() < 60:
                respaldos.append("sin tiempo suficiente para reentrenar")
            elif len(meses_tr) < 3:
                respaldos.append("menos de 3 meses con clase para reentrenar")
            else:
                try:
                    re = inst.entrenar(meses_tr, limite_epoch=limite)
                    if re is None:
                        respaldos.append("reentrenamiento no alcanzó árboles mínimos")
                    elif min(re["arboles"]) < c["arboles"] or len(re["arboles"]) < c["semillas"]:
                        respaldos.append(f"reentrenamiento cortado por tiempo: {re['arboles']}")
                except Exception as exc:
                    re = None
                    respaldos.append(f"error en reentrenamiento: {type(exc).__name__}")

        es_nuevo = (re is not None) and (re is not fijo)
        if re is None:
            re = inst.cargar_modelos("re")
            if re is not None:
                respaldos.append(f"respaldo: reentrenado anterior (hasta {re['hasta']})")
            else:
                re = fijo
                respaldos.append("respaldo: modelo fijo")
        tm["reentrenar"] = time.time() - t0

        # 8. Predicción, política de envíos y elección de campeón
        t0 = time.time()
        scores = {
            "lgbm_reentrenado": inst.puntuar(re, blk),
            "lgbm_fijo": inst.puntuar(fijo, blk),
        }
        tm["predecir"] = time.time() - t0

        t0 = time.time()
        envios, pcts, motivos_env = {}, {}, {}
        for est in ESTR:
            k_e, p_e, mot_e = calcular_envios(est, mes, len(blk), c, inst.est)
            envios[est] = k_e
            pcts[est] = p_e
            motivos_env[est] = mot_e

        camp, motivo_camp = elegir_campeon(mes, c, inst.est)
        if camp != ESTR[0]:
            respaldos.append(f"campeón alternativo: {camp}")

        ord_idx = ordenar(scores[camp], ids_m)
        enviar = np.zeros(len(blk), dtype=np.int8)
        enviar[ord_idx[: envios[camp]]] = 1
        pos = np.empty(len(blk), dtype=np.int64)
        pos[ord_idx] = np.arange(1, len(blk) + 1)

        # 9. Salida y validación estricta del CSV de campaña
        salida_df = pd.DataFrame(
            {
                ID: ids_m,
                "probabilidad": np.round(scores[camp], 6),
                "enviar": enviar,
                "posicion": pos,
                "estrategia": camp,
            }
        )
        assert len(salida_df) == len(ids_m) and salida_df[ID].is_unique
        assert int(enviar.sum()) == envios[camp]
        assert np.isfinite(salida_df["probabilidad"]).all()

        (inst.dir / "output").mkdir(exist_ok=True)
        f_out = inst.dir / "output" / f"churn_{mes}.csv"
        tmp_out = Path(f"{f_out}.tmp")
        salida_df.to_csv(tmp_out, index=False)
        chk = pd.read_csv(tmp_out, nrows=5)
        assert list(chk.columns[:3]) == [ID, "probabilidad", "enviar"]
        tm["campana"] = time.time() - t0

        # 10. Confirmación atómica de puntajes, modelos, estado y reporte
        for est in ESTR:
            np.save(inst.carpeta_mes(mes) / f"score_{est}.npy", scores[est].astype(np.float32))
        if es_nuevo:
            inst.guardar_modelos(re, "re")

        inst.est["envios"][str(mes)] = envios
        inst.est["campeon_actual"] = camp
        total_seg = time.time() - t_ref

        fila = {
            "foto_mes": mes,
            "clientes": int(len(blk)),
            "variables_anuladas": int(n_rotas),
            "campeon": camp,
            "motivo_campeon": motivo_camp,
            "politica": c["politica"],
            "pct_envio": None if pcts[camp] is None else round(100.0 * pcts[camp], 3),
            "envios": int(envios[camp]),
            "motivo_envios": motivos_env[camp],
            "envios_alternativa": int(envios[[e for e in ESTR if e != camp][0]]),
            "arboles": "/".join(map(str, re.get("arboles", []))),
            "entrena_desde": re["desde"],
            "entrena_hasta": re["hasta"],
            "filas_entrenamiento": int(re["filas"]),
            "avisos_entrada": "; ".join(avisos),
            "respaldos": "; ".join(respaldos),
            **{f"seg_{k}": round(v, 1) for k, v in tm.items()},
            "seg_total": round(total_seg, 1),
            "en_plazo": "si" if total_seg <= float(c["limite_seg"]) else "NO",
        }

        agregar_csv(inst.dir / "alertas_calidad.csv", alertas, mes)
        agregar_csv(inst.dir / "resultados_maduros.csv", filas_ev, m2)
        agregar_csv(inst.dir / "curvas.csv", curvas, m2)
        os.replace(tmp_out, f_out)
        agregar_csv(inst.dir / "registro_meses.csv", [fila], mes)
        guardar_json(inst.dir / "estado.json", inst.est)
        confirmado = True

        try:
            escribir_reporte_v2(inst)
        except Exception as exc:
            registrar(f"{mes}: AVISO reporte ({type(exc).__name__}: {exc})")

        registrar(
            f"{mes}: campeón={camp}, envíos={envios[camp]} ({motivos_env[camp]}), "
            f"anuladas={n_rotas}, total={total_seg:.1f} s"
            + (f" | {'; '.join(respaldos)}" if respaldos else "")
        )
        return fila

    except Exception:
        if confirmado:
            raise
        if mes in inst.est["procesados"]:
            inst.est["procesados"].remove(mes)
        shutil.rmtree(inst.carpeta_mes(mes), ignore_errors=True)
        if inst.perf["meses"] and inst.perf["meses"][-1] == mes:
            for k in ("meses", "pz", "pc", "pm", "pu", "ok"):
                inst.perf[k].pop()
            inst._guardar_perfiles()
        raise
