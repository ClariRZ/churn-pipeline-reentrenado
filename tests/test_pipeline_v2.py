"""Pruebas automáticas de la versión 2 (unittest, sin dependencias externas)."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from pipeline_v2.calidad import evaluar_calidad
from pipeline_v2.constantes import DEFAULT_CONFIG, ID, MES
from pipeline_v2.features import construir_historia
from pipeline_v2.ingesta import ErrorEntradaFatal, leer_csv_tolerante
from pipeline_v2.orquestador import InstanciaV2, procesar_mes_v2
from pipeline_v2.politica import calcular_envios, elegir_campeon
from pipeline_v2.util import auc_binario, mes_mas


class TestCalidadV2(unittest.TestCase):
    def test_falla_persistente_no_se_normaliza(self):
        rng = np.random.default_rng(42)
        orig = ["v_sana", "v_persistente"]
        perf = {"meses": [], "pz": [], "pc": [], "pm": [], "pu": [], "ok": []}

        # 6 meses sanos
        mes = 201901
        for _ in range(6):
            X = np.column_stack([rng.uniform(10, 100, 500), rng.uniform(10, 100, 500)]).astype(np.float32)
            _, rota, pm, _ = evaluar_calidad(X, mes, orig, perf, activo=True)
            self.assertFalse(rota.any())
            perf["meses"].append(mes)
            for k in ("pz", "pc", "pm", "pu", "ok"):
                perf[k].append(pm[k])
            mes = mes_mas(mes, 1)

        # 6 meses consecutivos con v_persistente en 100 % cero -> DEBE anularse los 6 meses
        for i in range(6):
            X = np.column_stack([rng.uniform(10, 100, 500), np.zeros(500)]).astype(np.float32)
            Xm, rota, pm, alertas = evaluar_calidad(X, mes, orig, perf, activo=True)
            self.assertTrue(rota[1], f"Falla persistente se normalizó en el mes roto #{i+1}")
            self.assertTrue(np.isnan(Xm[:, 1]).all())
            self.assertTrue(any(a["variable"] == "v_persistente" and a["anulada"] for a in alertas))
            perf["meses"].append(mes)
            for k in ("pz", "pc", "pm", "pu", "ok"):
                perf[k].append(pm[k])
            mes = mes_mas(mes, 1)

        # Al mes siguiente se recupera -> se vuelve a aceptar
        X = np.column_stack([rng.uniform(10, 100, 500), rng.uniform(10, 100, 500)]).astype(np.float32)
        _, rota, _, _ = evaluar_calidad(X, mes, orig, perf, activo=True)
        self.assertFalse(rota[1])

    def test_alerta_colapso_cardinalidad(self):
        rng = np.random.default_rng(7)
        orig = ["cmobile_app_trx"]
        perf = {"meses": [], "pz": [], "pc": [], "pm": [], "pu": [], "ok": []}
        mes = 202004
        for _ in range(6):
            # 40 % ceros y 60 % conteos positivos variados (1..100)
            mascara_pos = rng.random(1000) > 0.40
            X = np.where(mascara_pos, rng.integers(1, 100, size=1000), 0).astype(np.float32)[:, None]
            _, _, pm, _ = evaluar_calidad(X, mes, orig, perf, activo=True)
            perf["meses"].append(mes)
            for k in ("pz", "pc", "pm", "pu", "ok"):
                perf[k].append(pm[k])
            mes = mes_mas(mes, 1)

        # Misma proporción de ceros (40 %), pero los positivos colapsan a 1 -> solo 2 valores (0/1)
        mascara_pos = rng.random(1000) > 0.40
        X_bin = np.where(mascara_pos, 1, 0).astype(np.float32)[:, None]
        _, rota, _, alertas = evaluar_calidad(X_bin, mes, orig, perf, activo=True, anular_cardinalidad=False)
        self.assertFalse(rota[0])
        self.assertTrue(any(a["regla"] == "cardinalidad" for a in alertas))

    def test_alerta_columna_mezclada_entre_clientes(self):
        rng = np.random.default_rng(99)
        orig = ["cliente_edad", "mcaja_ahorro"]
        perf = {"meses": [], "pz": [], "pc": [], "pm": [], "pu": [], "ok": []}
        ids = np.arange(1, 2001, dtype=np.int64)
        edad = rng.integers(20, 80, size=2000).astype(np.float32)
        saldo = rng.uniform(100, 10000, size=2000).astype(np.float32)

        # Mezclamos aleatoriamente cliente_edad entre clientes
        edad_mezclada = rng.permutation(edad)
        X = np.column_stack([edad_mezclada, saldo])
        _, _, _, alertas = evaluar_calidad(
            X,
            202002,
            orig,
            perf,
            activo=True,
            ids_actual=ids,
            ids_previo=ids,
            X_previo_clave={"cliente_edad": edad, "mcaja_ahorro": saldo},
        )
        self.assertTrue(any(a["regla"] == "posible_mezcla_clientes" and a["variable"] == "cliente_edad" for a in alertas))


class TestIngestaToleranteV2(unittest.TestCase):
    def test_no_frena_ante_duplicados_id_invalido_y_faltantes(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            orig = [f"col_{i}" for i in range(10)]
            # Faltan 4 de 10 columnas (40 % > 20 %), hay 1 ID inválido y 1 cliente duplicado
            df = pd.DataFrame(
                {
                    ID: ["1", "2", "2", "NO_NUM", "3"],
                    MES: [202001, 202001, 202001, 202001, 202001],
                    "col_0": [10.0, np.nan, 20.0, 5.0, 30.0],
                    "col_1": [1.0, 2.0, 2.5, 1.0, 3.0],
                    "col_2": [0.0, 1.0, 1.0, 0.0, 0.0],
                    "col_3": [5.0, 5.0, 5.0, 5.0, 5.0],
                    "col_4": [1.0, 1.0, 1.0, 1.0, 1.0],
                    "col_5": [2.0, 2.0, 2.0, 2.0, 2.0],
                }
            )
            f = tmp / "202001.csv"
            df.to_csv(f, index=False)

            mes, ids, X, avisos = leer_csv_tolerante(f, orig, meses_procesados=[201912])
            self.assertEqual(mes, 202001)
            self.assertEqual(ids.tolist(), [1, 2, 3])
            self.assertEqual(X.shape, (3, 10))
            # Para cliente 2 conservó la fila más completa (col_0 == 20.0)
            self.assertAlmostEqual(float(X[1, 0]), 20.0)
            # Columnas faltantes quedaron en NaN
            self.assertTrue(np.isnan(X[:, 6:]).all())
            joined = " | ".join(avisos)
            self.assertIn("FILAS_ID_INVALIDO", joined)
            self.assertIn("CLIENTES_REPETIDOS", joined)
            self.assertIn("ALERTA_CRITICA_COLUMNAS_FALTANTES", joined)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_foto_mes_mixto_no_fabrica_baja_falsa(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            f = tmp / "202001.csv"
            # Cliente 2 tiene foto_mes mal cargado (201999), pero ESTÁ en el archivo -> no debe descartarse
            pd.DataFrame({ID: [1, 2, 3], MES: [202001, 201999, 202001], "a": [10.0, 20.0, 30.0]}).to_csv(f, index=False)
            mes, ids, X, avisos = leer_csv_tolerante(f, ["a"], meses_procesados=[201912])
            self.assertEqual(mes, 202001)
            self.assertEqual(ids.tolist(), [1, 2, 3])
            self.assertIn("FOTO_MES_MIXTO", " | ".join(avisos))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_rechaza_mes_repetido(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            f = tmp / "202001.csv"
            pd.DataFrame({ID: [1], MES: [202001], "a": [1.0]}).to_csv(f, index=False)
            with self.assertRaises(ErrorEntradaFatal):
                leer_csv_tolerante(f, ["a"], meses_procesados=[201912, 202001])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestPoliticaYHistoriaV2(unittest.TestCase):
    def test_politica_baja1_reacciona_y_acota(self):
        cfg = {**DEFAULT_CONFIG, "politica": "baja1_adelantada", "baja1_alpha": 0.5, "baja1_min_factor": 0.7, "baja1_max_factor": 1.35}
        est = {
            "p0": 0.032,
            "tasa_baja1": {
                "201909": 0.0040,
                "201910": 0.0040,
                "201911": 0.0040,
                "201912": 0.0040,
                "202001": 0.0020,  # cayó a la mitad -> debe bajar envíos
            },
        }
        k_baja, p_baja, _ = calcular_envios("lgbm_reentrenado", 202002, 100000, cfg, est)
        self.assertLess(p_baja, 0.032)
        self.assertGreaterEqual(p_baja, 0.032 * 0.7 - 1e-6)
        self.assertGreater(k_baja, 2000)

    def test_campeon_histeresis_con_estado_no_oscila(self):
        cfg = {**DEFAULT_CONFIG, "selector_campeon": "histeresis", "min_meses_maduros_campeon": 2, "margen_histeresis_M": 2.0}
        # El fijo ya era el campeón actual; ahora su ventaja baja de +2,1 M a +1,9 M (pero sigue ganando)
        # NO debe volver al reentrenado ni oscilar alrededor del umbral.
        est = {
            "campeon_actual": "lgbm_fijo",
            "banda_real": {
                "lgbm_reentrenado": {"201908": 200e6, "201909": 250e6},
                "lgbm_fijo": {"201908": 201.9e6, "201909": 251.9e6},
            },
        }
        camp, _ = elegir_campeon(201911, cfg, est)
        self.assertEqual(camp, "lgbm_fijo")

        # Si el reentrenado pasa a ganar solo por +1,0 M (< margen 2,0 M), sigue manteniendo lgbm_fijo
        est["banda_real"]["lgbm_reentrenado"] = {"201908": 202.9e6, "201909": 252.9e6}
        camp2, _ = elegir_campeon(201911, cfg, est)
        self.assertEqual(camp2, "lgbm_fijo")

        # Solo vuelve a lgbm_reentrenado cuando supera a lgbm_fijo por >= 2,0 M
        est["banda_real"]["lgbm_reentrenado"] = {"201908": 204.5e6, "201909": 254.5e6}
        camp3, _ = elegir_campeon(201911, cfg, est)
        self.assertEqual(camp3, "lgbm_reentrenado")

    def test_campeon_no_salta_con_un_solo_mes_maduro(self):
        cfg = {**DEFAULT_CONFIG, "selector_campeon": "histeresis", "min_meses_maduros_campeon": 2, "margen_histeresis_M": 2.0}
        est = {
            "banda_real": {
                "lgbm_reentrenado": {"201908": 202e6},
                "lgbm_fijo": {"201908": 210e6},
            }
        }
        camp, _ = elegir_campeon(201910, cfg, est)
        self.assertEqual(camp, "lgbm_reentrenado")

    def test_puente_rotas_recupera_lag1(self):
        ids = np.array([1, 2, 3], dtype=np.int64)
        hist = {
            202005: (ids, np.array([[0.8], [0.5], [0.2]], dtype=np.float32)),
            202006: (ids, np.array([[np.nan], [np.nan], [np.nan]], dtype=np.float32)),  # mes roto anulado
        }
        Z = np.array([[0.7], [0.4], [0.1]], dtype=np.float32)

        def cargar(m, que, mmap=False):
            return hist[m][0] if que == "ids" else hist[m][1]

        blk_sin = construir_historia(Z, ids, 202007, [0], [0], cargar, lambda m: m in hist, puente_rotas=False)
        blk_con = construir_historia(Z, ids, 202007, [0], [0], cargar, lambda m: m in hist, puente_rotas=True)
        # Columna 1 es _lag1, columna 3 es _d1
        self.assertTrue(np.isnan(blk_sin[:, 1]).all())
        self.assertFalse(np.isnan(blk_con[:, 1]).any())
        self.assertAlmostEqual(float(blk_con[0, 1]), 0.8, places=5)
        self.assertAlmostEqual(float(blk_con[0, 3]), -0.1, places=5)

    def test_auc_sin_overflow_en_int8(self):
        y = np.array([1, 0, 1, 0] * 100, dtype=np.int8)  # sum = 200 (> 127 overflow en int8 si no castea!)
        s = np.where(y == 1, 0.9, 0.1)
        self.assertAlmostEqual(auc_binario(y, s), 1.0, places=6)


class TestIntegracionSinteticaV2(unittest.TestCase):
    def test_flujo_completo_preparar_procesar_reporte_deterministico(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            rng = np.random.default_rng(123)
            # Generar panel sintético de 9 meses (201901..201909) con señal clara
            n_cli = 600
            meses = [201901 + i for i in range(9)]
            rows = []
            activos = set(range(1, n_cli + 1))
            for idx_m, m in enumerate(meses):
                ids_m = sorted(activos)
                # Los clientes con ID % 25 == idx_m se dan de baja dos meses después
                for cid in ids_m:
                    en_riesgo = ((cid + idx_m) % 25) == 0
                    saldo = float(rng.uniform(0, 50) if en_riesgo else rng.uniform(200, 1000))
                    trx = float(rng.integers(0, 5) if en_riesgo else rng.integers(15, 60))
                    rows.append(
                        {
                            ID: cid,
                            MES: m,
                            "cliente_edad": float(25 + (cid % 40)),
                            "cliente_antiguedad": float(10 + idx_m),
                            "mcaja_ahorro": saldo,
                            "mcuentas_saldo": saldo * 1.2,
                            "ctrx_quarter": trx,
                            "mpayroll": float(500 if not en_riesgo else 0),
                            "mpayroll2": 0.0,
                            "mcomisiones": float(10.0),
                            "flag_binaria": float(cid % 2),
                        }
                    )
                # Quitar algunos clientes para crear BAJA+1 / BAJA+2
                if idx_m >= 1:
                    bajas = {cid for cid in ids_m if ((cid + idx_m - 1) % 25) == 0}
                    activos -= bajas
                    # Reponer nuevos clientes
                    nuevo_max = max(activos) + 1
                    for k in range(len(bajas)):
                        activos.add(nuevo_max + k)

            df_all = pd.DataFrame(rows)
            pq = tmp / "sintetico.parquet"
            duckdb.connect().execute(f"COPY (SELECT * FROM df_all) TO '{pq}' (FORMAT PARQUET)")

            cfg = {
                **DEFAULT_CONFIG,
                "semillas": 2,
                "hilos": 2,
                "arboles": 20,
                "hojas": 8,
                "min_por_hoja": 5,
                "arboles_minimos": 5,
                "fraccion_continua": 0.8,
                "fijo_desde": 201901,
                "fijo_hasta": 201905,
                "politica": "baja1_adelantada",
            }
            cfg_path = tmp / "cfg.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            import subprocess, sys

            raiz = Path(__file__).resolve().parent.parent
            inst_a = tmp / "inst_a"
            inst_b = tmp / "inst_b"
            for inst_dir in (inst_a, inst_b):
                subprocess.run(
                    [
                        sys.executable,
                        str(raiz / "preparar_v2.py"),
                        "--parquet",
                        str(pq),
                        "--instancia",
                        str(inst_dir),
                        "--config",
                        str(cfg_path),
                        "--hasta",
                        "201907",
                        "--recalcular-listas",
                        "--p0",
                        "0.05",
                    ],
                    check=True,
                )

            # Procesar 201908 y 201909 en ambas instancias y verificar determinismo exacto
            for m in (201908, 201909):
                csv_m = tmp / f"{m}.csv"
                df_all[df_all[MES] == m].to_csv(csv_m, index=False)
                for inst_dir in (inst_a, inst_b):
                    shutil.copy(csv_m, inst_dir / "input" / f"{m}.csv")
                    inst = InstanciaV2(inst_dir)
                    fila = procesar_mes_v2(inst, inst_dir / "input" / f"{m}.csv", registrar=lambda _: None)
                    self.assertEqual(fila["en_plazo"], "si")

            out_a = pd.read_csv(inst_a / "output" / "churn_201909.csv")
            out_b = pd.read_csv(inst_b / "output" / "churn_201909.csv")
            pd.testing.assert_frame_equal(out_a, out_b)
            self.assertTrue((inst_a / "reporte.html").exists())
            html_txt = (inst_a / "reporte.html").read_text(encoding="utf-8")
            self.assertIn("Vista Negocio", html_txt)
            self.assertIn("Vista Data Science", html_txt)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
