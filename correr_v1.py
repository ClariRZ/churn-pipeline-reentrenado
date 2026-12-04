#!/usr/bin/env python3
"""Corre la versión 1 mes a mes sobre datos reales, igual que la prueba de la versión 0. Salida: solo agregados."""
import os, shutil, subprocess, sys, time
from pathlib import Path
import duckdb, pandas as pd
AQUI = Path(__file__).parent; PQ = os.environ.get('V1_PQ', '/content/panel.parquet'); I = Path(os.environ.get('V1_I', '/content/instancia_v1')); D = Path(sys.argv[1]); D.mkdir(parents=True, exist_ok=True)
MESES = [202001, 202002, 202003, 202004, 202005, 202006, 202007, 202008, 202009, 202010]
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def guardar():
    for f in ['registro_meses.csv', 'resultados_maduros.csv', 'curvas.csv', 'alertas_calidad.csv', 'config.json', 'esquema.json']:
        if (I / f).exists(): shutil.copy(I / f, D / f)
if not (I / 'estado.json').exists() or not (I / 'modelos').exists() or not any((I / 'modelos').iterdir()):
    shutil.rmtree(I, ignore_errors=True); t = time.time()
    r = subprocess.run([sys.executable, '-u', 'preparar.py', '--parquet', PQ, '--instancia', str(I)], cwd=AQUI); log('PREPARAR_SEG', round(time.time() - t), 'codigo', r.returncode)
    if r.returncode: sys.exit(1)
guardar(); con = duckdb.connect(); cols = [c[0] for c in con.execute("select * from read_parquet(?) limit 0", [PQ]).description]
excl = ' exclude (clase_ternaria)' if 'clase_ternaria' in cols else ''
for m in MESES:
    est = subprocess.run([sys.executable, 'operar.py', 'estado', '--instancia', str(I)], cwd=AQUI, capture_output=True, text=True).stdout
    if f'proximo_mes: {m}' not in est: log(m, 'ya procesado o fuera de orden; se saltea'); continue
    df = con.execute(f"select *{excl} from read_parquet(?) where foto_mes = ?", [PQ, m]).df(); tmp = str(I.parent / f'{m}_v1.csv'); df.to_csv(tmp, index=False); del df
    shutil.copy(tmp, I / 'input' / f'{m}.csv'); os.remove(tmp); t = time.time()
    r = subprocess.run([sys.executable, 'operar.py', 'procesar', '--instancia', str(I)], cwd=AQUI, capture_output=True, text=True)
    log(m, 'seg', round(time.time() - t), '|', (r.stdout.strip().splitlines() or ['?'])[-1][:230])
    if r.returncode: log(r.stderr[-1200:]); break
    guardar()
if (I / 'resultados_maduros.csv').exists():
    R = pd.read_csv(I / 'resultados_maduros.csv'); R = R[R.foto_mes >= 202001]
    print(R.pivot_table(index='foto_mes', columns='estrategia', values=['aciertos_3750', 'ganancia_3750', 'ganancia']).round(0).to_string())
log('FIN_V1')
