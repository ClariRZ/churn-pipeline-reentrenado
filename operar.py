#!/usr/bin/env python3
"""Operación mensual del pipeline reentrenado.

  python operar.py estado   --instancia CARPETA
  python operar.py procesar --instancia CARPETA            (toma input/<mes esperado>.csv)
  python operar.py reporte  --instancia CARPETA
"""
import argparse, sys, time, traceback, warnings
from pathlib import Path
import motor


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("comando", choices=["estado", "procesar", "reporte"])
    ap.add_argument("--instancia", required=True); ap.add_argument("--archivo", default=None)
    a = ap.parse_args(); inst = motor.Instancia(a.instancia)
    if a.comando == "estado":
        print(f"READY\nultimo_mes: {inst.procesados()[-1]}\nproximo_mes: {inst.siguiente()}\ncopiar en: {inst.dir / 'input' / (str(inst.siguiente()) + '.csv')}"); return 0
    if a.comando == "reporte":
        motor.escribir_reporte(inst); print(inst.dir / "reporte.html"); return 0
    ruta = Path(a.archivo) if a.archivo else inst.dir / "input" / f"{inst.siguiente()}.csv"
    if not ruta.exists():
        otros = sorted(p.name for p in (inst.dir / "input").glob("*.csv"))
        print(f"EN_ESPERA_DE_MES: no está {ruta.name}. En input/ hay: {otros or 'nada'}"); return 2
    t_ref = ruta.stat().st_ctime                      # momento en que terminó la copia
    log = open(inst.dir / "intentos.log", "a")
    def reg(s):
        s = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"; print(s, flush=True); log.write(s + "\n"); log.flush()
    try:
        fila = motor.procesar(inst, ruta, t_ref, reg)
        reg(f"PROCESADO {fila['foto_mes']} en {fila['seg_total']} s (en plazo: {fila['en_plazo']}). Salida: {inst.dir / 'output' / ('churn_' + str(fila['foto_mes']) + '.csv')}. Reporte: {inst.dir / 'reporte.html'}")
        return 0
    except motor.ErrorEntrada as e:
        reg(f"RECHAZADO {ruta.name}: {e}. El estado no cambió."); return 3
    except Exception as e:
        reg(f"ERROR {ruta.name}: {type(e).__name__}: {e}. El estado no cambió; se puede volver a ejecutar."); traceback.print_exc(file=log); return 1


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); sys.exit(main())
