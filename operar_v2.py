#!/usr/bin/env python3
"""Interfaz CLI operativa del pipeline v2.

  python operar_v2.py estado   --instancia CARPETA
  python operar_v2.py procesar --instancia CARPETA [--archivo RUTA]
  python operar_v2.py reporte  --instancia CARPETA
"""

import argparse
import sys
import time
import traceback
import warnings
from pathlib import Path

from pipeline_v2.ingesta import ErrorEntradaFatal
from pipeline_v2.orquestador import InstanciaV2, procesar_mes_v2
from pipeline_v2.reporte import escribir_reporte_v2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("comando", choices=["estado", "procesar", "reporte"])
    ap.add_argument("--instancia", required=True)
    ap.add_argument("--archivo", default=None)
    a = ap.parse_args()

    inst = InstanciaV2(a.instancia)

    if a.comando == "estado":
        print(
            f"READY_V2\nultimo_mes: {inst.procesados()[-1]}\n"
            f"proximo_mes: {inst.siguiente()}\n"
            f"copiar en: {inst.dir / 'input' / (str(inst.siguiente()) + '.csv')}"
        )
        return 0

    if a.comando == "reporte":
        out = escribir_reporte_v2(inst)
        print(out)
        return 0

    ruta = Path(a.archivo) if a.archivo else inst.dir / "input" / f"{inst.siguiente()}.csv"
    if not ruta.exists():
        otros = sorted(p.name for p in (inst.dir / "input").glob("*.csv"))
        print(f"EN_ESPERA_DE_MES: no está {ruta.name}. En input/ hay: {otros or 'nada'}")
        return 2

    t_ref = ruta.stat().st_ctime
    log_path = inst.dir / "intentos.log"
    with log_path.open("a", encoding="utf-8") as log:
        def reg(msg: str) -> None:
            linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
            print(linea, flush=True)
            log.write(linea + "\n")
            log.flush()

        try:
            fila = procesar_mes_v2(inst, ruta, t_ref=t_ref, registrar=reg)
            reg(
                f"PROCESADO {fila['foto_mes']} en {fila['seg_total']} s (en plazo: {fila['en_plazo']}). "
                f"Salida: {inst.dir / 'output' / ('churn_' + str(fila['foto_mes']) + '.csv')}"
            )
            return 0
        except ErrorEntradaFatal as exc:
            reg(f"RECHAZADO_FATAL {ruta.name}: {exc}. El estado no cambió.")
            return 3
        except Exception as exc:
            reg(f"ERROR {ruta.name}: {type(exc).__name__}: {exc}. Estado restaurado.")
            traceback.print_exc(file=log)
            return 1


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sys.exit(main())
