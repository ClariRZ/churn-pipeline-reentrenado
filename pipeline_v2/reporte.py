"""Reporte acumulativo HTML de doble audiencia: Negocio y Data Science / Operación."""

import html
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .constantes import ESTR


def _tabla_html(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if df is None or len(df) == 0:
        return "<p class='muted'>Sin registros todavía.</p>"
    sub = df[cols] if cols else df
    th = "".join(f"<th>{html.escape(str(c))}</th>" for c in sub.columns)
    filas = []
    for _, row in sub.iterrows():
        tds = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                txt = "" if not np.isfinite(v) else f"{v:,.3f}".rstrip("0").rstrip(".")
            elif pd.isna(v):
                txt = ""
            else:
                txt = str(v)
            tds.append(f"<td>{html.escape(txt)}</td>")
        filas.append("<tr>" + "".join(tds) + "</tr>")
    return f"<div class='tbl-wrap'><table><thead><tr>{th}</tr></thead><tbody>{''.join(filas)}</tbody></table></div>"


def _curva_svg(curvas: pd.DataFrame, mes: int, premio: float, costo: float) -> str:
    sub = curvas[curvas["foto_mes"] == mes]
    if len(sub) == 0:
        return ""
    colores = {"lgbm_reentrenado": "#1d4ed8", "lgbm_fijo": "#64748b"}
    w, h, pad = 640, 210, 42
    max_n = float(sub["envios"].max())
    gains = (sub["aciertos"] * premio - sub["envios"] * costo) / 1e6
    y_min = min(0.0, float(gains.min()))
    y_max = max(1.0, float(gains.max())) * 1.08

    partes = [f"<svg viewBox='0 0 {w} {h}' class='chart'>"]
    partes.append(f"<line x1='{pad}' y1='{h-28}' x2='{w-16}' y2='{h-28}' stroke='#cbd5e1'/>")
    partes.append(f"<line x1='{pad}' y1='14' x2='{pad}' y2='{h-28}' stroke='#cbd5e1'/>")
    for est in ESTR:
        d = sub[sub["estrategia"] == est].sort_values("envios")
        if len(d) == 0:
            continue
        pts = []
        for _, r in d.iterrows():
            x = pad + (float(r["envios"]) / max_n) * (w - pad - 16)
            g = (float(r["aciertos"]) * premio - float(r["envios"]) * costo) / 1e6
            y = (h - 28) - ((g - y_min) / max(1e-9, y_max - y_min)) * (h - 44)
            pts.append(f"{x:.1f},{y:.1f}")
        partes.append(f"<polyline fill='none' stroke='{colores.get(est, '#0f172a')}' stroke-width='2.4' points='{' '.join(pts)}'/>")
    partes.append(f"<text x='{pad+6}' y='24' font-size='11' fill='#334155'>Mes {mes} · Ganancia (M) vs envíos (máx {y_max/1.08:.1f} M)</text>")
    partes.append(f"<text x='{w-230}' y='24' font-size='11' fill='#1d4ed8'>— Reentrenado</text>")
    partes.append(f"<text x='{w-115}' y='24' font-size='11' fill='#64748b'>— Fijo 2019</text>")
    partes.append("</svg>")
    return "".join(partes)


def escribir_reporte_v2(inst) -> Path:
    """Genera reporte.html acumulativo con dos vistas: Negocio y Data Science / Operación."""
    d = inst.dir
    reg = pd.read_csv(d / "registro_meses.csv") if (d / "registro_meses.csv").exists() else pd.DataFrame()
    res = pd.read_csv(d / "resultados_maduros.csv") if (d / "resultados_maduros.csv").exists() else pd.DataFrame()
    ale = pd.read_csv(d / "alertas_calidad.csv") if (d / "alertas_calidad.csv").exists() else pd.DataFrame()
    cur = pd.read_csv(d / "curvas.csv") if (d / "curvas.csv").exists() else pd.DataFrame()

    # KPIs de negocio sobre la campaña entregada (estrategia campeona de cada mes)
    gan_acum = 0.0
    techo_acum = 0.0
    aciertos_acum = 0
    envios_acum = 0
    n_maduros = 0
    tabla_negocio = pd.DataFrame()

    if len(reg) > 0 and len(res) > 0:
        camp_mes = reg[["foto_mes", "campeon", "variables_anuladas", "seg_total"]].drop_duplicates("foto_mes")
        entregada = res.merge(camp_mes, left_on=["foto_mes", "estrategia"], right_on=["foto_mes", "campeon"], how="inner")
        if len(entregada) > 0:
            n_maduros = len(entregada)
            gan_acum = float(entregada["ganancia"].sum()) / 1e6
            techo_acum = float(entregada["ganancia_techo"].sum()) / 1e6
            aciertos_acum = int(entregada["aciertos"].sum())
            envios_acum = int(entregada["envios"].sum())
            tabla_negocio = entregada[
                ["foto_mes", "estrategia", "clientes", "baja2", "envios", "aciertos", "ganancia_M", "techo_M", "pct_techo", "lift", "variables_anuladas"]
            ].copy()

    pct_techo_acum = (100.0 * gan_acum / techo_acum) if techo_acum > 0 else 0.0
    ultimo_svg = ""
    if len(cur) > 0:
        ultimo_svg = _curva_svg(cur, int(cur["foto_mes"].max()), inst.cfg["premio"], inst.cfg["costo"])

    # Comparación DS entre estrategias con las 3 medidas obligatorias
    resumen_ds = pd.DataFrame()
    if len(res) > 0:
        resumen_ds = (
            res.groupby("estrategia", as_index=False)
            .agg(
                meses=("foto_mes", "count"),
                gan_publicada_M=("ganancia_M", "sum"),
                gan_4500_M=("ganancia_ref_M", "sum"),
                banda_media_M=("banda_M", "mean"),
                techo_M=("techo_M", "sum"),
                auc_medio=("auc", "mean"),
            )
            .round(3)
        )

    max_seg = float(reg["seg_total"].max()) if len(reg) and "seg_total" in reg else 0.0
    n_alertas = len(ale) if len(ale) else 0

    body = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Reporte Churn Pipeline v2</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 20px 28px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 20px; }}
  header p {{ margin: 0; color: #94a3b8; font-size: 13px; }}
  .tabs {{ display: flex; gap: 8px; padding: 14px 28px 0; background: #e2e8f0; }}
  .tab {{ padding: 10px 18px; border: none; background: #cbd5e1; color: #1e293b; font-weight: 600; border-radius: 8px 8px 0 0; cursor: pointer; }}
  .tab.active {{ background: #f8fafc; color: #1d4ed8; }}
  main {{ padding: 24px 28px; max-width: 1200px; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
  h2 {{ margin: 0 0 12px; font-size: 16px; color: #1e293b; }}
  .tbl-wrap {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 9px; text-align: right; white-space: nowrap; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
  .chart {{ width: 100%; max-width: 720px; height: auto; }}
  .muted {{ color: #64748b; font-size: 13px; }}
</style>
</head>
<body>
<header>
  <h1>Seguimiento del Pipeline Productivo de Churn · v2</h1>
  <p>Política: {html.escape(str(inst.cfg['politica']))} · Selector: {html.escape(str(inst.cfg['selector_campeon']))} · Semillas: {inst.cfg['semillas']} · Peso BAJA+2: {inst.cfg['peso_baja2']} · Meses procesados: {len(reg)}</p>
</header>
<div class="tabs">
  <button class="tab active" onclick="showTab('negocio', this)">Vista Negocio</button>
  <button class="tab" onclick="showTab('ds', this)">Vista Data Science y Operación</button>
</div>
<main>
  <section id="negocio" class="panel active">
    <div class="kpis">
      <div class="kpi"><div class="lbl">Ganancia acumulada ({n_maduros} m)</div><div class="val">${gan_acum:,.1f} M</div></div>
      <div class="kpi"><div class="lbl">% del techo capturado</div><div class="val">{pct_techo_acum:.1f} %</div></div>
      <div class="kpi"><div class="lbl">BAJA+2 retenibles acertados</div><div class="val">{aciertos_acum:,} / {envios_acum:,}</div></div>
      <div class="kpi"><div class="lbl">Mes más lento (límite {inst.cfg['limite_seg']} s)</div><div class="val">{max_seg:.0f} s</div></div>
    </div>
    <div class="card">
      <h2>Campaña entregada mes a mes (resultados maduros a t+2)</h2>
      {_tabla_html(tabla_negocio)}
    </div>
    <div class="card">
      <h2>Curva de ganancia del último mes maduro</h2>
      {ultimo_svg or "<p class='muted'>Aún no hay meses con clase madura.</p>"}
    </div>
  </section>
  <section id="ds" class="panel">
    <div class="card">
      <h2>Comparación de estrategias (las tres medidas: publicado, corte {inst.cfg['k_referencia_reporte']} y banda 3.000–6.000)</h2>
      {_tabla_html(resumen_ds)}
    </div>
    <div class="card">
      <h2>Detalle mensual por estrategia</h2>
      {_tabla_html(res, ['foto_mes','estrategia','envios','aciertos','ganancia_M','ganancia_ref_M','banda_M','techo_M','pct_techo','auc'] if len(res) else None)}
    </div>
    <div class="card">
      <h2>Registro operativo (tiempos, respaldos y avisos de ingesta)</h2>
      {_tabla_html(reg, ['foto_mes','clientes','variables_anuladas','campeon','motivo_campeon','envios','motivo_envios','arboles','seg_total','en_plazo','avisos_entrada','respaldos'] if len(reg) else None)}
    </div>
    <div class="card">
      <h2>Alertas de calidad ({n_alertas} totales; últimas 60)</h2>
      {_tabla_html(ale.tail(60) if len(ale) else ale)}
    </div>
  </section>
</main>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}
</script>
</body>
</html>"""

    destino = d / "reporte.html"
    tmp = d / "reporte.html.tmp"
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, destino)
    return destino
