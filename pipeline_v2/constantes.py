"""Constantes de negocio, esquemas y configuración por defecto del pipeline v2."""

ID = "numero_de_cliente"
MES = "foto_mes"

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
    "trx_canales": (
        "suma",
        [
            "chomebanking_transacciones",
            "cmobile_app_trx",
            "ccajas_transacciones",
            "catm_trx",
            "catm_trx_other",
            "ctarjeta_debito_transacciones",
        ],
    ),
}

RATIOS = {
    "tc_uso_limite": ("tc_saldo_total", "tc_limite_total", False),
    "tc_consumo_limite": ("tc_consumo_total", "tc_limite_total", False),
    "tc_pagominimo_saldo": ("tc_pagominimo_total", "tc_saldo_total", False),
    "saldo_sobre_payroll": ("mcuentas_saldo", "payroll_total", False),
    "comisiones_sobre_saldo": ("mcomisiones", "mcuentas_saldo", True),
}

H_NEGOCIO = [
    "tc_saldo_total",
    "tc_consumo_total",
    "payroll_total",
    "trx_canales",
    "saldo_sobre_payroll",
]

SUF = ["_lag1", "_lag2", "_d1", "_d2", "_avg6", "_min6", "_max6", "_slope6"]
ESTR = ["lgbm_reentrenado", "lgbm_fijo"]
PASO_CURVA = 250
BANDA_EVAL = (3000, 6000)

# Variables estables de alta correlación mes a mes usadas para detectar columnas mezcladas entre clientes
VARS_MEZCLA = ["cliente_edad", "cliente_antiguedad", "mcaja_ahorro", "ctrx_quarter"]

DEFAULT_CONFIG = {
    "version": "v2",
    "semillas": 3,
    "hilos": 0,
    "arboles": 300,
    "tasa_aprendizaje": 0.05,
    "hojas": 63,
    "min_por_hoja": 100,
    "fraccion_variables": 0.5,
    "lambda_l2": 50.0,
    "max_bin": 63,
    "fraccion_continua": 0.2,
    "peso_baja2": 1.0,
    "ventana_meses": 12,
    "arboles_minimos": 60,
    "limite_seg": 900,
    "reserva_seg": 150,
    "calidad_activa": True,
    "anular_cardinalidad": False,
    "puente_rotas": False,
    "reentrenar": True,
    "politica": "porcentaje_fijo",
    "k_fijo": 4500,
    "k_referencia_reporte": 4500,
    "baja1_alpha": 0.5,
    "baja1_min_factor": 0.70,
    "baja1_max_factor": 1.35,
    "adaptativa_delta_max": 0.005,
    "selector_campeon": "histeresis",
    "min_meses_maduros_campeon": 2,
    "margen_histeresis_M": 2.0,
    "premio": 1100000.0,
    "costo": 27500.0,
    "fijo_desde": 201903,
    "fijo_hasta": 201910,
}
