# -*- coding: utf-8 -*-
"""
Configuración central del Sistema Experto ML.
Define Flask app, constantes del sistema, rutas de archivos y variables de entorno.
"""

import os

from dotenv import load_dotenv
from flask import Flask

# Carga las variables de entorno definidas en el archivo .env
load_dotenv()

# Flask app
app = Flask(__name__)

# ---------------------------------------------------------------------
# Constantes globales del sistema
# ---------------------------------------------------------------------
ALGORITMO_ID3 = "ID3"
ALGORITMO_KNN = "KNN"

HOLDOUT_70_30 = "70/30"
HOLDOUT_90_10 = "90/10"

MODELO_LLM_GROQ = "openai/gpt-oss-120b"
CANTIDAD_TAMANOS_CURVA = 5

NOMBRES_CARACTERISTICAS = [
    "Longitud del sépalo (cm)",
    "Ancho del sépalo (cm)",
    "Longitud del pétalo (cm)",
    "Ancho del pétalo (cm)",
]

NOMBRES_CLASES = ["Setosa", "Versicolor", "Virginica"]

CAMPOS_FORMULARIO = [
    "longitud_sepalo",
    "ancho_sepalo",
    "longitud_petalo",
    "ancho_petalo",
]

# ---------------------------------------------------------------------
# Fuente Única de Verdad: archivo físico fisheriris.csv
# ---------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CSV_PATH = os.path.join(BASE_DIR, "fisheriris.csv")
COLUMNA_OBJETIVO = "species"

COLUMNAS_ESTANDARIZADAS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]

RANGO_K_CLUSTERING = range(1, 11)
