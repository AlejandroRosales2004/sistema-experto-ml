# -*- coding: utf-8 -*-
"""
Capa de datos: lectura del CSV fisheriris.csv, estadísticas descriptivas,
validación de hold-out y utilidades de entrada/salida de datos.
"""

import os
import re

import numpy as np
import pandas as pd

from config import (
    CAMPOS_FORMULARIO,
    CSV_PATH,
    COLUMNAS_ESTANDARIZADAS,
    COLUMNA_OBJETIVO,
    HOLDOUT_70_30,
    HOLDOUT_90_10,
    app,
)


def leer_archivo_fisico():
    """Lee estrictamente el archivo CSV local del usuario.

    Validación de existencia con mensaje claro que muestra la ruta
    absoluta; nunca se generan datos en memoria ni se usan rutas
    relativas simples.

    Returns:
        pandas.DataFrame: Contenido completo de fisheriris.csv con
        cabeceras normalizadas (sin unidades redundantes).

    Raises:
        FileNotFoundError: Si el archivo físico no existe en CSV_PATH.
        ValueError: Si la estructura del CSV no es de 5 columnas.
    """
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"No se encontró el archivo físico en: {CSV_PATH}"
        )
    df = pd.read_csv(CSV_PATH)

    if len(df.columns) != len(COLUMNAS_ESTANDARIZADAS):
        raise ValueError(
            "La estructura de fisheriris.csv no coincide con la esperada: "
            f"se esperan {len(COLUMNAS_ESTANDARIZADAS)} columnas "
            f"({', '.join(COLUMNAS_ESTANDARIZADAS)}) y se encontraron "
            f"{len(df.columns)}."
        )
    df.columns = COLUMNAS_ESTANDARIZADAS
    return df


_marco_fisico = leer_archivo_fisico()
_COLUMNAS_NUMERICAS = [
    columna
    for columna in _marco_fisico.columns
    if columna != COLUMNA_OBJETIVO
]
_ETIQUETAS_CLASES = sorted(_marco_fisico[COLUMNA_OBJETIVO].unique().tolist())


def cargar_base_conocimiento():
    """Carga el conjunto Iris desde el archivo físico fisheriris.csv.

    Returns:
        tuple: matriz de características y arreglo de etiquetas codificadas.
    """
    marco_datos = cargar_marco_datos()
    caracteristicas = marco_datos.drop(columns=["Clase"]).to_numpy(dtype=float)
    codificador = {
        nombre_clase: indice
        for indice, nombre_clase in enumerate(_ETIQUETAS_CLASES)
    }
    etiquetas = marco_datos["Clase"].map(codificador).to_numpy()
    return caracteristicas, etiquetas


def cargar_marco_datos():
    """Construye un DataFrame con el archivo físico fisheriris.csv.

    Returns:
        pandas.DataFrame: Instancias con las características y la clase.
    """
    marco_datos = leer_archivo_fisico()
    marco_datos = marco_datos.rename(columns={COLUMNA_OBJETIVO: "Clase"})
    return marco_datos


def calcular_estadisticas_dataset():
    """Calcula estadísticas descriptivas del dataset (estilo WEKA).

    Returns:
        dict: Estadísticas por atributo, distribución de clases y metadatos.
    """
    marco_datos = cargar_marco_datos()
    descripcion = marco_datos[_COLUMNAS_NUMERICAS].describe()

    atributos = []
    for nombre in _COLUMNAS_NUMERICAS:
        fila = descripcion[nombre]
        atributos.append(
            {
                "nombre": nombre,
                "minimo": round(float(fila["min"]), 4),
                "maximo": round(float(fila["max"]), 4),
                "media": round(float(fila["mean"]), 4),
                "desviacion_estandar": round(float(fila["std"]), 4),
            }
        )

    distribucion = (
        marco_datos["Clase"].value_counts().sort_index().to_dict()
    )

    return {
        "atributos": atributos,
        "distribucion_clases": distribucion,
        "total_instancias": int(len(marco_datos)),
        "total_atributos": len(_COLUMNAS_NUMERICAS),
        "total_clases": len(_ETIQUETAS_CLASES),
    }


def validar_holdout(proporcion_holdout):
    """Traduce la proporción de hold-out a la fracción de prueba.

    Args:
        proporcion_holdout (str): Valor seleccionado ('70/30' o '90/10').

    Returns:
        float: Fracción del conjunto de prueba.

    Raises:
        ValueError: Si la proporción no es válida.
    """
    if proporcion_holdout == HOLDOUT_70_30:
        return 0.30
    if proporcion_holdout == HOLDOUT_90_10:
        return 0.10
    raise ValueError("Proporción de hold-out no válida.")


def obtener_datos_muestra(formulario):
    """Extrae y valida las cuatro medidas florales del formulario.

    Args:
        formulario: Objeto de formulario de Flask (request.form).

    Returns:
        numpy.ndarray: Arreglo bidimensional con la muestra (1 x 4).
    """
    valores = {}
    for nombre_campo in CAMPOS_FORMULARIO:
        valor_crudo = formulario.get(nombre_campo, "").strip()
        try:
            numero = float(valor_crudo)
        except ValueError:
            raise ValueError(
                "El campo correspondiente a la medida floral debe ser numérico."
            )
        if numero <= 0:
            raise ValueError("Las medidas florales deben ser mayores que cero.")
        valores[nombre_campo] = numero
    return np.array(
        [[
            valores["longitud_sepalo"],
            valores["ancho_sepalo"],
            valores["longitud_petalo"],
            valores["ancho_petalo"],
        ]]
    )


def listar_modelos_disponibles():
    """Lista los archivos .joblib numerados ({ALGO}.joblib.{N}).

    Solo incluye modelos con el formato: ID3.joblib.1, KNN.joblib.3, etc.

    Returns:
        list: Nombres de los modelos entrenados disponibles, ordenados.
    """
    patron = re.compile(r"^(ID3|KNN)\.joblib\.\d+$")
    modelos = [
        archivo
        for archivo in os.listdir(app.root_path)
        if patron.match(archivo)
    ]
    return sorted(modelos, key=lambda m: (m.split(".")[0], int(m.split(".")[-1])))
