# -*- coding: utf-8 -*-
"""
Sistema Experto de Machine Learning para la Clasificación de la Flor Iris
=========================================================================
Proyecto académico de Ingeniería de Software.
Universidad Autónoma del Estado de Hidalgo (UAEH).

Equipo de desarrollo:
- Garcia Rosales Alejandro

Módulo de rutas: configura las rutas Flask y orquesta las capas de datos,
modelos, explicabilidad y clustering.
"""

import traceback

from flask import jsonify, redirect, render_template, request, url_for

from config import app, ALGORITMO_ID3, ALGORITMO_KNN
from datos import (
    calcular_estadisticas_dataset,
    listar_modelos_disponibles,
    obtener_datos_muestra,
)
from ml import entrenar_y_evaluar
from explicabilidad import clasificar_muestra
from clustering import calcular_clustering


# ---------------------------------------------------------------------
# Rutas de la aplicación web
# ---------------------------------------------------------------------
@app.route("/")
def inicio():
    """Punto de entrada principal: redirige a la vista de entrenamiento."""
    return redirect(url_for("entrenamiento"))


@app.route("/explorador", methods=["GET"])
def explorador():
    """Gestiona la vista de análisis exploratorio de datos (estilo WEKA)."""
    try:
        estadisticas = calcular_estadisticas_dataset()
        return render_template("explorador.html", estadisticas=estadisticas)
    except Exception as error:
        traceback.print_exc()
        return (
            render_template(
                "explorador.html",
                estadisticas=None,
                error=f"Error al analizar el dataset: {str(error)}",
            ),
            500,
        )


@app.route("/entrenamiento", methods=["GET", "POST"])
def entrenamiento():
    """Ruta principal: entrenamiento y evaluación de modelos ML."""
    if request.method == "POST":
        try:
            algoritmo = request.form.get("algoritmo", "").strip().upper()
            holdout = request.form.get("holdout", "").strip()
            if algoritmo not in (ALGORITMO_ID3, ALGORITMO_KNN):
                raise ValueError("Algoritmo de clasificación no válido.")
            resultado = entrenar_y_evaluar(algoritmo, holdout)
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify(resultado)
            return render_template(
                "entrenamiento.html", imagen_arbol=resultado.get("imagen_arbol")
            )
        except Exception as error:
            traceback.print_exc()
            return (
                jsonify({"error": f"Error al entrenar el modelo: {str(error)}"}),
                500,
            )
    return render_template("entrenamiento.html")


@app.route("/clustering")
def clustering():
    """Gestiona la vista de clustering no supervisado."""
    return render_template("clustering.html")


@app.route("/clustering/datos", methods=["GET"])
def clustering_datos():
    """Devuelve el JSON del análisis de clustering no supervisado."""
    try:
        resultado = calcular_clustering()
        return jsonify(resultado)
    except Exception as error:
        traceback.print_exc()
        return (
            jsonify({"error": f"Error al calcular el clustering: {str(error)}"}),
            500,
        )


@app.route("/clasificacion", methods=["GET", "POST"])
def clasificacion():
    """Ruta de inferencia: clasificación de nuevas muestras florales."""
    if request.method == "POST":
        try:
            medidas = obtener_datos_muestra(request.form)
            nombre_modelo = request.form.get("modelo", "").strip()
            if not nombre_modelo:
                raise ValueError("Debe seleccionar un modelo entrenado.")
            resultado = clasificar_muestra(medidas, nombre_modelo)
            return jsonify(resultado)
        except Exception as error:
            traceback.print_exc()
            return (
                jsonify({"error": f"Error al clasificar la muestra: {str(error)}"}),
                500,
            )
    return render_template(
        "clasificacion.html", modelos=listar_modelos_disponibles()
    )


# ---------------------------------------------------------------------
# Punto de ejecución principal
# ---------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)

    