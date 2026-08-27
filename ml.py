# -*- coding: utf-8 -*-
"""
Capa de modelos: fábrica de clasificadores, entrenamiento, evaluación,
curva de aprendizaje, persistencia en disco y visualización del árbol ID3.
"""

import base64
import io
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, learning_curve, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

from config import (
    ALGORITMO_ID3,
    ALGORITMO_KNN,
    CANTIDAD_TAMANOS_CURVA,
    NOMBRES_CARACTERISTICAS,
    NOMBRES_CLASES,
    BASE_DIR,
)
from datos import cargar_base_conocimiento, validar_holdout

MAX_MODELOS_POR_ALGORITMO = 5


def crear_modelo(algoritmo):
    """Instancia el clasificador correspondiente al algoritmo indicado.

    Args:
        algoritmo (str): Nombre del algoritmo ('ID3' o 'KNN').

    Returns:
        object: Clasificador de scikit-learn listo para entrenarse.

    Raises:
        ValueError: Si el algoritmo no es soportado.
    """
    if algoritmo == ALGORITMO_ID3:
        return DecisionTreeClassifier(criterion="entropy", random_state=42)
    if algoritmo == ALGORITMO_KNN:
        return KNeighborsClassifier(n_neighbors=3)
    raise ValueError("Algoritmo de clasificación no soportado.")


def _prefijo_modelo(algoritmo):
    """Devuelve el nombre base del archivo para un algoritmo dado."""
    return "ID3" if algoritmo == ALGORITMO_ID3 else "KNN"


def determinar_siguiente_numero_modelo(algoritmo):
    """Calcula el siguiente número de archivo para el algoritmo indicado.

    Escanea el directorio en busca de archivos {ALGO}.joblib.N y
    devuelve el siguiente número disponible (1 a MAX_MODELOS_POR_ALGORITMO).
    Si ya existen 5 archivos, sobreescribe el más viejo (FIFO circular).

    Args:
        algoritmo (str): 'ID3' o 'KNN'.

    Returns:
        tuple: (numero, ya_existia) donde numero es el ítem a guardar
        y ya_existia es True si ese archivo ya existía en disco.
    """
    base = _prefijo_modelo(algoritmo)
    patron = base + ".joblib."
    existentes = []

    for archivo in os.listdir(BASE_DIR):
        if archivo.startswith(patron):
            try:
                numero_str = archivo[len(patron):]
                existentes.append(int(numero_str))
            except ValueError:
                pass

    existentes.sort()

    if len(existentes) < MAX_MODELOS_POR_ALGORITMO:
        siguiente = len(existentes) + 1
    else:
        menor_tiempo = float("inf")
        siguiente = 1
        for numero in existentes:
            ruta = os.path.join(BASE_DIR, f"{base}.joblib.{numero}")
            tiempo = os.path.getmtime(ruta)
            if tiempo < menor_tiempo:
                menor_tiempo = tiempo
                siguiente = numero

    nombre_archivo = f"{base}.joblib.{siguiente}"
    ya_existia = os.path.exists(os.path.join(BASE_DIR, nombre_archivo))
    return siguiente, ya_existia


def calcular_curva_aprendizaje(modelo, caracteristicas, etiquetas):
    """Calcula la curva de aprendizaje del modelo con cinco tamaños de set.

    Args:
        modelo: Clasificador de scikit-learn ya entrenado.
        caracteristicas (numpy.ndarray): Matriz de características.
        etiquetas (numpy.ndarray): Arreglo de etiquetas.

    Returns:
        dict: Tamaños evaluados y exactitudes medias de entrenamiento y prueba.
    """
    tamanos, puntajes_entrenamiento, puntajes_prueba = learning_curve(
        modelo,
        caracteristicas,
        etiquetas,
        train_sizes=np.linspace(0.1, 1.0, CANTIDAD_TAMANOS_CURVA),
        cv=5,
        scoring="accuracy",
        random_state=42,
    )
    return {
        "tamanos": [int(tamano) for tamano in tamanos],
        "exactitud_entrenamiento": [
            round(float(np.mean(fila)), 4) for fila in puntajes_entrenamiento
        ],
        "exactitud_prueba": [
            round(float(np.mean(fila)), 4) for fila in puntajes_prueba
        ],
    }


def guardar_modelo(modelo, nombre_archivo):
    """Persiste un modelo entrenado en disco rígido mediante joblib."""
    ruta = os.path.join(BASE_DIR, nombre_archivo)
    joblib.dump(modelo, ruta)


def guardar_metadata_modelo(nombre_archivo, metadata):
    """Guarda metadatos del modelo (cross-val, parámetros) en un JSON."""
    ruta = os.path.join(BASE_DIR, nombre_archivo + ".meta.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def cargar_metadata_modelo(nombre_archivo):
    """Carga metadatos del modelo desde el JSON. Devuelve dict vacío si no existe."""
    ruta = os.path.join(BASE_DIR, nombre_archivo + ".meta.json")
    if not os.path.exists(ruta):
        return {}
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


def cargar_modelo(nombre_archivo):
    """Carga un modelo previamente entrenado desde el disco rígido.

    Raises:
        FileNotFoundError: Si el archivo .joblib no existe.
    """
    ruta = os.path.join(BASE_DIR, nombre_archivo)
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            "El modelo seleccionado no existe. Entrene un modelo primero."
        )
    return joblib.load(ruta)


def generar_imagen_arbol(modelo, nombre_columnas):
    """Renderiza el árbol de decisión en memoria RAM y lo devuelve en Base64.

    Args:
        modelo (DecisionTreeClassifier): Árbol ya entrenado.
        nombre_columnas (list): Nombres de las características del CSV.

    Returns:
        str: Imagen PNG codificada en Base64 (data URI).
    """
    nombre_clases = [NOMBRES_CLASES[int(c)] for c in modelo.classes_]
    plt.figure(figsize=(14, 8))
    plot_tree(
        modelo,
        feature_names=nombre_columnas,
        class_names=nombre_clases,
        filled=True,
        rounded=True,
        fontsize=10,
    )
    plt.tight_layout()
    imagen = io.BytesIO()
    plt.savefig(imagen, format="png", transparent=True, dpi=110)
    imagen.seek(0)
    arbol_base64 = base64.b64encode(imagen.getvalue()).decode("utf8")
    plt.close()
    return arbol_base64


def entrenar_y_evaluar(algoritmo, proporcion_holdout):
    """Entrena, evalúa y persiste el modelo seleccionado.

    Args:
        algoritmo (str): Algoritmo de clasificación a utilizar.
        proporcion_holdout (str): Proporción de partición de los datos.

    Returns:
        dict: Métricas, matriz de confusión, curva de aprendizaje y metadatos.
    """
    caracteristicas, etiquetas = cargar_base_conocimiento()
    fraccion_prueba = validar_holdout(proporcion_holdout)

    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        caracteristicas,
        etiquetas,
        test_size=fraccion_prueba,
        shuffle=True,
        stratify=etiquetas,
    )

    modelo = crear_modelo(algoritmo)
    modelo.fit(x_entrenamiento, y_entrenamiento)

    predicciones = modelo.predict(x_prueba)
    exactitud = accuracy_score(y_prueba, predicciones)
    f1_score_macro = f1_score(y_prueba, predicciones, average="macro")
    matriz_confusion = confusion_matrix(y_prueba, predicciones)

    cv_scores = cross_val_score(modelo, caracteristicas, etiquetas, cv=5, scoring="accuracy")
    exactitud_cv_media = float(np.mean(cv_scores))
    exactitud_cv_std = float(np.std(cv_scores))

    curva_aprendizaje = calcular_curva_aprendizaje(
        modelo, caracteristicas, etiquetas
    )
    reporte_crudos = classification_report(
        y_prueba, predicciones, output_dict=True
    )
    reporte_clases = {}
    for clave, valor in reporte_crudos.items():
        if clave.isdigit():
            reporte_clases[NOMBRES_CLASES[int(clave)]] = valor
        else:
            reporte_clases[clave] = valor

    numero, ya_existia = determinar_siguiente_numero_modelo(algoritmo)
    nombre_archivo = f"{_prefijo_modelo(algoritmo)}.joblib.{numero}"
    guardar_modelo(modelo, nombre_archivo)

    metadata = {
        "algoritmo": algoritmo,
        "exactitud_cv_media": round(exactitud_cv_media, 4),
        "exactitud_cv_std": round(exactitud_cv_std, 4),
        "exactitud_holdout": round(float(exactitud), 4),
        "f1_score": round(float(f1_score_macro), 4),
    }
    if algoritmo == ALGORITMO_ID3:
        metadata["profundidad_arbol"] = int(modelo.get_depth())
        metadata["hojas_arbol"] = int(modelo.get_n_leaves())
        metadata["importancia_variables"] = {
            nombre_columna: round(float(importancia), 4)
            for nombre_columna, importancia in zip(
                NOMBRES_CARACTERISTICAS, modelo.feature_importances_
            )
        }
    elif algoritmo == ALGORITMO_KNN:
        metadata["n_neighbors"] = int(modelo.n_neighbors)
        metadata["weights"] = modelo.weights
        metadata["metrica_distancia"] = str(modelo.metric)
    guardar_metadata_modelo(nombre_archivo, metadata)

    parametros = {}
    if algoritmo == ALGORITMO_ID3:
        parametros = {
            "criterion": getattr(modelo, "criterion", "gini"),
            "max_depth": getattr(modelo, "max_depth", "None"),
            "min_samples_split": getattr(modelo, "min_samples_split", 2),
            "min_samples_leaf": getattr(modelo, "min_samples_leaf", 1),
        }
    elif algoritmo == ALGORITMO_KNN:
        parametros = {
            "n_neighbors": getattr(modelo, "n_neighbors", 5),
            "weights": getattr(modelo, "weights", "uniform"),
            "metric": getattr(modelo, "metric", "minkowski"),
            "p": getattr(modelo, "p", 2),
        }

    respuesta = {
        "algoritmo": algoritmo,
        "holdout": proporcion_holdout,
        "exactitud": round(float(exactitud), 4),
        "f1_score": round(float(f1_score_macro), 4),
        "exactitud_cv_media": round(exactitud_cv_media, 4),
        "exactitud_cv_std": round(exactitud_cv_std, 4),
        "matriz_confusion": matriz_confusion.tolist(),
        "nombres_clases": NOMBRES_CLASES,
        "curva_aprendizaje": curva_aprendizaje,
        "modelo_guardado": nombre_archivo,
        "numero_modelo": numero,
        "fue_sobrescrito": ya_existia,
        "total_filas": int(len(caracteristicas)),
        "filas_entrenamiento": int(len(x_entrenamiento)),
        "filas_prueba": int(len(x_prueba)),
        "reporte_clases": reporte_clases,
        "parametros": parametros,
    }

    if algoritmo == ALGORITMO_ID3:
        respuesta["importancia_variables"] = {
            nombre_columna: round(float(importancia), 4)
            for nombre_columna, importancia in zip(
                NOMBRES_CARACTERISTICAS, modelo.feature_importances_
            )
        }
        respuesta["imagen_arbol"] = generar_imagen_arbol(
            modelo, NOMBRES_CARACTERISTICAS
        )

    return respuesta
