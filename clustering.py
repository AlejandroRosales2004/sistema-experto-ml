# -*- coding: utf-8 -*-
"""
Capa de clustering: aprendizaje no supervisado con K-Means y PCA.
Calcula el K óptimo mediante el método del codo y proyecta los datos en 2D.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import RANGO_K_CLUSTERING
from datos import cargar_marco_datos


def calcular_k_optimo(wcss):
    """Determina el K óptimo con el método del codo (distancia a la recta).

    Args:
        wcss (list): Inercia WCSS para K = 1 hasta K = N.

    Returns:
        int: Número óptimo de clústeres (el codo del gráfico).
    """
    k_valores = np.arange(1, len(wcss) + 1)
    puntos = np.column_stack((k_valores, np.asarray(wcss, dtype=float)))
    primero, ultimo = puntos[0], puntos[-1]
    vector_recta = ultimo - primero
    producto_cruz = vector_recta[0] * (primero[1] - puntos[:, 1]) - vector_recta[1] * (primero[0] - puntos[:, 0])
    distancias = np.abs(producto_cruz) / np.linalg.norm(vector_recta)
    return int(k_valores[np.argmax(distancias)])


def calcular_clustering():
    """Ejecuta el flujo completo de clustering no supervisado.

    Returns:
        dict: Inercia WCSS, K óptimo y puntos PCA con su clúster.
    """
    marco_datos = cargar_marco_datos()
    caracteristicas = marco_datos.drop(columns=["Clase"]).to_numpy(dtype=float)

    escalados = StandardScaler().fit_transform(caracteristicas)

    wcss = []
    for k in RANGO_K_CLUSTERING:
        modelo_k = KMeans(n_clusters=k, n_init=10, random_state=42)
        modelo_k.fit(escalados)
        wcss.append(float(modelo_k.inertia_))

    k_optimo = calcular_k_optimo(wcss)

    proyeccion_pca = PCA(n_components=2).fit_transform(escalados)
    modelo_final = KMeans(n_clusters=k_optimo, n_init=10, random_state=42)
    asignaciones = modelo_final.fit_predict(escalados)

    puntos_pca = [
        {
            "x": float(coordenada_x),
            "y": float(coordenada_y),
            "cluster": int(cluster),
        }
        for (coordenada_x, coordenada_y), cluster in zip(
            proyeccion_pca, asignaciones
        )
    ]

    return {
        "wcss": wcss,
        "k_valores": list(RANGO_K_CLUSTERING),
        "k_optimo": k_optimo,
        "puntos_pca": puntos_pca,
    }
