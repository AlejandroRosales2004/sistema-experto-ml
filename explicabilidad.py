# -*- coding: utf-8 -*-
"""
Capa de explicabilidad: motor lógico del árbol ID3 y generación del
dictamen botánico mediante el LLM de Groq (system/user prompt).
"""

import os

from groq import Groq
from sklearn.tree import DecisionTreeClassifier

from config import MODELO_LLM_GROQ, NOMBRES_CARACTERISTICAS, NOMBRES_CLASES
from ml import cargar_modelo, cargar_metadata_modelo


def extraer_ruta_logica(modelo, muestra):
    """Traduce a texto legible la ruta de decisión seguida por un árbol ID3.

    Args:
        modelo: Clasificador DecisionTreeClassifier entrenado.
        muestra (numpy.ndarray): Valores de la muestra (1 x 4).

    Returns:
        str: Ruta lógica matemática formateada como texto.
    """
    arbol = modelo.tree_
    nodo_actual = 0
    pasos = []

    while arbol.children_left[nodo_actual] != arbol.children_right[nodo_actual]:
        indice_caracteristica = int(arbol.feature[nodo_actual])
        umbral = arbol.threshold[nodo_actual]
        valor_muestra = muestra[indice_caracteristica]
        nombre_caracteristica = NOMBRES_CARACTERISTICAS[indice_caracteristica]

        if valor_muestra <= umbral:
            pasos.append(
                f"nodo {nodo_actual}: {nombre_caracteristica} = {valor_muestra:.2f} "
                f"cm <= umbral {umbral:.2f} -> rama izquierda"
            )
            nodo_actual = int(arbol.children_left[nodo_actual])
        else:
            pasos.append(
                f"nodo {nodo_actual}: {nombre_caracteristica} = {valor_muestra:.2f} "
                f"cm > umbral {umbral:.2f} -> rama derecha"
            )
            nodo_actual = int(arbol.children_right[nodo_actual])

    clase_final = NOMBRES_CLASES[int(arbol.value[nodo_actual].argmax())]
    pasos.append(f"hoja {nodo_actual}: clase final = {clase_final}")
    return " -> ".join(pasos)


def crear_cliente_groq():
    """Instancia el cliente de Groq usando la clave del archivo .env.

    Raises:
        RuntimeError: Si la variable GROQ_API_KEY no está configurada.
    """
    clave_api = os.getenv("GROQ_API_KEY")
    if not clave_api or clave_api == "escriba_aqui_su_clave_de_api":
        raise RuntimeError(
            "La variable GROQ_API_KEY no está configurada en el archivo .env."
        )
    return Groq(api_key=clave_api)


def construir_prompt(longitud_sepalo, ancho_sepalo, longitud_petalo, ancho_petalo, clase_predicha, certeza_porcentaje, modelo_nombre, ruta_logica=None, probabilidades=None, metadata_modelo=None):
    """Construye el system prompt y el user prompt para el LLM de Groq.

    Args:
        longitud_sepalo (float): Longitud del sépalo en centímetros.
        ancho_sepalo (float): Ancho del sépalo en centímetros.
        longitud_petalo (float): Longitud del pétalo en centímetros.
        ancho_petalo (float): Ancho del pétalo en centímetros.
        clase_predicha (str): Clase determinada por el modelo.
        certeza_porcentaje (float): Confianza del modelo (0-100).
        modelo_nombre (str): Nombre del algoritmo utilizado (ID3 o KNN).
        ruta_logica (str|None): Ruta de decisión del árbol ID3 (solo si aplica).
        probabilidades (dict|None): Probabilidad por clase en formato {"Setosa": 98.5, ...}.
        metadata_modelo (dict|None): Métricas reales del modelo (CV accuracy, etc.).

    Returns:
        tuple: (system_prompt, user_prompt) como cadenas de texto.
    """
    sistema_experto = (
        "Eres un botánico experto y docente universitario especializado en "
        "la taxonomía del género Iris. Tu rol es interpretar los resultados "
        "de un sistema de Machine Learning y explicarlos a un estudiante de "
        "ingeniería.\n\n"
        "REGLAS ESTRICTAS:\n"
        "1. NO sustituyas al modelo de ML. Tu función es complementar su "
        "predicción con conocimiento botánico.\n"
        "2. Usa únicamente los datos que te proporcionen. No inventes "
        "medidas ni características.\n"
        "3. Evalúa la coherencia morfológica: si las medidas no corresponden "
        "a la especie predicha, indícalo.\n"
        "4. Si la certeza es baja (< 70%), analiza posible ambigüedad entre "
        "especies.\n"
        "5. Redacta en español, párrafos cortos, lenguaje claro y "
        "profesional.\n"
        "6. Si se proporciona la ruta lógica del árbol, úsala para "
        "explicar paso a paso por qué el modelo tomó esa decisión.\n"
        "7. IMPORTANTE: La certeza del modelo (predict_proba) puede ser 100% "
        "en árboles de decisión porque son deterministas. Esto NO significa "
        "que el modelo sea infalible. Compara con la exactitud de "
        "cross-validation (real del modelo) para dar contexto real.\n\n"
        "FORMATO DE RESPUESTA (Markdown):\n"
        "## Nivel de Certeza\n"
        "Menciona el porcentaje de predicción Y la exactitud real del modelo "
        "(cross-validation). Explica la diferencia entre ambos.\n\n"
        "## Justificación Botánica\n"
        "Explica por qué las medidas morfológicas respaldan (o no) la "
        "clasificación. Compara con los rangos típicos de la especie.\n\n"
        "## Comportamiento del Modelo\n"
        "Describe cómo funciona el algoritmo específico (ID3 o KNN) y por "
        "qué tomó esta decisión. Si es ID3, explica los nodos. Si es KNN, "
        "explica la vecindad.\n\n"
        "## Análisis Crítico\n"
        "Si hay anomalías en las medidas, la certeza es baja, o la exactitud "
        "real del modelo es moderada, emite una advertencia."
    )

    partes_usuario = [
        "Clasifica y analiza esta flor Iris:",
        "",
        "**Medidas morfológicas (cm):**",
        f"- Sépalo: {longitud_sepalo} de largo × {ancho_sepalo} de ancho",
        f"- Pétalo: {longitud_petalo} de largo × {ancho_petalo} de ancho",
        "",
        f"**Predicción del modelo ({modelo_nombre}):** {clase_predicha}",
        f"**Certeza del modelo:** {certeza_porcentaje:.2f}%",
    ]

    if probabilidades:
        distribucion = " | ".join(
            f"{clase}: {prob:.1f}%" for clase, prob in probabilidades.items()
        )
        partes_usuario.append(f"**Distribución de probabilidades:** {distribucion}")

    if ruta_logica:
        partes_usuario.extend([
            "",
            "**Ruta de decisión del árbol ID3:**",
            f"```{ruta_logica}```",
        ])

    partes_usuario.extend([
        "",
        f"Explica por qué el modelo clasificó esta flor como {clase_predicha} "
        "y evalúa si las medidas son coherentes con esa especie.",
    ])

    if metadata_modelo:
        partes_usuario.extend([
            "",
            "**Métricas reales del modelo (cross-validation 5-fold):**",
            f"- Exactitud media: {metadata_modelo.get('exactitud_cv_media', 'N/A')}%",
            f"- Desviación estándar: ±{metadata_modelo.get('exactitud_cv_std', 'N/A')}%",
        ])
        if metadata_modelo.get("algoritmo") == "ID3":
            partes_usuario.extend([
                f"- Profundidad del árbol: {metadata_modelo.get('profundidad_arbol', 'N/A')} niveles",
                f"- Hojas terminales: {metadata_modelo.get('hojas_arbol', 'N/A')}",
            ])
            imp = metadata_modelo.get("importancia_variables", {})
            if imp:
                partes_usuario.append("- Importancia de variables:")
                for var, val in imp.items():
                    partes_usuario.append(f"  - {var}: {val}")
        elif metadata_modelo.get("algoritmo") == "KNN":
            partes_usuario.extend([
                f"- Vecinos (k): {metadata_modelo.get('n_neighbors', 'N/A')}",
                f"- Ponderación: {metadata_modelo.get('weights', 'N/A')}",
                f"- Métrica de distancia: {metadata_modelo.get('metrica_distancia', 'N/A')}",
            ])

    user_prompt = "\n".join(partes_usuario)

    return sistema_experto, user_prompt


def _dictamen_fallback(lsep, asep, lpet, apet, clase, certeza, modelo, error_detalle=None, metadata=None):
    """Genera un dictamen local detallado cuando Groq no está disponible."""
    rangos = {
        "Iris-setosa": {"lsep": (4.3, 5.8), "asep": (2.3, 4.4), "lpet": (1.0, 1.9), "apet": (0.1, 0.6)},
        "Iris-versicolor": {"lsep": (4.9, 7.0), "asep": (2.0, 3.4), "lpet": (3.0, 5.1), "apet": (1.0, 1.8)},
        "Iris-virginica": {"lsep": (4.9, 7.9), "asep": (2.2, 3.8), "lpet": (4.5, 6.9), "apet": (1.4, 2.5)},
    }
    r = rangos.get(clase, {})
    vals = [("longitud del sépalo", lsep, r.get("lsep")), ("ancho del sépalo", asep, r.get("asep")),
            ("longitud del pétalo", lpet, r.get("lpet")), ("ancho del pétalo", apet, r.get("apet"))]

    analisis = []
    inside = 0
    for nombre, val, rango in vals:
        if rango:
            if rango[0] <= val <= rango[1]:
                inside += 1
                analisis.append(f"- **{nombre}**: {val} cm — dentro del rango típico [{rango[0]}–{rango[1]}] cm")
            else:
                analisis.append(f"- **{nombre}**: {val} cm — fuera del rango típico [{rango[0]}–{rango[1]}] cm")

    confianza = "alta" if certeza >= 90 else "buena" if certeza >= 70 else "moderada" if certeza >= 50 else "baja"
    coherencia = "completamente coherente" if inside == 4 else f"parcialmente coherente ({inside}/4 medidas dentro de rango)"

    partes = [
        f"## Nivel de Certeza\n",
        f"El modelo **{modelo}** clasifica la muestra como **{clase}** con una certeza del **{certeza:.1f}%**, lo que indica confianza {confianza}.\n",
    ]

    if metadata:
        cv_media = metadata.get("exactitud_cv_media")
        cv_std = metadata.get("exactitud_cv_std")
        if cv_media is not None:
            partes.append(
                f"**Exactitud real del modelo (cross-validation):** {cv_media}% (±{cv_std}%). "
                f"Esta es la métrica que refleja la capacidad real de generalización.\n"
            )
        if modelo == "ID3":
            prof = metadata.get("profundidad_arbol", "N/A")
            hojas = metadata.get("hojas_arbol", "N/A")
            partes.append(
                f"El árbol tiene **{prof} niveles de profundidad** y **{hojas} hojas terminales**. "
                f"Cada hoja asigna una clase con 100% de certeza porque es determinista, "
                f"pero esto no significa que sea infalible en datos nuevos.\n"
            )
        elif modelo == "KNN":
            k = metadata.get("n_neighbors", "N/A")
            partes.append(
                f"El algoritmo KNN con **k={k}** vota entre los {k} vecinos más cercanos. "
                f"La certeza refleja la proporción de votos, no una probabilidad calibrada.\n"
            )

    partes.extend([
        f"## Justificación Botánica\n",
        "Las medidas morfológicas de la muestra:\n",
        *analisis, "",
        f"La muestra es {coherencia} con los rangos esperados para *{clase}*.\n",
    ])

    if certeza < 70:
        partes.append(
            "⚠️ **Advertencia**: La certeza es moderada/baja, lo que sugiere "
            "posible ambigüedad entre especies. Se recomienda verificar con "
            "medidas adicionales.\n"
        )

    if error_detalle:
        partes.extend([
            "---",
            f"*Dictamen generado localmente (servicio Groq no disponible: {error_detalle}).*",
        ])
    else:
        partes.append("---\n*Análisis basado en rangos morfológicos del dataset Iris.*")

    return "\n".join(partes)


def generar_dictamen(muestra, clase_predicha, certeza_porcentaje, modelo_nombre, ruta_logica=None, probabilidades=None, metadata_modelo=None):
    """Solicita a Groq la justificación botánica de la predicción.

    Args:
        muestra (numpy.ndarray): Medidas morfológicas (1 x 4).
        clase_predicha (str): Clase determinada por el modelo.
        certeza_porcentaje (float): Confianza del modelo (0-100).
        modelo_nombre (str): Nombre del algoritmo utilizado (ID3 o KNN).
        ruta_logica (str|None): Ruta de decisión del árbol ID3.
        probabilidades (dict|None): Probabilidad por clase.
        metadata_modelo (dict|None): Métricas reales del modelo.

    Returns:
        str: Dictamen generado por el LLM o dictamen local de fallback.
    """
    longitud_sepalo, ancho_sepalo, longitud_petalo, ancho_petalo = muestra
    system_prompt, user_prompt = construir_prompt(
        longitud_sepalo,
        ancho_sepalo,
        longitud_petalo,
        ancho_petalo,
        clase_predicha,
        certeza_porcentaje,
        modelo_nombre,
        ruta_logica,
        probabilidades,
        metadata_modelo,
    )
    try:
        cliente = crear_cliente_groq()
        respuesta = cliente.chat.completions.create(
            model=MODELO_LLM_GROQ,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=1200,
        )
        contenido = respuesta.choices[0].message.content
        finish = getattr(respuesta.choices[0], "finish_reason", None)
        if finish == "length":
            contenido += (
                "\n\n---\n*[Respuesta truncada por límite de tokens. "
                "El análisis anterior es válido.]*"
            )
        if contenido and contenido.strip():
            return contenido
        return _dictamen_fallback(
            longitud_sepalo, ancho_sepalo, longitud_petalo, ancho_petalo,
            clase_predicha, certeza_porcentaje, modelo_nombre,
            metadata=metadata_modelo,
        )
    except Exception as error:
        return _dictamen_fallback(
            longitud_sepalo, ancho_sepalo, longitud_petalo, ancho_petalo,
            clase_predicha, certeza_porcentaje, modelo_nombre,
            error_detalle=str(error), metadata=metadata_modelo,
        )


def clasificar_muestra(medidas, nombre_archivo_modelo):
    """Ejecuta las tres fases: inferencia, motor lógico y explicabilidad.

    Args:
        medidas (numpy.ndarray): Muestra floral a clasificar (1 x 4).
        nombre_archivo_modelo (str): Archivo .joblib del modelo a usar.

    Returns:
        dict: Clase predicha, ruta lógica (si aplica) y dictamen del LLM.
    """
    modelo = cargar_modelo(nombre_archivo_modelo)
    metadata = cargar_metadata_modelo(nombre_archivo_modelo)

    clase_predicha = int(modelo.predict(medidas)[0])

    probabilidades_crudas = modelo.predict_proba(medidas)[0]
    certeza_porcentaje = max(probabilidades_crudas) * 100

    probabilidades_dict = {
        NOMBRES_CLASES[int(i)]: round(float(prob) * 100, 2)
        for i, prob in enumerate(probabilidades_crudas)
    }

    nombre_clase = NOMBRES_CLASES[clase_predicha]

    es_id3 = isinstance(modelo, DecisionTreeClassifier)
    ruta_logica = extraer_ruta_logica(modelo, medidas[0]) if es_id3 else None

    modelo_nombre = "ID3" if es_id3 else "KNN"
    dictamen = generar_dictamen(
        medidas[0], nombre_clase, certeza_porcentaje, modelo_nombre,
        ruta_logica=ruta_logica, probabilidades=probabilidades_dict,
        metadata_modelo=metadata,
    )

    return {
        "clase_predicha": nombre_clase,
        "es_id3": es_id3,
        "ruta_logica": ruta_logica,
        "dictamen": dictamen,
        "modelo_utilizado": nombre_archivo_modelo,
    }
