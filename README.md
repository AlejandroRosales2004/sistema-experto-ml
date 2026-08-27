Sistema Experto de Machine Learning con Arquitectura Modular
Plataforma web desarrollada en Flask con una arquitectura modular para tareas de clasificación (KNN, ID3) y clustering (K-Means), integrada con explicabilidad de modelos mediante modelos de lenguaje (LLM) y una interfaz moderna con diseño Glassmorphism.

🚀 Características Principales
Clasificación Supervisada: Implementación de algoritmos como K-Nearest Neighbors (KNN) e ID3 (Árboles de Decisión).

Agrupamiento (Clustering): Análisis de agrupamiento utilizando K-Means y optimización con el método del codo.

Explicabilidad por LLM: Módulo de análisis conectado a IA para interpretar y explicar los resultados obtenidos de los modelos.

Interfaz Moderna: Diseño web responsivo basado en Glassmorphism para una experiencia de usuario intuitiva.

📂 Estructura del Proyecto
Plaintext
├── app.py                 # Controlador principal de Flask
├── config.py              # Configuraciones de la aplicación
├── ml.py                  # Lógica de modelos de Machine Learning
├── clustering.py          # Algoritmos de clustering
├── explicabilidad.py      # Módulo de explicabilidad con LLM
├── datos.py               # Procesamiento y carga de datasets
├── requirements.txt       # Dependencias del proyecto
├── static/                # Archivos estáticos (CSS, JS, imágenes)
└── templates/             # Plantillas HTML
⚙️ Guía de Instalación y Ejecución (Para desarrollo y evaluación)
Sigue estos pasos para clonar y echar a andar el proyecto localmente en tu equipo:

1. Clonar el repositorio
Bash
git clone https://github.com/AlejandroRosales2004/sistema-experto-ml.git
cd sistema-experto-ml
2. Crear y activar un entorno virtual
En Windows (PowerShell):

PowerShell
python -m vbox mi_entorno
# o bien:
python -m venv mi_entorno
.\mi_entorno\Scripts\Activate.ps1
En Mac / Linux:

Bash
python3 -m venv mi_entorno
source mi_entorno/bin/activate
3. Instalar las dependencias
Bash
pip install -r requirements.txt
4. Ejecutar la aplicación
Bash
python app.py
Una vez iniciado el servidor, abre tu navegador web e ingresa a: [http://127.0.0.1:5000](http://127.0.0.1:5000)

🛠️ Tecnologías Utilizadas
Python / Flask (Backend y enrutamiento web)

Scikit-learn / Pandas / NumPy (Procesamiento de datos y modelos de Machine Learning)

HTML5 / CSS3 / JavaScript (Interfaz de usuario con Glassmorphism)

👨‍💻 Autor
Alejandro García Rosales

Ingeniería en Software 

Universidad Autónoma del Estado de Hidalgo (UAEH)
