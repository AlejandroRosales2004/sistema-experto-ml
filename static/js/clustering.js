// ------------------------------------------------------------------
// Variables globales de la vista de clustering
// ------------------------------------------------------------------
let graficoCodo = null;
let graficoPca = null;

const paleta = [
    "#667eea", "#a78bfa", "#34d399", "#fbbf24", "#f87171",
    "#38bdf8", "#fb923c", "#4ade80", "#e879f9", "#22d3ee"
];

// ------------------------------------------------------------------
// Carga asíncrona de los resultados del clustering
// ------------------------------------------------------------------
async function cargarClustering() {
    try {
        const respuesta = await fetch("/clustering/datos");
        const resultado = await respuesta.json();
        if (!respuesta.ok) {
            throw new Error(resultado.error || "No fue posible calcular el clustering.");
        }
        renderizarResultados(resultado);
    } catch (error) {
        mostrarError(error.message);
    }
}

// ------------------------------------------------------------------
// Renderizado del KPI, del codo y de la proyección PCA
// ------------------------------------------------------------------
function renderizarResultados(resultado) {
    document.getElementById("estadoCarga").classList.add("d-none");
    document.getElementById("panel-indicadores").classList.remove("d-none");

    document.getElementById("valorKOptimo").textContent = resultado.k_optimo;
    document.getElementById("detalleKOptimo").textContent =
        "K evaluados: " + resultado.k_valores.length +
        " (1 a 10) · Inercia del codo: " +
        resultado.wcss[resultado.k_optimo - 1].toFixed(2) +
        " WCSS";

    renderizarCodo(resultado);
    renderizarPca(resultado);
}

// ------------------------------------------------------------------
// Gráfica de líneas: inercia WCSS con el quiebre resaltado
// ------------------------------------------------------------------
function renderizarCodo(resultado) {
    const contexto = document.getElementById("graficoCodo").getContext("2d");
    if (graficoCodo) {
        graficoCodo.destroy();
    }

    const indiceOptimo = resultado.k_optimo - 1;
    const degradado = contexto.createLinearGradient(0, 0, 0, 330);
    degradado.addColorStop(0, "rgba(102, 126, 234, 0.25)");
    degradado.addColorStop(1, "rgba(102, 126, 234, 0.01)");

    graficoCodo = new Chart(contexto, {
        type: "line",
        data: {
            labels: resultado.k_valores,
            datasets: [{
                label: "Inercia WCSS",
                data: resultado.wcss,
                borderColor: "#667eea",
                backgroundColor: degradado,
                fill: true,
                tension: 0.25,
                borderWidth: 2.5,
                pointRadius: resultado.k_valores.map((k, i) =>
                    i === indiceOptimo ? 8 : 4),
                pointHoverRadius: 10,
                pointBackgroundColor: resultado.k_valores.map((k, i) =>
                    i === indiceOptimo ? "#fbbf24" : "#667eea"),
                pointBorderColor: resultado.k_valores.map((k, i) =>
                    i === indiceOptimo ? "#ffffff" : "#667eea"),
                pointBorderWidth: resultado.k_valores.map((k, i) =>
                    i === indiceOptimo ? 2 : 1)
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: colorVariable("--tooltip-bg"),
                    borderColor: colorVariable("--border-color"),
                    borderWidth: 1,
                    titleColor: colorVariable("--text-primary"),
                    bodyColor: colorVariable("--text-secondary"),
                    padding: 12,
                    cornerRadius: 10,
                    titleFont: { family: "Inter", weight: "600" },
                    bodyFont: { family: "Inter", size: 11 },
                    callbacks: {
                        label: (elemento) => {
                            const k = elemento.parsed.x;
                            const esOptimo = k === resultado.k_optimo;
                            return [
                                " Inercia WCSS: " + elemento.parsed.y.toFixed(2),
                                esOptimo ? " ★ K óptimo (codo)" : ""
                            ].filter(Boolean).join("\n");
                        }
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Número de clústeres (K)",
                        color: colorVariable("--text-secondary"),
                        font: { family: "Inter", size: 10 }
                    },
                    ticks: { color: colorVariable("--text-secondary"), font: { size: 10 }, stepSize: 1 },
                    grid: { color: colorVariable("--border-color") }
                },
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "Inercia (WCSS)",
                        color: colorVariable("--text-secondary"),
                        font: { family: "Inter", size: 10 }
                    },
                    ticks: { color: colorVariable("--text-secondary"), font: { size: 10 } },
                    grid: { color: colorVariable("--border-color") }
                }
            }
        }
    });

    aplicarColoresTema(graficoCodo);
    registrarActualizacionTema(graficoCodo);
}

// ------------------------------------------------------------------
// Gráfica de dispersión: proyección PCA 2D por clúster
// ------------------------------------------------------------------
function renderizarPca(resultado) {
    const contexto = document.getElementById("graficoPca").getContext("2d");
    if (graficoPca) {
        graficoPca.destroy();
    }

    const grupos = {};
    resultado.puntos_pca.forEach((punto) => {
        if (!grupos[punto.cluster]) {
            grupos[punto.cluster] = [];
        }
        grupos[punto.cluster].push({ x: punto.x, y: punto.y });
    });

    const seriesDatos = Object.keys(grupos).map((clave) => {
        const indice = parseInt(clave, 10);
        return {
            label: "Clúster " + indice,
            data: grupos[clave],
            backgroundColor: paleta[indice % paleta.length],
            borderColor: paleta[indice % paleta.length],
            pointRadius: 5,
            pointHoverRadius: 8,
            pointBorderWidth: 1
        };
    });

    graficoPca = new Chart(contexto, {
        type: "scatter",
        data: { datasets: seriesDatos },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: colorVariable("--text-secondary"),
                        font: { family: "Inter", size: 11 },
                        usePointStyle: true,
                        pointStyle: "circle"
                    }
                },
                tooltip: {
                    backgroundColor: colorVariable("--tooltip-bg"),
                    borderColor: colorVariable("--border-color"),
                    borderWidth: 1,
                    titleColor: colorVariable("--text-primary"),
                    bodyColor: colorVariable("--text-secondary"),
                    padding: 12,
                    cornerRadius: 10,
                    titleFont: { family: "Inter", weight: "600" },
                    bodyFont: { family: "Inter", size: 11 },
                    callbacks: {
                        label: (elemento) =>
                            " PCA (" + elemento.parsed.x.toFixed(2) +
                            ", " + elemento.parsed.y.toFixed(2) + ")"
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Componente Principal 1",
                        color: colorVariable("--text-secondary"),
                        font: { family: "Inter", size: 10 }
                    },
                    ticks: { color: colorVariable("--text-secondary"), font: { size: 10 } },
                    grid: { color: colorVariable("--border-color") }
                },
                y: {
                    title: {
                        display: true,
                        text: "Componente Principal 2",
                        color: colorVariable("--text-secondary"),
                        font: { family: "Inter", size: 10 }
                    },
                    ticks: { color: colorVariable("--text-secondary"), font: { size: 10 } },
                    grid: { color: colorVariable("--border-color") }
                }
            }
        }
    });

    renderizarPaleta(resultado.puntos_pca);
    aplicarColoresTema(graficoPca);
    registrarActualizacionTema(graficoPca);
}

// ------------------------------------------------------------------
// Leyenda visual de la paleta de clústeres
// ------------------------------------------------------------------
function renderizarPaleta(puntos) {
    const contenedor = document.getElementById("paleta-grupos");
    contenedor.innerHTML = "";
    const gruposUnicos = [...new Set(puntos.map((punto) => punto.cluster))].sort();
    gruposUnicos.forEach((grupo) => {
        const elemento = document.createElement("div");
        elemento.className = "item";
        const punto = document.createElement("span");
        punto.className = "punto";
        punto.style.background = paleta[grupo % paleta.length];
        const texto = document.createElement("span");
        texto.textContent = "Clúster " + grupo;
        elemento.appendChild(punto);
        elemento.appendChild(texto);
        contenedor.appendChild(elemento);
    });
}

// ------------------------------------------------------------------
// Utilidades de interfaz (errores)
// ------------------------------------------------------------------
function mostrarError(mensaje) {
    document.getElementById("estadoCarga").classList.add("d-none");
    const caja = document.getElementById("mensajeError");
    caja.textContent = mensaje;
    caja.classList.remove("d-none");
}

cargarClustering();
