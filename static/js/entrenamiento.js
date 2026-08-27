// ------------------------------------------------------------------
// Variables globales de la vista de entrenamiento
// ------------------------------------------------------------------
let graficoCurva = null;
let graficoMatriz = null;
const formulario = document.getElementById("formularioEntrenamiento");

// ------------------------------------------------------------------
// Envío asíncrono del formulario hacia el backend
// ------------------------------------------------------------------
formulario.addEventListener("submit", async (evento) => {
    evento.preventDefault();
    ocultarError();
    mostrarCarga(true);
    const datos = new FormData(formulario);
    try {
        const respuesta = await fetch("/entrenamiento", {
            method: "POST",
            body: datos,
            headers: { "X-Requested-With": "XMLHttpRequest" }
        });
        const resultado = await respuesta.json();
        if (!respuesta.ok) {
            throw new Error(resultado.error || "No fue posible entrenar el modelo.");
        }
        renderizarResultados(resultado);
    } catch (error) {
        mostrarError(error.message);
    } finally {
        mostrarCarga(false);
    }
});

// ------------------------------------------------------------------
// Renderizado completo: KPIs, desglose, gráficas, tabla y caja blanca
// ------------------------------------------------------------------
function renderizarResultados(resultado) {
    document.getElementById("panelResultados").classList.remove("d-none");
    document.getElementById("panelVacio").classList.add("d-none");

    localStorage.setItem("ultimo_modelo_entrenado", resultado.modelo_guardado);

    document.getElementById("valorExactitud").textContent =
        (resultado.exactitud * 100).toFixed(2) + " %";
    document.getElementById("valorF1").textContent =
        (resultado.f1_score * 100).toFixed(2) + " %";
    document.getElementById("detalleExactitud").textContent =
        "Modelo " + resultado.algoritmo + " · Hold-out " + resultado.holdout;

    var etiquetaEstado = resultado.fue_sobrescrito ? "Sobrescrito" : "Guardado";
    var claseCss = resultado.fue_sobrescrito ? "text-warning" : "text-success";
    document.getElementById("detalleF1").innerHTML =
        '<span class="' + claseCss + ' fw-bold">' + etiquetaEstado + '</span> como ' + resultado.modelo_guardado;

    renderizarVolumen(resultado);
    renderizarParametros(resultado);
    renderizarCurva(resultado.curva_aprendizaje);
    renderizarMatriz(resultado.matriz_confusion, resultado.nombres_clases);
    renderizarTablaClases(resultado);
    renderizarImportancia(resultado);
    renderizarArbol(resultado);
}

// ------------------------------------------------------------------
// Parámetros del modelo
// ------------------------------------------------------------------
function renderizarParametros(resultado) {
    const panel = document.getElementById("panelParametros");
    const contenedor = document.getElementById("listaParametros");
    if (!resultado.parametros || Object.keys(resultado.parametros).length === 0) {
        panel.classList.add("d-none");
        return;
    }
    panel.classList.remove("d-none");
    contenedor.innerHTML = "";
    const etiquetas = {
        criterion: "Criterio",
        max_depth: "Profundidad máx.",
        min_samples_split: "Min. para dividir",
        min_samples_leaf: "Min. por hoja",
        n_neighbors: "K vecinos",
        weights: "Pesos",
        metric: "Métrica",
        p: "P (Minkowski)",
    };
    Object.entries(resultado.parametros).forEach(([clave, valor]) => {
        const chip = document.createElement("span");
        chip.className = "insignia";
        chip.title = (etiquetas[clave] || clave) + ": " + valor;
        chip.textContent = (etiquetas[clave] || clave) + ": " + valor;
        contenedor.appendChild(chip);
    });
}

// ------------------------------------------------------------------
// Desglose del volumen
// ------------------------------------------------------------------
function renderizarVolumen(resultado) {
    document.getElementById("textoVolumen").textContent =
        "Lectura exitosa: " + resultado.total_filas +
        " registros. El modelo aprendió de " + resultado.filas_entrenamiento +
        " flores y se puso a prueba evaluando " + resultado.filas_prueba +
        " flores nuevas.";
}

// ------------------------------------------------------------------
// Tabla de desempeño por especie
// ------------------------------------------------------------------
function renderizarTablaClases(resultado) {
    const cuerpo = document.getElementById("cuerpoTablaClases");
    cuerpo.innerHTML = "";
    resultado.nombres_clases.forEach((clase) => {
        const datos = resultado.reporte_clases[clase];
        if (!datos) {
            return;
        }
        const fila = document.createElement("tr");
        fila.innerHTML =
            "<td><span class=\"fw-semibold\">" + clase + "</span></td>" +
            "<td>" + (datos.precision * 100).toFixed(1) + " %</td>" +
            "<td>" + (datos.recall * 100).toFixed(1) + " %</td>" +
            "<td><span class=\"texto-degradado fw-bold\">" +
            (datos["f1-score"] * 100).toFixed(1) + " %</span></td>" +
            "<td><span class=\"insignia\">" + datos.support + "</span></td>";
        cuerpo.appendChild(fila);
    });
    const macro = resultado.reporte_clases["macro avg"];
    if (macro) {
        const separador = document.createElement("tr");
        separador.innerHTML =
            '<td colspan="5"><hr class="my-1" style="border-color: var(--border-color); opacity: 0.5;"></td>';
        cuerpo.appendChild(separador);
        const filaMacro = document.createElement("tr");
        filaMacro.innerHTML =
            '<td><span class="fw-bold texto-suave">Promedio Macro</span></td>' +
            "<td>" + (macro.precision * 100).toFixed(1) + " %</td>" +
            "<td>" + (macro.recall * 100).toFixed(1) + " %</td>" +
            '<td><span class="fw-bold texto-degradado">' +
            (macro["f1-score"] * 100).toFixed(1) + " %</span></td>" +
            "<td><span class=\"insignia\">" + macro.support + "</span></td>";
        cuerpo.appendChild(filaMacro);
    }
}

// ------------------------------------------------------------------
// Caja blanca del ID3: importancia de cada columna del CSV
// ------------------------------------------------------------------
function renderizarImportancia(resultado) {
    const panel = document.getElementById("panelImportancia");
    if (!resultado.importancia_variables) {
        panel.classList.add("d-none");
        return;
    }
    panel.classList.remove("d-none");
    const contenedor = document.getElementById("listaImportancia");
    contenedor.innerHTML = "";
    const entradas = Object.entries(resultado.importancia_variables)
        .sort((a, b) => b[1] - a[1]);
    entradas.forEach(([nombre, valor]) => {
        const porcentaje = valor * 100;
        const fila = document.createElement("div");
        fila.className = "mb-3";
        fila.innerHTML =
            "<div class=\"d-flex justify-content-between mb-1\">" +
            "<span class=\"texto-suave small\">" + nombre + "</span>" +
            "<span class=\"texto-suave small fw-semibold\">" +
            porcentaje.toFixed(1) + " %</span></div>" +
            "<div class=\"progress barra-importancia\">" +
            "<div class=\"progress-bar\" style=\"width: " +
            porcentaje.toFixed(1) + "%\"></div></div>";
        contenedor.appendChild(fila);
    });
}

// ------------------------------------------------------------------
// Curva de aprendizaje
// ------------------------------------------------------------------
function renderizarCurva(curva) {
    const contexto = document.getElementById("graficoCurva").getContext("2d");
    if (graficoCurva) {
        graficoCurva.destroy();
    }

    const degradadoEntrenamiento = contexto.createLinearGradient(0, 0, 0, 300);
    degradadoEntrenamiento.addColorStop(0, "rgba(102, 126, 234, 0.25)");
    degradadoEntrenamiento.addColorStop(1, "rgba(102, 126, 234, 0.01)");

    const degradadoPrueba = contexto.createLinearGradient(0, 0, 0, 300);
    degradadoPrueba.addColorStop(0, "rgba(118, 75, 162, 0.25)");
    degradadoPrueba.addColorStop(1, "rgba(118, 75, 162, 0.01)");

    graficoCurva = new Chart(contexto, {
        type: "line",
        data: {
            labels: curva.tamanos,
            datasets: [
                {
                    label: "Exactitud de entrenamiento",
                    data: curva.exactitud_entrenamiento,
                    borderColor: "#667eea",
                    backgroundColor: degradadoEntrenamiento,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 4,
                    pointHoverRadius: 6,
                    pointBackgroundColor: "#667eea",
                    borderWidth: 2
                },
                {
                    label: "Exactitud de validación",
                    data: curva.exactitud_prueba,
                    borderColor: "#a78bfa",
                    backgroundColor: degradadoPrueba,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 4,
                    pointHoverRadius: 6,
                    pointBackgroundColor: "#a78bfa",
                    borderWidth: 2
                }
            ]
        },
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
                        title: (elementos) => {
                            const indice = elementos[0].dataIndex;
                            return "Con " + curva.tamanos[indice] + " instancias de entrenamiento";
                        },
                        label: (elemento) => {
                            const clase = elemento.dataset.label.toLowerCase();
                            return " " + clase + ": " + (elemento.parsed.y * 100).toFixed(2) + " %";
                        },
                        afterBody: (elementos) => {
                            const indice = elementos[0].dataIndex;
                            const brecha = Math.abs(
                                curva.exactitud_entrenamiento[indice] -
                                curva.exactitud_prueba[indice]
                            );
                            return [
                                "",
                                "La exactitud es del " +
                                (curva.exactitud_prueba[indice] * 100).toFixed(1) +
                                " % en validación.",
                                "Insight: la brecha entre curvas es de " +
                                (brecha * 100).toFixed(1) +
                                " %; a mayor volumen de datos,",
                                "el modelo generaliza mejor."
                            ];
                        }
                    }
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Volumen de Datos (muestras)",
                        color: colorVariable("--text-secondary"),
                        font: { family: "Inter", size: 10 }
                    },
                    ticks: { color: colorVariable("--text-secondary"), font: { size: 10 } },
                    grid: { color: colorVariable("--border-color") }
                },
                y: {
                    min: 0.5,
                    max: 1,
                    title: {
                        display: true,
                        text: "Precisión (%)",
                        color: colorVariable("--text-secondary"),
                        font: { family: "Inter", size: 10 }
                    },
                    ticks: {
                        color: colorVariable("--text-secondary"),
                        font: { size: 10 },
                        callback: (valor) => (valor * 100).toFixed(0) + " %"
                    },
                    grid: { color: colorVariable("--border-color") }
                }
            }
        }
    });

    aplicarColoresTema(graficoCurva);
    registrarActualizacionTema(graficoCurva);
}

// ------------------------------------------------------------------
// Matriz de confusión: heatmap con Chart.js
// ------------------------------------------------------------------
function renderizarMatriz(matriz, clases) {
    const contexto = document.getElementById("graficoMatriz").getContext("2d");
    if (graficoMatriz) {
        graficoMatriz.destroy();
    }

    const maximo = Math.max(...matriz.flat());
    const cantidadClases = clases.length;
    const puntos = [];
    const colores = [];
    const radios = [];
    const valores = matriz.flat();

    matriz.forEach((fila, indiceFila) => {
        fila.forEach((valor, indiceColumna) => {
            puntos.push({ x: indiceColumna, y: indiceFila });
            const intensidad = maximo > 0 ? valor / maximo : 0;
            const esAcierto = indiceFila === indiceColumna;
            colores.push(
                esAcierto
                    ? "rgba(118, 75, 162, " + (0.25 + intensidad * 0.75).toFixed(3) + ")"
                    : "rgba(148, 163, 184, " + (0.12 + intensidad * 0.35).toFixed(3) + ")"
            );
            radios.push(20 + intensidad * 24);
        });
    });

    graficoMatriz = new Chart(contexto, {
        type: "scatter",
        data: {
            datasets: [{
                data: puntos,
                pointStyle: "rect",
                pointRadius: radios,
                backgroundColor: colores,
                pointBorderColor: colores,
                pointBorderWidth: 1,
                pointHoverRadius: radios,
                pointHitRadius: 30
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            aspectRatio: 1,
            layout: { padding: 8 },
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
                        title: (elementos) => {
                            const indice = elementos[0].dataIndex;
                            const fila = Math.floor(indice / cantidadClases);
                            const columna = indice % cantidadClases;
                            return "Real: " + clases[fila] + " → Predicha: " + clases[columna];
                        },
                        label: (elemento) =>
                            " Muestras: " + valores[elemento.dataIndex]
                    }
                }
            },
            scales: {
                x: {
                    type: "category",
                    labels: clases,
                    offset: true,
                    ticks: { color: colorVariable("--text-secondary"), font: { size: 10 } },
                    grid: { display: false }
                },
                y: {
                    type: "category",
                    labels: clases,
                    offset: true,
                    reverse: true,
                    ticks: { color: colorVariable("--text-secondary"), font: { size: 10 } },
                    grid: { display: false }
                }
            }
        }
    });

    aplicarColoresTema(graficoMatriz);
    registrarActualizacionTema(graficoMatriz);
}

// ------------------------------------------------------------------
// Árbol ID3: lienzo desplazable con zoom
// ------------------------------------------------------------------
function renderizarArbol(resultado) {
    const zona = document.getElementById("zonaArbol");
    zona.innerHTML = "";
    if (!resultado.imagen_arbol) {
        return;
    }
    zona.innerHTML =
        '<div class="card glass-panel mt-4">' +
        '    <div class="card-body">' +
        '        <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">' +
        '            <div>' +
        '                <h5 class="card-title fw-bold mb-1">Estructura del Árbol de Decisión (ID3)</h5>' +
        '                <p class="form-text text-secondary mb-0">Representación gráfica de las reglas lógicas aprendidas por el modelo. Cada caja ocupa su propio espacio; deslice con la barra o amplíe con el zoom.</p>' +
        '            </div>' +
        '            <div class="d-flex align-items-center gap-2">' +
        '                <button type="button" class="boton-zoom" data-zoom="-" aria-label="Reducir">−</button>' +
        '                <span class="indicador-zoom">100%</span>' +
        '                <button type="button" class="boton-zoom" data-zoom="+" aria-label="Ampliar">+</button>' +
        '                <button type="button" class="boton-zoom" data-zoom="fit" aria-label="Ajustar a la pantalla">Ajustar</button>' +
        '            </div>' +
        '        </div>' +
        '        <div class="contenedor-arbol">' +
        '            <div class="lienzo-arbol">' +
        '                <img src="data:image/png;base64,' + resultado.imagen_arbol +
        '" alt="Árbol de Decisión" draggable="false">' +
        '            </div>' +
        '        </div>' +
        '    </div>' +
        '</div>';

    const tarjeta = zona.querySelector(".card");
    inicializarControlesArbol(tarjeta);
}

// ------------------------------------------------------------------
// Controles compartidos de zoom y desplazamiento del árbol
// ------------------------------------------------------------------
function inicializarControlesArbol(tarjeta) {
    const imagen = tarjeta.querySelector("img");
    const contenedor = tarjeta.querySelector(".contenedor-arbol");
    const indicador = tarjeta.querySelector(".indicador-zoom");
    let zoom = 1;

    function aplicarZoom() {
        zoom = Math.min(3, Math.max(0.5, zoom));
        imagen.style.width = (zoom * 100) + "%";
        indicador.textContent = Math.round(zoom * 100) + "%";
    }

    tarjeta.querySelectorAll("[data-zoom]").forEach((boton) => {
        boton.addEventListener("click", () => {
            const accion = boton.dataset.zoom;
            if (accion === "+") {
                zoom += 0.25;
            } else if (accion === "-") {
                zoom -= 0.25;
            } else {
                zoom = 1;
            }
            aplicarZoom();
        });
    });

    contenedor.addEventListener("wheel", (evento) => {
        if (!evento.ctrlKey) {
            return;
        }
        evento.preventDefault();
        zoom += evento.deltaY < 0 ? 0.1 : -0.1;
        aplicarZoom();
    });

    aplicarZoom();
}

// Flujo servidor: si la plantilla trae el árbol ya renderizado,
// se activan sus controles de zoom al cargar la página.
document.addEventListener("DOMContentLoaded", () => {
    const lienzoServidor = document.getElementById("contenedorArbolServidor");
    if (lienzoServidor) {
        inicializarControlesArbol(lienzoServidor.closest(".card"));
    }
});

// ------------------------------------------------------------------
// Utilidades de interfaz (carga, botón dinámico y errores)
// ------------------------------------------------------------------
function mostrarCarga(visible) {
    document.getElementById("indicadorCarga").classList.toggle("d-none", !visible);
    const boton = document.getElementById("botonEntrenar");
    boton.disabled = visible;
    if (visible) {
        boton.dataset.textoOriginal = boton.textContent.trim();
        boton.innerHTML =
            '<span class="spinner-border spinner-border-sm me-2"></span>' +
            "Procesando CSV y Entrenando...";
    } else {
        boton.innerHTML = boton.dataset.textoOriginal || "Entrenar Modelo";
    }
}

function mostrarError(mensaje) {
    const caja = document.getElementById("mensajeError");
    caja.textContent = mensaje;
    caja.classList.remove("d-none");
}

function ocultarError() {
    document.getElementById("mensajeError").classList.add("d-none");
}
