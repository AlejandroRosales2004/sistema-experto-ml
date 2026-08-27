// ------------------------------------------------------------------
// Tema dual mediante la clase body.light-mode (persistencia)
// ------------------------------------------------------------------
const interruptorTema = document.getElementById("interruptorTema");

function obtenerTemaGuardado() {
    return localStorage.getItem("tema") || "oscuro";
}

function aplicarTema(tema) {
    const esClaro = tema === "claro";
    document.body.classList.toggle("light-mode", esClaro);
    if (interruptorTema) {
        interruptorTema.checked = esClaro;
    }
    document.dispatchEvent(new CustomEvent("tema-cambiado"));
}

function alternarTema() {
    const esClaroActual = document.body.classList.contains("light-mode");
    const nuevoTema = esClaroActual ? "oscuro" : "claro";
    localStorage.setItem("tema", nuevoTema);
    aplicarTema(nuevoTema);
}

if (interruptorTema) {
    interruptorTema.addEventListener("change", alternarTema);
}

// Utilidad compartida: lee una variable CSS global del tema activo
function colorVariable(nombre) {
    return getComputedStyle(document.body)
        .getPropertyValue(nombre)
        .trim();
}

// ------------------------------------------------------------------
// Chart.js: actualiza fuentes, ejes y tooltips al cambiar de tema
// ------------------------------------------------------------------
function aplicarColoresTema(grafico) {
    if (!grafico) {
        return;
    }
    const primario = colorVariable("--text-primary");
    const secundario = colorVariable("--text-secondary");
    const borde = colorVariable("--border-color");
    const fondo = colorVariable("--tooltip-bg");

    if (grafico.options.plugins.legend && grafico.options.plugins.legend.labels) {
        grafico.options.plugins.legend.labels.color = secundario;
    }
    if (grafico.options.plugins.tooltip) {
        grafico.options.plugins.tooltip.backgroundColor = fondo;
        grafico.options.plugins.tooltip.borderColor = borde;
        grafico.options.plugins.tooltip.titleColor = primario;
        grafico.options.plugins.tooltip.bodyColor = secundario;
    }
    Object.keys(grafico.options.scales || {}).forEach((eje) => {
        const escala = grafico.options.scales[eje];
        if (!escala) {
            return;
        }
        if (escala.ticks) {
            escala.ticks.color = secundario;
        }
        if (escala.grid) {
            escala.grid.color = borde;
        }
        if (escala.title) {
            escala.title.color = secundario;
        }
    });
    grafico.update();
}

function registrarActualizacionTema(grafico) {
    document.addEventListener("tema-cambiado", () => aplicarColoresTema(grafico));
}

aplicarTema(obtenerTemaGuardado());
