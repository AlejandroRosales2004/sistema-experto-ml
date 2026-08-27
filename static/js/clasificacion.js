// ------------------------------------------------------------------
// Variables globales de la vista de clasificación
// ------------------------------------------------------------------
const formulario = document.getElementById("formularioClasificacion");

// ------------------------------------------------------------------
// Envío asíncrono del formulario hacia el backend
// ------------------------------------------------------------------
formulario.addEventListener("submit", async (evento) => {
    evento.preventDefault();
    ocultarError();
    mostrarCarga(true);
    const datos = new FormData(formulario);
    try {
        const respuesta = await fetch("/clasificacion", { method: "POST", body: datos });
        const resultado = await respuesta.json();
        if (!respuesta.ok) {
            throw new Error(resultado.error || "No fue posible clasificar la muestra.");
        }
        renderizarResultado(resultado);
    } catch (error) {
        mostrarError(error.message);
    } finally {
        mostrarCarga(false);
    }
});

// ------------------------------------------------------------------
// Renderizado de los tres paneles de resultados
// ------------------------------------------------------------------
function renderizarResultado(resultado) {
    document.getElementById("panelResultados").classList.remove("d-none");
    document.getElementById("panelVacio").classList.add("d-none");

    document.getElementById("tarjetaClase").textContent = resultado.clase_predicha;
    document.getElementById("avatarClase").textContent =
        resultado.clase_predicha.charAt(0);
    document.getElementById("tarjetaModelo").textContent =
        "Modelo: " + resultado.modelo_utilizado;

    const textoRuta = document.getElementById("tarjetaRuta");
    if (resultado.es_id3 && resultado.ruta_logica) {
        textoRuta.textContent = resultado.ruta_logica;
    } else {
        textoRuta.textContent =
            "// El modelo seleccionado no es un árbol de decisión ID3.\n" +
            "// La trazabilidad de reglas solo aplica para ID3.";
    }

    const contenedorDictamen = document.getElementById("contenedor-dictamen");
    if (typeof marked !== "undefined" && resultado.dictamen) {
        contenedorDictamen.innerHTML = marked.parse(resultado.dictamen);
    } else if (resultado.dictamen) {
        contenedorDictamen.textContent = resultado.dictamen;
        if (typeof marked === "undefined") {
            const aviso = document.createElement("p");
            aviso.className = "small text-secondary mt-2";
            aviso.textContent = "(Markdown no disponible: la librería marked.js no se cargó)";
            contenedorDictamen.appendChild(aviso);
        }
    }
}

// ------------------------------------------------------------------
// Utilidades de interfaz (carga y errores)
// ------------------------------------------------------------------
function mostrarCarga(visible) {
    document.getElementById("indicadorCarga").classList.toggle("d-none", !visible);
    document.getElementById("botonClasificar").disabled = visible;
}

function mostrarError(mensaje) {
    const caja = document.getElementById("mensajeError");
    caja.textContent = mensaje;
    caja.classList.remove("d-none");
}

function ocultarError() {
    document.getElementById("mensajeError").classList.add("d-none");
}

// ------------------------------------------------------------------
// Dinámica ID3 vs KNN: oculta la trazabilidad si no es árbol ID3
// ------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", function() {
    const selectorModelo = document.querySelector("select[name='modelo']") || document.getElementById("modelo");
    const tarjetaTrazabilidad = document.getElementById("tarjeta-trazabilidad");
    const tarjetaMedidas = document.getElementById("tarjeta-medidas");

    function evaluarModelo() {
        if (!selectorModelo || !tarjetaTrazabilidad) return;
        const valor = selectorModelo.value.toLowerCase();
        if (valor.includes("knn")) {
            tarjetaTrazabilidad.style.display = "none";
            if (tarjetaMedidas) {
                tarjetaMedidas.classList.add("col-md-12");
                tarjetaMedidas.classList.remove("col-md-5");
            }
        } else {
            tarjetaTrazabilidad.style.display = "block";
            if (tarjetaMedidas) {
                tarjetaMedidas.classList.remove("col-md-12");
                tarjetaMedidas.classList.add("col-md-5");
            }
        }
    }

    if (selectorModelo) {
        const ultimoModelo = localStorage.getItem("ultimo_modelo_entrenado");
        if (ultimoModelo) {
            const opciones = Array.from(selectorModelo.options);
            const coincidencia = opciones.find(
                (opt) => opt.value === ultimoModelo
            );
            if (coincidencia) {
                selectorModelo.value = ultimoModelo;
            }
        }
        selectorModelo.addEventListener("change", evaluarModelo);
        evaluarModelo();
    }
});
