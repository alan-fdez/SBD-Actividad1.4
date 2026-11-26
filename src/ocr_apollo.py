"""
OCR del Flight Plan del Apollo 11 (página 3-i, fase de ascenso).

Convierte la tabla escaneada de data/apollo11_ascent_timeline.webp
en un CSV estructurado usando OpenCV (preprocesado) y PyTesseract (OCR).

Uso:
    uv run python src/ocr_apollo.py            # procesa y guarda resultados
    uv run python src/ocr_apollo.py --mostrar  # además enseña cada paso con matplotlib
"""

import argparse
from pathlib import Path

import cv2
from matplotlib import pyplot as plt

# ---------------------------------------------------------------------------
# Rutas (relativas a la raíz del proyecto, funcionan desde cualquier carpeta)
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
RUTA_IMAGEN = RAIZ / "data" / "apollo11_ascent_timeline.webp"
DIR_IMAGENES = RAIZ / "output" / "images"

# ---------------------------------------------------------------------------
# Coordenadas de la tabla (en píxeles de la imagen original, 1571x1196).
# Se obtuvieron buscando las filas/columnas de píxeles casi totalmente negras,
# que corresponden a las líneas de la tabla. El escaneo está ligeramente
# inclinado, así que cada línea ocupa varios píxeles según dónde se mida
# (p. ej. la línea bajo la cabecera va de y=253 a y=264); se deja margen
# suficiente para no incluir ningún trazo en el recorte.
# ---------------------------------------------------------------------------
CUERPO_Y1, CUERPO_Y2 = 267, 1080   # entre la línea bajo la cabecera y el pie
CUERPO_X1, CUERPO_X2 = 130, 1400   # entre los bordes izquierdo y derecho

# Límites horizontales (x) de cada columna. Las líneas separadoras están algo
# inclinadas por el escaneo (x=271-278 y x=896-905 según la altura), así que
# el margen es mayor; entre línea y texto hay >25 px de blanco, no se pierde nada.
COLUMNAS = {
    "time":    (130, 268),   # el borde exterior también llega hasta x=125 abajo
    "event":   (281, 893),
    "remarks": (908, 1400),
}


def guardar_y_mostrar(imagen, nombre: str, titulo: str, mostrar: bool) -> None:
    """Guarda la imagen en output/images/ y opcionalmente la muestra."""
    cv2.imwrite(str(DIR_IMAGENES / nombre), imagen)
    if mostrar:
        # OpenCV trabaja en BGR y matplotlib en RGB: convertimos si es a color
        if imagen.ndim == 3:
            imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        plt.imshow(imagen, cmap="gray")
        plt.title(titulo)
        plt.axis("off")
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR del Flight Plan del Apollo 11")
    parser.add_argument("--mostrar", action="store_true",
                        help="muestra cada paso del procesado con matplotlib")
    args = parser.parse_args()

    DIR_IMAGENES.mkdir(parents=True, exist_ok=True)

    # =======================================================================
    # PASO 2: Leer imagen, procesarla y obtener el procesado
    # =======================================================================

    # --- Paso 2.1: cargar la imagen ---------------------------------------
    img = cv2.imread(str(RUTA_IMAGEN))
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {RUTA_IMAGEN}")
    print("Imagen cargada:", img.shape)

    # --- Paso 2.2: recortar el cuerpo de la tabla -------------------------
    # Quitamos agujeros de anilla, título, cabecera y pie de página.
    # Sintaxis numpy: img[fila1:fila2, columna1:columna2]
    tabla = img[CUERPO_Y1:CUERPO_Y2, CUERPO_X1:CUERPO_X2]
    guardar_y_mostrar(tabla, "01_tabla_recortada.png",
                      "Cuerpo de la tabla recortado", args.mostrar)
    print("Tabla recortada:", tabla.shape)

    # --- Paso 2.3: separar las columnas -----------------------------------
    # Un recorte por columna (TIME, EVENT, REMARKS). Así eliminamos las líneas
    # verticales y Tesseract no mezcla el texto de columnas distintas.
    # Se recorta desde la imagen original para usar coordenadas absolutas.
    columnas = {}
    for i, (nombre, (x1, x2)) in enumerate(COLUMNAS.items(), start=1):
        columnas[nombre] = img[CUERPO_Y1:CUERPO_Y2, x1:x2]
        guardar_y_mostrar(columnas[nombre], f"02_{i}_columna_{nombre}.png",
                          f"Columna {nombre.upper()}", args.mostrar)
        print(f"Columna {nombre}:", columnas[nombre].shape)


if __name__ == "__main__":
    main()
