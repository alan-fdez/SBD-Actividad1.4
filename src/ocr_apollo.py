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
# que corresponden a las líneas de la tabla. Se deja un pequeño margen para
# no incluir el propio trazo de la línea en el recorte.
# ---------------------------------------------------------------------------
CUERPO_Y1, CUERPO_Y2 = 263, 1083   # entre la línea bajo la cabecera y el pie
CUERPO_X1, CUERPO_X2 = 125, 1400   # entre los bordes izquierdo y derecho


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


if __name__ == "__main__":
    main()
