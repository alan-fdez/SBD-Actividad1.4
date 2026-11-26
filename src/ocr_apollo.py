"""
OCR del Flight Plan del Apollo 11 (página 3-i, fase de ascenso).

Convierte la tabla escaneada de data/apollo11_ascent_timeline.webp
en un CSV estructurado usando OpenCV (preprocesado) y PyTesseract (OCR).

Uso:
    uv run python src/ocr_apollo.py            # procesa y guarda resultados
    uv run python src/ocr_apollo.py --mostrar  # además enseña cada paso con matplotlib
"""

import argparse
import csv
import difflib
import os
import re
import shutil
from pathlib import Path

import cv2
import pytesseract
from matplotlib import pyplot as plt
from PIL import Image

# ---------------------------------------------------------------------------
# Rutas (relativas a la raíz del proyecto, funcionan desde cualquier carpeta)
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
RUTA_IMAGEN = RAIZ / "data" / "apollo11_ascent_timeline.webp"
DIR_IMAGENES = RAIZ / "output" / "images"
RUTA_CSV = RAIZ / "output" / "resultado.csv"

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

# Quién puede informar en el Flight Plan (glosario NASA):
#   LCC = Launch Control Center, CDR = Commander,
#   MCC = Mission Control Center, LMP = Lunar Module Pilot
ACTORES_VALIDOS = ["LCC", "CDR", "MCC", "LMP"]

# Uno o más prefijos "XXX:" al inicio del evento (con o sin espacio detrás,
# p. ej. "MCC: CDR:REPORT ...") y el resto del texto.
PATRON_ACTORES = re.compile(r"^((?:[A-Z0-9]{3}:\s*)+)(.*)$")


def configurar_tesseract() -> str:
    """Localiza el ejecutable de Tesseract y se lo indica a pytesseract.

    Orden de búsqueda:
      1. Variable de entorno TESSERACT_CMD (para otros equipos/rutas).
      2. Tesseract en el PATH del sistema (Linux/macOS normalmente).
      3. Ruta de instalación por defecto en Windows.
    """
    candidatos = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    ]
    for ruta in candidatos:
        if ruta and Path(ruta).is_file():
            pytesseract.pytesseract.tesseract_cmd = ruta
            return ruta
    raise FileNotFoundError(
        "No se encontró Tesseract. Instálalo o indica su ruta con la "
        "variable de entorno TESSERACT_CMD."
    )


def preprocesar(imagen, escala: float = 2.0):
    """Prepara un recorte para el OCR: grises -> escalado -> binarizado Otsu.

    - Grises: el color no aporta información para leer texto.
    - Escalado: las letras miden ~17 px de alto; Tesseract rinde mejor con
      ~30 px, así que se duplica el tamaño (INTER_CUBIC suaviza los bordes).
    - Otsu: calcula automáticamente el umbral que separa tinta (oscuro) de
      papel (claro) a partir del histograma, y deja la imagen en blanco/negro.
    """
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    grande = cv2.resize(gris, None, fx=escala, fy=escala,
                        interpolation=cv2.INTER_CUBIC)
    umbral, binaria = cv2.threshold(grande, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binaria, umbral


def lineas_con_posicion(binaria, config: str) -> list[dict]:
    """OCR con posición: devuelve cada línea de texto con su caja vertical.

    image_to_data devuelve una entrada por palabra con su bounding box y los
    índices (bloque, párrafo, línea) a los que pertenece. Agrupamos las
    palabras por línea y nos quedamos con el borde superior/inferior.
    """
    datos = pytesseract.image_to_data(Image.fromarray(binaria), lang="eng",
                                      config=config,
                                      output_type=pytesseract.Output.DICT)
    lineas = {}
    for i, palabra in enumerate(datos["text"]):
        if not palabra.strip():          # entradas vacías = bloques/líneas
            continue
        clave = (datos["block_num"][i], datos["par_num"][i], datos["line_num"][i])
        arriba = datos["top"][i]
        abajo = arriba + datos["height"][i]
        linea = lineas.setdefault(clave, {"top": arriba, "bottom": abajo, "palabras": []})
        linea["top"] = min(linea["top"], arriba)
        linea["bottom"] = max(linea["bottom"], abajo)
        linea["palabras"].append(palabra)

    resultado = [{"top": l["top"], "bottom": l["bottom"],
                  "texto": " ".join(l["palabras"])} for l in lineas.values()]
    return sorted(resultado, key=lambda l: l["top"])


def unir_lineas_partidas(lineas: list[dict], hueco_max: int = 15) -> list[dict]:
    """Une líneas que son continuación de la anterior (mismo texto partido).

    Medido en la imagen escalada x2: entre líneas de un mismo texto hay
    2-7 px de hueco; entre filas distintas de la tabla, 27 px o más.
    """
    bloques = []
    for linea in lineas:
        if bloques and linea["top"] - bloques[-1]["bottom"] < hueco_max:
            bloques[-1]["texto"] += " " + linea["texto"]
            bloques[-1]["bottom"] = linea["bottom"]
        else:
            # el centro de la PRIMERA línea es el que se alinea con su fila
            bloques.append({**linea, "centro": (linea["top"] + linea["bottom"]) / 2})
    return bloques


def construir_filas(tiempos: list[dict], *otras_columnas: list[dict]) -> list[list[str]]:
    """Alinea las columnas fila a fila usando la coordenada vertical.

    Cada línea de TIME es una fila. Cada bloque de las demás columnas se
    asigna a la fila cuyo centro vertical está más cerca. Funciona porque
    todas las columnas se recortaron con la misma altura (paso 2.3).
    """
    filas = [[t["texto"]] + [""] * len(otras_columnas) for t in tiempos]
    for c, bloques in enumerate(otras_columnas, start=1):
        for bloque in bloques:
            fila = min(range(len(tiempos)),
                       key=lambda i: abs(tiempos[i]["centro"] - bloque["centro"]))
            filas[fila][c] = (filas[fila][c] + " " + bloque["texto"]).strip()
    return filas


def corregir_actor(actor: str) -> str:
    """Corrige un actor mal leído buscando el más parecido entre los válidos.

    La fuente del documento hace que Tesseract lea "CDR" como "COR". En vez
    de escribir esa corrección a mano, se busca el actor válido más similar
    (difflib): "COR" se parece un 67% a "CDR" y un 33% o menos al resto.
    """
    if actor in ACTORES_VALIDOS:
        return actor
    parecidos = difflib.get_close_matches(actor, ACTORES_VALIDOS, n=1, cutoff=0.6)
    if parecidos:
        print(f"  Corregido actor: {actor} -> {parecidos[0]}")
        return parecidos[0]
    print(f"  Aviso: actor desconocido '{actor}', se deja tal cual")
    return actor


def limpiar_fila(time: str, event: str, remarks: str) -> dict:
    """Limpia una fila y separa el actor del evento."""
    # Espacios múltiples -> uno solo
    time, event, remarks = (re.sub(r"\s+", " ", s).strip() for s in (time, event, remarks))

    # "- 00:09" -> "-00:09"
    time = re.sub(r"^-\s+", "-", time)

    # "LCC: CDR: REPORT LIFT-OFF" -> actor "LCC;CDR", event "REPORT LIFT-OFF"
    actor = ""
    coincidencia = PATRON_ACTORES.match(event)
    if coincidencia:
        actores = re.findall(r"([A-Z0-9]{3}):", coincidencia.group(1))
        actor = ";".join(corregir_actor(a) for a in actores)
        event = coincidencia.group(2).strip()

    return {"time": time, "actor": actor, "event": event, "remarks": remarks}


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

    # --- Paso 2.4: preprocesar cada columna -------------------------------
    procesadas = {}
    for i, (nombre, col) in enumerate(columnas.items(), start=1):
        procesadas[nombre], umbral = preprocesar(col)
        guardar_y_mostrar(procesadas[nombre], f"03_{i}_preprocesada_{nombre}.png",
                          f"Columna {nombre.upper()} preprocesada", args.mostrar)
        print(f"Preprocesada {nombre}: {procesadas[nombre].shape}, "
              f"umbral Otsu = {umbral:.0f}")

    # =======================================================================
    # PASO 3: Conversión a string
    # =======================================================================
    print("\nTesseract:", configurar_tesseract())

    # --psm 6: trata cada recorte como un único bloque de texto uniforme
    # (por defecto Tesseract intenta detectar párrafos/columnas, cosa que
    # aquí ya hemos resuelto al separar las columnas a mano).
    CONFIG_OCR = "--psm 6"
    textos = {}
    for nombre, binaria in procesadas.items():
        pil_img = Image.fromarray(binaria)          # array numpy -> imagen PIL
        textos[nombre] = pytesseract.image_to_string(pil_img, lang="eng",
                                                     config=CONFIG_OCR)
        print(f"\n----- OCR columna {nombre.upper()} -----")
        print(textos[nombre].strip())

    # =======================================================================
    # PASO 4: Limpiar y formatear el resultado
    # =======================================================================

    # --- Paso 4.1: estructurar en filas -----------------------------------
    # image_to_string pierde la posición: no sabemos a qué fila pertenece
    # cada REMARK ni que "INITIATE" continúa la fila 00:15. Repetimos el OCR
    # con image_to_data, que da las coordenadas de cada línea.
    bloques = {nombre: unir_lineas_partidas(lineas_con_posicion(binaria, CONFIG_OCR))
               for nombre, binaria in procesadas.items()}
    filas = construir_filas(bloques["time"], bloques["event"], bloques["remarks"])

    print(f"\n----- Tabla estructurada ({len(filas)} filas) -----")
    for time, event, remarks in filas:
        print(f"{time:>8} | {event:<45} | {remarks}")

    # --- Paso 4.2: limpiar el texto y separar el actor --------------------
    print("\n----- Limpieza -----")
    registros = [limpiar_fila(*fila) for fila in filas]

    print(f"\n----- Tabla limpia ({len(registros)} filas) -----")
    for r in registros:
        print(f"{r['time']:>7} | {r['actor']:<8} | {r['event']:<36} | {r['remarks']}")

    # =======================================================================
    # PASO 5: Guardar el resultado en un archivo de texto (CSV)
    # =======================================================================
    # - utf-8-sig: UTF-8 con BOM para que Excel muestre bien el "°".
    # - newline="": evita líneas en blanco extra entre filas en Windows.
    # - DictWriter entrecomilla solo los campos con comas (p. ej. el primer
    #   REMARK), así esas comas no se confunden con separadores de columna.
    with open(RUTA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "actor", "event", "remarks"])
        writer.writeheader()
        writer.writerows(registros)
    print(f"\nCSV guardado en: {RUTA_CSV} ({len(registros)} filas)")


if __name__ == "__main__":
    main()
