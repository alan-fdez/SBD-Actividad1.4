# OCR del Flight Plan del Apollo 11

Actividad 1.4 de **Sistemas de Big Data**: transformar datos no estructurados (una imagen escaneada) en un conjunto de datos estructurado (CSV) mediante procesamiento de imágenes con **OpenCV** y reconocimiento óptico de caracteres (OCR) con **PyTesseract**.

## Imagen de trabajo

`data/apollo11_ascent_timeline.webp`: página 3-i del *Flight Plan* de la misión Apollo 11 (fase de ascenso). Es una tabla con tres columnas:

| Columna   | Contenido                                               |
|-----------|---------------------------------------------------------|
| `TIME`    | Tiempo relativo al despegue (`-00:09` … `03:21`)        |
| `EVENT`   | Quién informa (`LCC`, `CDR`, `MCC`, `LMP`) y del qué    |
| `REMARKS` | Observaciones (altitudes, datos del lanzamiento, etc.)  |

## Requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) para gestionar el entorno
- **Tesseract OCR** instalado en el sistema (no es un paquete de Python):
  - Windows: instalador de [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) o `winget install UB-Mannheim.TesseractOCR`
    (ruta por defecto: `C:\Program Files\Tesseract-OCR\tesseract.exe`)
  - macOS: `brew install tesseract`
  - Linux: `sudo apt install tesseract-ocr`

## Instalación

```bash
git clone https://github.com/alan-fdez/SBD-Actividad1.4.git
cd SBD-Actividad1.4
uv sync
```

`uv sync` crea el entorno virtual `.venv/` e instala las versiones exactas fijadas en `uv.lock` (opencv-python, pytesseract, pillow, matplotlib).

## Uso

> *Pendiente: se completará cuando el script esté implementado.*

## Estructura del proyecto

```
.
├── data/                 # Imagen original
├── output/
│   └── images/           # Imágenes procesadas (cada paso del preprocesado)
├── src/                  # Código fuente
├── pyproject.toml        # Dependencias del proyecto
└── uv.lock               # Versiones exactas de las dependencias
```

## Proceso

> *Pendiente: se documentará cada paso (recorte, preprocesado, OCR, limpieza y exportación).*

## Resultados y limitaciones

> *Pendiente.*
