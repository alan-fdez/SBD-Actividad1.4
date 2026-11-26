# OCR del Flight Plan del Apollo 11

Actividad 1.4 de **Sistemas de Big Data**: transformar datos no estructurados (una imagen escaneada) en un conjunto de datos estructurado (CSV) mediante procesamiento de imágenes con **OpenCV** y reconocimiento óptico de caracteres (OCR) con **PyTesseract**.

## Objetivos

- Comprender cómo se puede extraer información estructurada desde imágenes y los problemas que emergen de ello.
- Aplicar técnicas de preprocesamiento de imágenes con OpenCV.
- Utilizar OCR para reconocer texto en imágenes (pytesseract).
- Exportar los resultados a un formato estructurado (CSV).

## Imagen de trabajo

[`data/apollo11_ascent_timeline.webp`](data/apollo11_ascent_timeline.webp): página 3-i del *Flight Plan* de la misión Apollo 11 (fase de ascenso). Es una tabla con tres columnas:

| Columna   | Contenido                                               |
|-----------|---------------------------------------------------------|
| `TIME`    | Tiempo relativo al despegue (`-00:09` … `03:21`)        |
| `EVENT`   | Quién informa (`LCC`, `CDR`, `MCC`, `LMP`) y de qué     |
| `REMARKS` | Observaciones (altitudes, datos del lanzamiento, etc.)  |

## Uso rápido

```bash
git clone https://github.com/alan-fdez/SBD-Actividad1.4.git
cd SBD-Actividad1.4
uv sync                                   # crea .venv e instala dependencias
uv run python src/ocr_apollo.py           # genera imágenes y CSV en output/
uv run python src/ocr_apollo.py --mostrar # además muestra cada paso con matplotlib
```

Si Tesseract está instalado en una ruta no estándar, indícala con la variable de entorno `TESSERACT_CMD`:

```bash
# Windows (PowerShell)
$env:TESSERACT_CMD = "D:\ruta\a\tesseract.exe"
# Linux / macOS
export TESSERACT_CMD=/ruta/a/tesseract
```

---

## Paso 0: Repositorio

Proyecto versionado en GitHub con commits pequeños y descriptivos siguiendo [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `chore:`, `docs:`): cada paso del enunciado tiene su propio commit.

## Paso 1: Instalación de librerías y ejecutables

**Librerías de Python**, gestionadas con [uv](https://docs.astral.sh/uv/) (Python 3.12+). Están declaradas en `pyproject.toml` y sus versiones exactas fijadas en `uv.lock`, de modo que `uv sync` reproduce el mismo entorno en cualquier equipo:

- `opencv-python`: procesado de imagen
- `pytesseract`: puente entre Python y el motor Tesseract
- `pillow`: conversión de array a imagen PIL
- `matplotlib`: visualización de cada paso

**Tesseract OCR** (no es un paquete de Python, se instala en el sistema):

- Windows: instalador de [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) o `winget install UB-Mannheim.TesseractOCR`
- macOS: `brew install tesseract`
- Linux: `sudo apt install tesseract-ocr`

Ruta de instalación usada: `C:\Program Files\Tesseract-OCR\tesseract.exe` (Tesseract 5.4.0, idioma `eng`).

El script busca Tesseract automáticamente en este orden: variable `TESSERACT_CMD` → `PATH` del sistema → ruta por defecto de Windows.

## Paso 2: Leer imagen, procesarla y obtener el procesado

### 2.1 Carga
`cv2.imread()` sobre la imagen original (1571 × 1196 px, BGR).

### 2.2 Recorte del cuerpo de la tabla
Se eliminan agujeros de anilla, título, cabecera y pie de página con `img[fila1:fila2, columna1:columna2]`.

Las coordenadas no se eligieron a ojo: se binarizó la imagen y se contaron los píxeles negros de cada fila y columna; las líneas de la tabla son las que superan el 50 % de su longitud.

![Tabla recortada](output/images/01_tabla_recortada.png)

### 2.3 Separación de columnas
Un recorte por columna (TIME, EVENT, REMARKS) para que Tesseract no mezcle el texto de columnas distintas ni lea las líneas verticales como `|` o `I`. Las tres comparten la misma altura, lo que permite alinearlas después por coordenada vertical.

| TIME | EVENT | REMARKS |
|:---:|:---:|:---:|
| ![](output/images/02_1_columna_time.png) | ![](output/images/02_2_columna_event.png) | ![](output/images/02_3_columna_remarks.png) |

### 2.4 Preprocesado de cada columna

| Transformación | Motivo |
|---|---|
| Escala de grises | El color no aporta información para leer texto |
| Escalado ×2 (`INTER_CUBIC`) | Las letras miden ~17 px; Tesseract rinde mejor con ~30 px |
| Binarizado con Otsu | Calcula automáticamente el umbral tinta/papel a partir del histograma (sale ~150 en las tres columnas, señal de iluminación uniforme) |

| TIME | EVENT | REMARKS |
|:---:|:---:|:---:|
| ![](output/images/03_1_preprocesada_time.png) | ![](output/images/03_2_preprocesada_event.png) | ![](output/images/03_3_preprocesada_remarks.png) |

## Paso 3: Conversión a string

Cada columna preprocesada se convierte a imagen PIL (`Image.fromarray`) y se reconoce con `pytesseract.image_to_string(..., lang="eng", config="--psm 6")`. El modo `--psm 6` trata el recorte como un único bloque de texto, ya que la estructura de columnas se resolvió manualmente en el paso 2.

**Resultado:** TIME y REMARKS se reconocen sin errores (incluso `OPPORTUNITY`, cuya segunda `P` está mal impresa en el original). En EVENT el único error es **`CDR` leído como `COR`** en 6 de 11 apariciones.

Siguiendo el enunciado se volvió al paso 2 para intentar corregirlo con el preprocesado. Se probaron 11 variantes (escala ×1 a ×4 con y sin binarizar, erosión, dilatación, desenfoque gaussiano) y **ninguna lo resolvía**; la configuración elegida (×2 + Otsu) era de las mejores. El error se debe a la propia fuente de máquina de escribir, en la que la `D` es casi redonda, así que se corrige en el paso 4.

## Paso 4: Limpiar y formatear el resultado

### 4.1 Estructuración en filas
`image_to_string` pierde la posición del texto, así que no se sabe a qué fila pertenece cada observación. Por eso se repite el OCR con `image_to_data`, que devuelve la caja de cada palabra:

1. Se agrupan las palabras por línea y se obtiene su posición vertical.
2. Se unen las líneas partidas (hueco < 15 px), como `ROLL AND PITCH PROGRAM` + `INITIATE` o las 3 líneas del primer REMARK. Medido: 2–7 px dentro de un mismo texto frente a ≥ 27 px entre filas.
3. Cada bloque de EVENT y REMARKS se asigna a la fila de TIME cuyo centro vertical está más cerca.

### 4.2 Limpieza
- **Separación del actor** con la regex `^((?:[A-Z0-9]{3}:\s*)+)(.*)$`: `LCC: CDR: REPORT LIFT-OFF` → actor `LCC;CDR`, evento `REPORT LIFT-OFF`.
- **Corrección de actores** con `difflib.get_close_matches` contra la lista de válidos (`LCC` Launch Control Center, `CDR` Commander, `MCC` Mission Control Center, `LMP` Lunar Module Pilot): `COR` → `CDR` (67 % de similitud). Solo se aplica a la columna actor, nunca al texto del evento.
- **Normalización:** espacios múltiples a uno y `- 00:09` → `-00:09`.

## Paso 5: Guardar el resultado

[`output/resultado.csv`](output/resultado.csv), con columnas `time, actor, event, remarks`, escrito con `csv.DictWriter` (entrecomilla los campos con comas) en `utf-8-sig` para que Excel muestre correctamente el símbolo `°`.

| time | actor | event | remarks |
|---|---|---|---|
| -00:09 | LCC | REPORT IGNITION | FIRST OPPORTUNITY LIFT-OFF JULY 16, 0932 EDT, 72° LA, TARGETED FOR LANDING SITE 2. LIFT-OFF: 1332 GMT |
| 00:00 | LCC;CDR | REPORT LIFT-OFF | |
| 00:02 | CDR | REPORT YAW MNVR | |
| 00:10 | LCC | REPORT CLEAR OF TOWER | |
| 00:15 | CDR | REPORT ROLL AND PITCH PROGRAM INITIATE | |
| 00:32 | CDR | REPORT ROLL COMPLETE | |
| 00:42 | MCC | REPORT MARK MODE IB | PROP DUMP TO RCS CMD |
| 00:51 | LMP | REPORT CABIN PRESS DECREASING | ALTITUDE 14,00 ft |
| 01:21 | | MAX Q | |
| 01:56 | MCC | REPORT MARK MODE IC | ALTITUDE 100,000 ft |
| 02:00 | MCC;CDR | REPORT GO/NO GO FOR STAGING | |
| 02:15 | CDR | REPORT INBOARD OUT | |
| 02:41 | CDR | REPORT OUTBOARD OUT | |
| 02:42 | CDR | REPORT STAGING/SII IGNITION | |
| 03:12 | CDR | REPORT S-II SEP LIGHT OUT | |
| 03:17 | CDR | REPORT TWR JETT AND MODE II | |
| 03:21 | CDR | REPORT GUIDANCE | |

> Excel en español usa `;` como separador por defecto: si al abrir el CSV con doble clic aparece todo en una columna, importarlo desde *Datos → Desde texto/CSV*.

---

## Resultados y limitaciones

**Precisión final:** las 17 filas coinciden con el documento original tras la limpieza. Antes de ella, el único error del OCR era `CDR` → `COR` (6 casos).

**Problemas encontrados:**

- **Escaneo ligeramente inclinado.** Las líneas de la tabla se desplazan hasta 11 px de un extremo a otro (p. ej. la línea bajo la cabecera va de y=253 a y=264), por lo que se colaban en los recortes. Se resolvió ampliando los márgenes tras medir cada línea a distintas alturas.
- **Confusión `D`/`O` por la tipografía.** No se pudo resolver con preprocesado; se corrigió con conocimiento del dominio (lista cerrada de actores).
- **Pérdida de la posición con `image_to_string`.** Obligó a usar `image_to_data` para reconstruir las filas.
- **`ALTITUDE 14,00 ft`.** Está impreso así en el original (probablemente 14,000 ft). Se mantiene tal cual: corregirlo sería inventar datos, no extraerlos.

**Limitaciones:**

- Las coordenadas de recorte son fijas para esta imagen; otra página del Flight Plan requeriría medirlas de nuevo (o detectar las líneas automáticamente con transformaciones morfológicas o Hough).
- La alineación por coordenada vertical asume que cada fila empieza con un tiempo en la columna TIME.

## Estructura del proyecto

```
.
├── data/
│   └── apollo11_ascent_timeline.webp   # Imagen original
├── output/
│   ├── images/                         # Imágenes procesadas de cada paso
│   └── resultado.csv                   # Resultado estructurado
├── src/
│   └── ocr_apollo.py                   # Script completo (pasos 2 a 5)
├── pyproject.toml                      # Dependencias del proyecto
└── uv.lock                             # Versiones exactas de las dependencias
```
