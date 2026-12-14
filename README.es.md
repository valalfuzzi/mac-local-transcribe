**Español** · [English](README.md)

![mac-local-transcribe](assets/banner.png)

# mac-local-transcribe

Transcripción gratis y privada en tu Mac: le das un audio o un video y te devuelve un `.txt` y un `.srt`.

## Qué es esto

Un script pequeño que convierte grabaciones (reuniones, entrevistas, clases, videos) en texto y subtítulos con Whisper, corriendo en tu propia Mac. El audio nunca sale de tu computadora y no necesitas cuenta ni llave de API. Funciona en español, inglés y los demás idiomas que conoce Whisper; detecta el idioma solo.

## El problema que resuelve

Los servicios de transcripción cobran por minuto y te piden subir tus grabaciones. Correr Whisper en tu Mac es gratis, pero la forma obvia de hacerlo se queda pegada: en una Mac de 16 GB, un archivo de una hora más el modelo no caben en memoria, macOS empieza a usar el disco como memoria y la corrida nunca termina. Este script resuelve eso por ti.

## Cómo instalarlo

Necesitas una Mac con Apple Silicon (M1 o más nueva) y [Homebrew](https://brew.sh).

1. Abre la Terminal e instala ffmpeg y un Python reciente:
   ```bash
   brew install ffmpeg python
   ```
2. Descarga este repo y prepáralo:
   ```bash
   git clone https://github.com/valalfuzzi/mac-local-transcribe.git
   cd mac-local-transcribe
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```
3. Transcribe tu primer archivo (la primera vez descarga el modelo, unos 1,6 GB, una sola vez):
   ```bash
   .venv/bin/python transcribe.py ~/Downloads/mi-grabacion.mp4
   ```

**Sabrás que funcionó cuando** aparezcan `mi-grabacion.txt` y `mi-grabacion.srt` al lado de tu archivo.

## Cómo usarlo

```bash
.venv/bin/python transcribe.py entrevista.m4a                # .txt + .srt al lado del archivo
.venv/bin/python transcribe.py *.mp4 --out transcripciones   # varios archivos, una carpeta de salida
.venv/bin/python transcribe.py charla.mov --language es      # sin detectar el idioma
.venv/bin/python transcribe.py demo.mp4 --prompt "Acme, Jo Lin"  # para que escriba bien los nombres
.venv/bin/python transcribe.py clip.mov --words              # además clip.words.json, para editar video
```

## Así se ve

![Ejemplo en la Terminal: un archivo de 47 minutos transcrito en 3,4 minutos y las primeras líneas del .srt (ejemplo inventado)](assets/example.png)

*Ejemplo inventado. El nombre del archivo, los números y el texto no son reales.*

```mermaid
flowchart LR
  A[audio o video] --> B[ffmpeg: WAV a 16 kHz]
  B --> C[trozos de 10 minutos]
  C --> D[Whisper en tu Mac]
  D --> E[se vuelven a unir los tiempos]
  E --> F[.txt + .srt]
```

## Por qué está hecho así

Tres reglas, aprendidas rompiéndolas:

1. **Primero corta el audio en trozos de 10 minutos.** Con un archivo de 40 minutos entero, una Mac de 16 GB pasó más de 40 minutos con el swap casi lleno y nunca terminó. En trozos, la misma Mac (una M4) va a unas 14 veces el tiempo real: una hora de audio en unos 4 o 5 minutos.
2. **Carga el modelo desde tu disco.** Después de la primera descarga, le pasa a Whisper la copia local y activa el modo sin conexión (`HF_HUB_OFFLINE=1`). Si no, consulta HuggingFace en cada corrida y falla sin internet.
3. **Los tiempos por palabra van apagados salvo que los pidas.** `--words` es unas 14 veces más lento (casi 1x tiempo real). Para subtítulos no hace falta; para cortar video en palabras exactas, sí.

Y una advertencia: **no midas la velocidad con una prueba corta.** Un clip de 5 minutos no dice nada de un archivo de 40, porque el límite es la memoria, no el procesamiento. El script te muestra la velocidad real de cada archivo completo.

Es seguro porque solo lee los archivos que le das y escribe los resultados al lado (o en `--out`). No sube nada; lo único que usa internet es la descarga del modelo, una sola vez.

<details>
<summary>Detalles técnicos</summary>

- **Stack:** Python 3.10+, [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) con `mlx-community/whisper-large-v3-turbo`, ffmpeg.
- **Cómo funciona:** ffmpeg pasa la entrada a PCM mono de 16 kHz y la divide con el muxer de segmentos (`-c copy`). El inicio de cada trozo sale de su duración real (leída con `wave`), así los tiempos no se corren. Whisper corre trozo por trozo; los segmentos y las palabras se desplazan según ese inicio y se unen. Si el último trozo dura menos de 1 segundo, se salta, porque Whisper inventa texto con una fracción de segundo de casi silencio.
- **Dónde está el modelo:** en la caché de HuggingFace (`HF_HUB_CACHE`, `HF_HOME/hub` o `~/.cache/huggingface/hub`). Solo cuenta una copia que tenga `config.json`, para no usar una descarga a medias. `mlx_whisper` se importa después de fijar `HF_HUB_OFFLINE`, porque huggingface_hub lo lee al importarse.
- **Limitaciones:** no identifica quién habla. Una palabra que cae justo en el borde entre dos trozos puede salir cortada o repetida. Solo Apple Silicon.
- **Pruebas:** `python3 -m unittest discover -s tests`. Cubren los trozos, los tiempos, la unión, el SRT y la búsqueda del modelo con stubs: sin modelo, sin ffmpeg, sin red.

</details>

## Preguntas

- Lo comparto tal cual: [abre un issue](https://github.com/valalfuzzi/mac-local-transcribe/issues) y lo reviso cuando pueda.
- Licencia MIT.

## Más herramientas así

Publico herramientas gratis como esta en mi newsletter, [Val en Nerd Heart](https://valatnerdheart.substack.com).

## Quién lo hizo

Lo hice yo, [Valeria Alfuzzi](https://www.valeriaalfuzzi.com), consultora de Notion y arquitecta de sistemas con IA en [Nerd Heart](https://nerdheart.net). Si quieres algo así para tu negocio, o tienes una idea para mejorarlo, escríbeme a [team@nerdheart.net](mailto:team@nerdheart.net) o pasa por [valeriaalfuzzi.com](https://www.valeriaalfuzzi.com).
