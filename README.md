<p align="center">
  <img src="TranscriptorX.png" alt="TranscriptorX Logo" width="120"/>
</p>

# 🎙️ TranscriptorX - Transcriptor de Video → Texto (Whisper + Tkinter)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Whisper](https://img.shields.io/badge/Whisper-faster--whisper-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20Mac-lightgrey)

Aplicación de escritorio en **Python** con interfaz gráfica (Tkinter) para **transcribir automáticamente audios o videos a texto**, utilizando el modelo **Whisper** a través de la librería [faster-whisper](https://github.com/guillaumekln/faster-whisper).

Convierte tus videos en texto plano (`.txt`) y subtítulos sincronizados (`.srt`).  
Además, incluye una opción de **versión limpia** que corrige espacios, puntuación y elimina repeticiones innecesarias, sin alterar los términos técnicos (ideal para usar luego con IA para resúmenes, mapas conceptuales, apuntes, etc.).

---

## 🚀 Características

- ✅ Interfaz gráfica con **Tkinter** (sin congelarse: procesamiento en un hilo).
- ✅ **Audio y Video**: selecciona cualquier archivo y se normaliza a WAV 16k mono (seguro).
- ✅ Modelos Whisper disponibles: `base`, `small`, `medium`, `large-v3`.
- ✅ Soporte **CPU** y **GPU (CUDA)** si tienes NVIDIA.
- ✅ Idioma: **auto** o forzado a `es` / `en`.
- ✅ Segmentación automática de audios largos (por defecto cada **10 min**).
- ✅ Barra de progreso y **botón Cancelar** (mata ffmpeg y el proceso de transcripción).
- ✅ Exporta:
  - **TXT**: texto transcrito
  - **SRT**: subtítulos
  - **TXT limpio** (opcional)
- ✅ **VAD (Voice Activity Detection)** automático cuando hay `onnxruntime`. Si no está, continúa sin VAD.
- ✅ Descarga del modelo a carpeta de usuario (sin symlinks/hardlinks) para evitar **WinError 1314**:
  - Windows: `%LOCALAPPDATA%/TranscriptorX/models`
  - Linux/Mac: `~/.cache/TranscriptorX/models`
- ✅ Compatible con **Windows / Linux / Mac**.

---

## 🎧 Formatos compatibles

- **Video**: `.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, …
- **Audio**: `.wav`, `.mp3`, `.m4a`, `.aac`, `.ogg`, `.flac`, `.wma`, `.opus`, …

> Cualquier archivo seleccionado se **re-encoda a WAV 16k mono** temporalmente (`tmp_segments/<archivo>.whisper.wav`) para evitar errores al leer/escribir el mismo archivo.

---

## 📥 Instalación (modo desarrollo)

### 1. Requisitos previos
- Python **3.9+**
- [FFmpeg](https://ffmpeg.org/download.html) instalado o incluido con `imageio[ffmpeg]`
- (Opcional) GPU NVIDIA con CUDA para aceleración.
- **Git** (opcional)

### 2. Clonar el repositorio
```bash
git clone https://github.com/cartolin/TranscriptorX.git
cd TranscriptorX
```

### 3. Publicar
En caso se desee publicar para producción nuevas versiones
```bash
pyinstaller index.py ^
  --onefile ^
  --noconsole ^
  --name "TranscriptorX_v0.2" ^
  --icon=icono.ico ^
  --version-file=version_info.txt ^
  --clean ^
  --collect-binaries imageio_ffmpeg ^
  --collect-all faster_whisper ^
  --collect-all ctranslate2 ^
  --collect-all sentencepiece ^
  --collect-all tokenizers ^
  --collect-all certifi ^
  --collect-all onnxruntime
```
