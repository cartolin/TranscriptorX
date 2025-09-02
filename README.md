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

- ✅ Interfaz gráfica amigable con **Tkinter**.
- ✅ Selección de modelo Whisper (`base`, `small`, `medium`, `large-v3`).
- ✅ Soporte CPU y GPU (si tienes NVIDIA con CUDA).
- ✅ Opción de **autodetección de idioma** o forzar a `es` (Español) o `en` (Inglés).
- ✅ Segmentación automática de audios largos (ej. cada 10 min).
- ✅ Barra de progreso y **botón de cancelar** durante la transcripción.
- ✅ Exporta en:
  - **TXT**: texto transcrito.
  - **SRT**: subtítulos listos para video.
  - **TXT limpio** (opcional): corrige puntuación y espacios, elimina repeticiones evidentes.
- ✅ Descarga de modelos en carpeta local `./models`, evitando errores de permisos en Windows (WinError 1314).
- ✅ Compatible con **Windows / Linux / Mac**.

---

## 📥 Instalación

### 1. Requisitos previos
- Python **3.9+**
- [FFmpeg](https://ffmpeg.org/download.html) instalado o incluido con `imageio[ffmpeg]`
- (Opcional) GPU NVIDIA con CUDA para aceleración.

### 2. Clonar el repositorio
```bash
git clone https://github.com/tuusuario/transcriptor-whisper.git
cd transcriptor-whisper
```

### 3. Publicar
En caso se desee publicar nuevas versiones
```bash
pyinstaller --noconsole --onefile --name "TranscriptorX_v0.1" --icon=icono.ico --version-file=version_info.txt --clean index.py
```
