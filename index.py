# GUI para transcribir video -> texto con faster-whisper (sin congelar la ventana)
# - Hilo de procesamiento + cola de mensajes (log/progreso)
# - Botón Cancelar (termina FFmpeg y detiene transcripción)
# - Selector de idioma: Auto / Español / Inglés
# - Caché de modelos en carpeta de usuario (sin symlinks/hardlinks)
# - Post-edición mínima sin cambiar términos (limpieza de espacios/puntuación)
# Requisitos: pip install faster-whisper imageio[ffmpeg] huggingface_hub onnxruntime

import os
import re
import queue
import shutil
import threading
import subprocess
from pathlib import Path
from dataclasses import dataclass

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ======== Carpeta de modelos segura (evita WinError 1314) ========
APP_NAME = "TranscriptorX"
if os.name == "nt":
    _appdata = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA") or str(Path.home() / ".cache")
    MODELS_DIR = Path(_appdata) / APP_NAME / "models"
else:
    MODELS_DIR = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / APP_NAME / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# HuggingFace: sin symlinks/hardlinks
os.environ.setdefault("HF_HOME", str(MODELS_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(MODELS_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_HARDLINKS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# VAD opcional: si onnxruntime existe, lo usamos; si no, seguimos sin VAD
try:
    import onnxruntime as _ort  # noqa: F401
    HAVE_ONNXRUNTIME = True
except Exception:
    HAVE_ONNXRUNTIME = False

from faster_whisper import WhisperModel

# ----------------- Config por defecto -----------------
DEFAULT_MODEL        = "base"      # "small", "medium", "large-v3"
DEFAULT_DEVICE       = "cpu"       # "cuda" si tienes NVIDIA
DEFAULT_COMPUTE      = "int8"      # en GPU usa "float16"
DEFAULT_SEG_SECONDS  = 600         # 10 min
DEFAULT_CPU_THREADS  = min(12, os.cpu_count() or 4)

DEFAULT_LANG         = "auto"                # "auto" | "es" | "en"
LANG_CHOICES         = ["auto", "es", "en"]

TMP_DIR = Path("tmp_segments")
OUT_TXT = Path("transcripcion.txt")
OUT_SRT = Path("transcripcion.srt")
OUT_CLEAN = Path("transcripcion_limpia.txt")

# Aceptados por el selector (solo informativo)
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac", ".wma", ".opus"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}

# ------------- Utilidades de FFmpeg / tiempo -------------
def ffmpeg_exe():
    try:
        subprocess.run(["ffmpeg","-version"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True)
        return "ffmpeg"
    except Exception:
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

def ffprobe_exe():
    try:
        subprocess.run(["ffprobe","-version"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True)
        return "ffprobe"
    except Exception:
        ff = ffmpeg_exe()
        if ff:
            cand = Path(ff).with_name("ffprobe")
            if cand.exists():
                return str(cand)
    return None

def get_duration_seconds(path: Path):
    probe = ffprobe_exe()
    if not probe: return None
    cmd = [probe, "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except Exception:
        return None

def parse_ffmpeg_time(line: str):
    m = re.search(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", line)
    if not m: return None
    h, m_, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h*3600 + m_*60 + s

# ----------------- Comunicación UI <-> worker -----------------
@dataclass
class Msg:
    kind: str  # 'log'|'progress'|'done'|'error'
    text: str = ""
    value: float = 0.0  # 0..100

# ----------------- Limpieza mínima (sin cambiar términos) -----------------
def clean_text_minimal(raw_text: str, dedup_words: bool = False) -> str:
    text = raw_text
    text = re.sub(r"\[(?:música|musica|aplausos|risa|audio_en_blanco|inaudible|silencio)[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?!\s|\n)", r"\1 ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text).strip()
    if dedup_words:
        text = re.sub(r"\b(\w+)(?:\s+\1){2,}\b", r"\1", text, flags=re.IGNORECASE)
    return text

# ----------------- Descarga robusta del modelo (sin symlinks) -----------------
def _download_model(model_name: str, log_fn):
    try:
        from huggingface_hub import snapshot_download
        import inspect
    except Exception as e:
        raise RuntimeError("Falta 'huggingface_hub'. Instala con: pip install huggingface_hub") from e

    repo_id = f"Systran/faster-whisper-{model_name}"
    log_fn(f"📦 Preparando modelo: {model_name}")
    log_fn(f"🔎 Modelo '{model_name}' no encontrado en {MODELS_DIR}.")
    log_fn(f"⬇️ Descargando modelo '{model_name}' a {MODELS_DIR}. Esto puede tardar (primera vez).")

    sig = inspect.signature(snapshot_download)
    kwargs = {"repo_id": repo_id}

    if "local_dir" in sig.parameters:
        kwargs["local_dir"] = str(MODELS_DIR)
        if "local_dir_use_symlinks" in sig.parameters:
            kwargs["local_dir_use_symlinks"] = False
        if "use_symlinks" in sig.parameters:
            kwargs["use_symlinks"] = False
    else:
        kwargs["cache_dir"] = str(MODELS_DIR)
        if "use_symlinks" in sig.parameters:
            kwargs["use_symlinks"] = False

    def _safe_snapshot_download(**kw):
        try:
            return snapshot_download(**kw)
        except TypeError:
            kw.pop("local_dir_use_symlinks", None)
            kw.pop("use_symlinks", None)
            return snapshot_download(**kw)

    try:
        _safe_snapshot_download(**kwargs)
    except OSError as e:
        if getattr(e, "winerror", None) == 1314:
            log_fn("⚠️ Sin privilegios de enlace en Windows. Reintentando con copia completa…")
            kwargs.pop("local_dir_use_symlinks", None)
            kwargs.pop("use_symlinks", None)
            _safe_snapshot_download(**kwargs)
        else:
            raise
    log_fn("✅ Modelo descargado.")

def _model_present(model_name: str) -> bool:
    name = f"models--Systran--faster-whisper-{model_name}"
    return any(p.name == name for p in MODELS_DIR.rglob(name))

# ----------------- Worker de pipeline -----------------
class PipelineWorker(threading.Thread):
    def __init__(self, video_path: Path, model_name: str, device: str, compute: str,
                 seg_sec: int, cpu_threads: int, keep_tmp: bool,
                 q: queue.Queue, cancel_evt: threading.Event,
                 language: str,
                 make_clean: bool,
                 dedup_reps: bool):
        super().__init__(daemon=True)
        self.video_path  = video_path
        self.model_name  = model_name
        self.device      = device
        self.compute     = compute
        self.seg_sec     = seg_sec
        self.cpu_threads = cpu_threads
        self.keep_tmp    = keep_tmp
        self.q           = q
        self.cancel_evt  = cancel_evt
        self.language    = language  # "auto" | "es" | "en"
        self.make_clean  = make_clean
        self.dedup_reps  = dedup_reps
        self._running_proc = None  # ffmpeg actual

    def log(self, s): self.q.put(Msg("log", s))
    def set_progress(self, p): self.q.put(Msg("progress", value=max(0,min(100,float(p)))))

    def _check_cancel(self):
        if self.cancel_evt.is_set():
            raise RuntimeError("⛔ Proceso cancelado por el usuario.")

    def _run_ffmpeg_with_progress(self, cmd, total_secs=None, base=0, span=20):
        self.log(">> " + " ".join(map(str, cmd)))
        self._running_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.PIPE, text=True, universal_newlines=True)
        last_p = 0
        for line in self._running_proc.stderr:
            self._check_cancel()
            if total_secs is not None:
                t = parse_ffmpeg_time(line)
                if t is not None and total_secs > 0:
                    frac = min(1.0, t / total_secs)
                    pcent = base + frac * span
                    if pcent - last_p >= 0.5:
                        last_p = pcent
                        self.set_progress(pcent)
        ret = self._running_proc.wait()
        self._running_proc = None
        if ret != 0:
            raise RuntimeError("FFmpeg falló.\n(revisa que el archivo no esté bloqueado y que haya espacio en disco)")

    def extract_audio(self) -> Path:
        """Normaliza SIEMPRE a WAV 16k mono s16 en tmp_segments/<stem>.whisper.wav.
        Funciona para video y para audio. Evita leer/escribir el mismo archivo.
        """
        exe = ffmpeg_exe()
        if not exe:
            raise RuntimeError("No se encontró ffmpeg. Instala ffmpeg o 'pip install imageio[ffmpeg]'.")

        TMP_DIR.mkdir(parents=True, exist_ok=True)
        in_path = self.video_path
        safe_wav = TMP_DIR / f"{in_path.stem}.whisper.wav"

        cmd = [
            exe, "-y",
            "-i", str(in_path),
            "-vn",                    # por si un contenedor de audio trae video vacío
            "-ac", "1",
            "-ar", "16000",
            "-sample_fmt", "s16",
            str(safe_wav)
        ]
        self._run_ffmpeg_with_progress(cmd, total_secs=get_duration_seconds(in_path), base=0, span=20)
        self.log(f"✅ Audio listo para transcribir: {safe_wav}")
        return safe_wav

    def segment_audio(self, input_wav: Path):
        exe = ffmpeg_exe()
        if not exe:
            raise RuntimeError("No se encontró ffmpeg para segmentar.")
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        for f in TMP_DIR.glob("part_*.wav"): f.unlink()
        pattern = str(TMP_DIR / "part_%03d.wav")
        cmd = [exe,"-y","-i",str(input_wav),"-f","segment","-segment_time",str(self.seg_sec),
               "-c","copy","-reset_timestamps","1",pattern]
        self._run_ffmpeg_with_progress(cmd, total_secs=None, base=20, span=10)  # 20→30%
        parts = sorted(TMP_DIR.glob("part_*.wav"))
        if not parts: raise RuntimeError("No se generaron segmentos.")
        self.log(f"✂️  Segmentos generados: {len(parts)}")
        return parts

    def _build_model(self):
        if not _model_present(self.model_name):
            _download_model(self.model_name, self.log)

        try:
            return WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute,
                cpu_threads=max(1, int(self.cpu_threads)),
                download_root=str(MODELS_DIR)
            )
        except OSError as e:
            if getattr(e, "winerror", None) == 1314:
                self.log("⚠️ Sin privilegios de enlace. Reintentando sin symlinks/hardlinks…")
                os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
                os.environ["HF_HUB_DISABLE_HARDLINKS"] = "1"
                return WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute,
                    cpu_threads=max(1, int(self.cpu_threads)),
                    download_root=str(MODELS_DIR)
                )
            raise

    def transcribe(self, parts):
        self.log(f"🧠 Cargando modelo: {self.model_name} | device={self.device} | compute={self.compute} | cpu_threads={self.cpu_threads}")
        model = self._build_model()

        lang = None if (self.language in ("", None, "auto")) else self.language

        # VAD solo si onnxruntime está disponible
        use_vad = HAVE_ONNXRUNTIME
        if not HAVE_ONNXRUNTIME:
            self.log("ℹ️ onnxruntime no está disponible; se desactiva VAD (vad_filter=False).")

        with open(OUT_TXT, "w", encoding="utf-8") as f_txt, open(OUT_SRT, "w", encoding="utf-8") as f_srt:
            idx = 1
            base_offset = 0.0
            n = len(parts)
            for i, wav in enumerate(parts, start=1):
                self._check_cancel()
                self.log(f"🔎 Segmento {i}/{n} → {wav.name}")
                segments, info = model.transcribe(
                    str(wav),
                    language=lang,
                    task="transcribe",
                    beam_size=5,
                    vad_filter=use_vad,
                    chunk_length=30,
                    condition_on_previous_text=False,
                    temperature=[0.0, 0.2, 0.4, 0.6],
                    no_speech_threshold=0.45,
                    compression_ratio_threshold=2.4,
                )
                for seg in segments:
                    text = (seg.text or "").strip()
                    if not text: continue
                    start = seg.start + base_offset
                    end   = seg.end + base_offset
                    f_txt.write(text + "\n")
                    f_srt.write(f"{idx}\n{self._srt_ts(start)} --> {self._srt_ts(end)}\n{text}\n\n")
                    idx += 1

                base_offset += self.seg_sec
                self.set_progress(30 + (i/n)*70)  # 30→100%

        self.log(f"✅ Transcripción generada:\n - {OUT_TXT}\n - {OUT_SRT}")

        # Versión limpia
        try:
            raw = OUT_TXT.read_text(encoding="utf-8", errors="ignore")
            clean = clean_text_minimal(raw, dedup_words=self.dedup_reps)
            OUT_CLEAN.write_text(clean, encoding="utf-8")
            self.log(f"🧹 Versión limpia creada: {OUT_CLEAN}")
        except Exception as e:
            self.log(f"⚠️ No se pudo generar versión limpia: {e}")

    @staticmethod
    def _srt_ts(t):
        h=int(t//3600); m=int((t%3600)//60); s=int(t%60); ms=int((t-int(t))*1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    def run(self):
        try:
            self._check_cancel()
            # 0–20%: extracción/normalización (sirve para VIDEO y AUDIO)
            wav_path = self.extract_audio()
            self._check_cancel()
            # 20–30%: segmentación
            parts = self.segment_audio(wav_path)
            self._check_cancel()
            # 30–100%: transcripción
            self.transcribe(parts)

            if not self.keep_tmp:
                shutil.rmtree(TMP_DIR, ignore_errors=True)

            self.set_progress(100)
            self.q.put(Msg("done", "Finalizado."))
        except Exception as e:
            try:
                if self._running_proc and self._running_proc.poll() is None:
                    self._running_proc.terminate()
            except Exception:
                pass
            self.q.put(Msg("error", str(e)))

# ----------------- Interfaz Tkinter -----------------
HELP_TEXT = """
TranscriptorX

Parámetros y recomendaciones

• Modelo (base/small/medium/large-v3):
  - base: rápido; small: mejor precisión sin volverse muy lento (CPU).
  - medium/large-v3: máxima calidad; mejor con GPU.

• Dispositivo:
  - cpu: estable en cualquier PC.
  - cuda: usa GPU NVIDIA (si hay drivers).

• Compute:
  - int8: óptimo en CPU (memoria baja).
  - float16: óptimo en GPU; si falla, usa float32.

• Idioma:
  - auto (recomendado si hay mezcla o desconocido).
  - es / en para forzar idioma.

• Segmento (s):
  - 600s (10 min) es buen equilibrio.

• Modelos:
  - Se descargan en una carpeta de usuario la primera vez que uses un modelo.
"""

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("TranscriptorX | Video o audio a Texto")
        self.geometry("940x680")
        self.minsize(900, 620)

        self.video_var = tk.StringVar()
        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.device_var = tk.StringVar(value=DEFAULT_DEVICE)
        self.compute_var = tk.StringVar(value=DEFAULT_COMPUTE)
        self.lang_var = tk.StringVar(value=DEFAULT_LANG)
        self.seg_var = tk.IntVar(value=DEFAULT_SEG_SECONDS)
        self.cpu_threads_var = tk.IntVar(value=DEFAULT_CPU_THREADS)
        self.keep_tmp_var = tk.BooleanVar(value=False)
        self.make_clean_var = tk.BooleanVar(value=True)
        self.dedup_reps_var = tk.BooleanVar(value=False)

        self.queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker = None

        self._build_ui()
        self._after_poll()

    def _build_ui(self):
        frm = ttk.Frame(self, padding=12)
        frm.pack(fill="both", expand=True)

        row = ttk.Frame(frm); row.pack(fill="x", pady=4)
        ttk.Label(row, text="Archivo (video/audio):").pack(side="left")
        ttk.Entry(row, textvariable=self.video_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Examinar…", command=self.choose_video).pack(side="left", padx=4)
        ttk.Button(row, text="Ayuda", command=self.show_help).pack(side="left")

        grid = ttk.Frame(frm); grid.pack(fill="x", pady=8)

        ttk.Label(grid, text="Modelo:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(grid, textvariable=self.model_var, values=["base","small","medium","large-v3"],
                     width=12, state="readonly").grid(row=0, column=1, padx=6, sticky="w")

        ttk.Label(grid, text="Dispositivo:").grid(row=0, column=2, sticky="w")
        ttk.Combobox(grid, textvariable=self.device_var, values=["cpu","cuda"],
                     width=8, state="readonly").grid(row=0, column=3, padx=6, sticky="w")

        ttk.Label(grid, text="Compute:").grid(row=0, column=4, sticky="w")
        ttk.Combobox(grid, textvariable=self.compute_var,
                     values=["int8","int8_float16","float32","float16"],
                     width=12, state="readonly").grid(row=0, column=5, padx=6, sticky="w")

        ttk.Label(grid, text="Idioma:").grid(row=0, column=6, sticky="w")
        ttk.Combobox(grid, textvariable=self.lang_var, values=LANG_CHOICES,
                     width=8, state="readonly").grid(row=0, column=7, padx=6, sticky="w")

        ttk.Label(grid, text="Segmento (s):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Spinbox(grid, from_=60, to=3600, increment=60, textvariable=self.seg_var, width=8)\
            .grid(row=1, column=1, padx=6, sticky="w")

        ttk.Label(grid, text="CPU threads:").grid(row=1, column=2, sticky="w")
        ttk.Spinbox(grid, from_=1, to=max(1, os.cpu_count() or 4), textvariable=self.cpu_threads_var, width=8)\
            .grid(row=1, column=3, padx=6, sticky="w")

        ttk.Checkbutton(grid, text="Conservar segmentos temporales",
                        variable=self.keep_tmp_var).grid(row=1, column=4, sticky="w")

        ttk.Checkbutton(grid, text="Versión limpia (espacios/puntuación)",
                        variable=self.make_clean_var).grid(row=2, column=0, columnspan=3, sticky="w", pady=(6,0))

        ttk.Checkbutton(grid, text="Quitar repeticiones evidentes (3+ veces)",
                        variable=self.dedup_reps_var).grid(row=2, column=3, columnspan=4, sticky="w", pady=(6,0))

        btns = ttk.Frame(frm); btns.pack(fill="x", pady=6)
        self.start_btn = ttk.Button(btns, text="Transcribir", command=self.on_start)
        self.start_btn.pack(side="left")
        self.cancel_btn = ttk.Button(btns, text="Cancelar", command=self.on_cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)
        ttk.Button(btns, text="Salir", command=self.destroy).pack(side="right")

        self.pbar = ttk.Progressbar(frm, mode="determinate")
        self.pbar.pack(fill="x", pady=6)

        ttk.Label(frm, text="Registro:").pack(anchor="w")
        self.log_txt = tk.Text(frm, height=18)
        self.log_txt.pack(fill="both", expand=True)

        self._log("Listo. Selecciona un archivo (video o audio) y pulsa Transcribir.")

    def _log(self, msg):
        self.log_txt.insert("end", msg + "\n")
        self.log_txt.see("end")
        self.update_idletasks()

    def choose_video(self):
        path = filedialog.askopenfilename(
            title="Seleccionar archivo",
            filetypes=[
                ("Videos", "*.mp4 *.mkv *.mov *.avi *.webm"),
                ("Audios", "*.wav *.mp3 *.m4a *.ogg *.flac *.wma *.opus"),
                ("Todos", "*.*"),
            ]
        )
        if path: self.video_var.set(path)

    def show_help(self):
        top = tk.Toplevel(self)
        top.title("Ayuda de parámetros")
        top.geometry("640x560")
        txt = tk.Text(top, wrap="word")
        txt.pack(fill="both", expand=True)
        txt.insert("end", HELP_TEXT)
        txt.configure(state="disabled")

    def on_start(self):
        video = Path(self.video_var.get().strip())
        if not video.exists():
            messagebox.showerror("Error", "Selecciona un archivo válido (video/audio).")
            return

        self.pbar["value"] = 0
        self.cancel_event.clear()
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")

        self.worker = PipelineWorker(
            video_path=video,
            model_name=self.model_var.get(),
            device=self.device_var.get(),
            compute=self.compute_var.get(),
            seg_sec=max(60, int(self.seg_var.get())),
            cpu_threads=max(1, int(self.cpu_threads_var.get())),
            keep_tmp=self.keep_tmp_var.get(),
            q=self.queue,
            cancel_evt=self.cancel_event,
            language=self.lang_var.get(),
            make_clean=self.make_clean_var.get(),
            dedup_reps=self.dedup_reps_var.get(),
        )
        self.worker.start()

    def on_cancel(self):
        if not self.worker:
            return
        if messagebox.askyesno("Cancelar", "¿Deseas detener el proceso?"):
            self.cancel_event.set()
            self._log("⛔ Solicitando cancelación… (puede tardar unos segundos)")
            self.cancel_btn.configure(state="disabled")

    def _after_poll(self):
        try:
            while True:
                msg: Msg = self.queue.get_nowait()
                if msg.kind == "log":
                    self._log(msg.text)
                elif msg.kind == "progress":
                    self.pbar["value"] = msg.value
                elif msg.kind == "done":
                    self._log(msg.text)
                    self.start_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self.pbar["value"] = 100
                    files = [f"- {OUT_TXT}", f"- {OUT_SRT}", f"- {OUT_CLEAN}"]
                    messagebox.showinfo("Hecho", "Transcripción terminada.\nArchivos:\n" + "\n".join(files))
                elif msg.kind == "error":
                    self._log("ERROR: " + msg.text)
                    self.start_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    messagebox.showerror("Error", msg.text)
        except queue.Empty:
            pass
        self.after(100, self._after_poll)

if __name__ == "__main__":
    App().mainloop()
