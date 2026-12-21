#!/usr/bin/env python3
import os
import time
import tempfile
import subprocess
import struct
import shutil
from pathlib import Path
from datetime import datetime

import sounddevice as sd
import soundfile as sf
import pvporcupine
import pyaudio

import requests
from groq import Groq
from gtts import gTTS

# -------- TIMEZONE FIX --------
try:
    from zoneinfo import ZoneInfo
    def local_now():
        return datetime.now(ZoneInfo("Asia/Karachi"))
except:
    import pytz
    def local_now():
        return datetime.now(pytz.timezone("Asia/Karachi"))

# ---------- CONFIG ----------
BASE_DIR = Path(__file__).resolve().parent
WAKEWORD_PPN = BASE_DIR / "wakeword" / "Hello-Luna_en_raspberry-pi_v3_0_0.ppn"
SAMPLE_RATE = 16000
CHANNELS = 1
RECORD_SECONDS = 4
GROQ_LLM_MODEL = "llama-3.1-8b-instant"
GROQ_TTS_MODEL = "groq-tts-small"

# Path to your styling mirror script
STYLING_MIRROR_SCRIPT = BASE_DIR.parent / "ai_stylist" / "ai_styling_mirror_pi.py"
STYLING_MIRROR_VENV   = BASE_DIR.parent / "ai_stylist" / "venv" / "bin" / "python"

PICOVOICE_ACCESS_KEY = os.getenv("PICOVOICE_ACCESS_KEY")
ASSEMBLYAI_API_KEY   = os.getenv("ASSEMBLYAI_API_KEY")
GROQ_API_KEY         = os.getenv("GROQ_API_KEY")

if not PICOVOICE_ACCESS_KEY or not ASSEMBLYAI_API_KEY or not GROQ_API_KEY:
    print("Missing API keys.", flush=True)
    exit(1)

groq_client = Groq(api_key=GROQ_API_KEY)

# ----- MAGIC MIRROR STATUS -----
def mm(msg):
    print(msg, flush=True)

# ------------ AUDIO ------------
def play_file(path):
    path = str(path)
    if path.endswith(".mp3") and shutil.which("mpg123"):
        subprocess.run(["mpg123", "-q", path])
    elif shutil.which("aplay"):
        subprocess.run(["aplay", path])
    else:
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path])

def record_clip(seconds=RECORD_SECONDS, filename="input.wav"):
    mm("Recording...")
    data = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                  channels=1, dtype="int16")
    sd.wait()
    sf.write(filename, data, SAMPLE_RATE)
    return filename

# -------- ASSEMBLY AI STT --------
def upload(file):
    url = "https://api.assemblyai.com/v2/upload"
    with open(file, "rb") as f:
        return requests.post(
            url, headers={"authorization": ASSEMBLYAI_API_KEY}, data=f
        ).json().get("upload_url")

def transcribe(url):
    endpoint = "https://api.assemblyai.com/v2/transcript"
    job = requests.post(
        endpoint, json={"audio_url": url},
        headers={"authorization": ASSEMBLYAI_API_KEY}
    ).json()
    tid = job["id"]
    while True:
        result = requests.get(
            f"{endpoint}/{tid}",
            headers={"authorization": ASSEMBLYAI_API_KEY}
        ).json()
        if result["status"] == "completed":
            return result["text"]
        if result["status"] == "error":
            return ""
        time.sleep(1)

# -------- LLM RESPONSE --------
def ask_llm(prompt):
    now = local_now().strftime("%A, %d %B %Y %I:%M %p")
    system = f"You are a smart mirror assistant. Local time: {now}."
    r = groq_client.chat.completions.create(
        model=GROQ_LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt}
        ]
    )
    return r.choices[0].message.content

# -------- TTS --------
def speak(text):
    try:
        r = groq_client.audio.speech.create(
            model=GROQ_TTS_MODEL, input=text, format="wav"
        )
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.write(r.audio)
        tmp.close()
        play_file(tmp.name)
    except:
        t = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        gTTS(text).save(t.name)
        play_file(t.name)

# -------- STYLING MIRROR --------
styling_process = None  # track the running mirror process

def start_styling_mirror():
    """Launch the AI styling mirror as a background subprocess."""
    global styling_process

    if styling_process and styling_process.poll() is None:
        speak("The styling mirror is already running.")
        return

    if not STYLING_MIRROR_SCRIPT.exists():
        speak("Styling mirror script not found.")
        mm(f"Expected at: {STYLING_MIRROR_SCRIPT}")
        return

    python_bin = str(STYLING_MIRROR_VENV) if STYLING_MIRROR_VENV.exists() \
                 else "python3"

    mm(f"Launching styling mirror: {python_bin} {STYLING_MIRROR_SCRIPT}")
    styling_process = subprocess.Popen(
        [python_bin, str(STYLING_MIRROR_SCRIPT)],
        env={**os.environ, "DISPLAY": ":0"}
    )
    speak("Starting your AI styling mirror. Please stand in front of the camera.")

def stop_styling_mirror():
    """Close the styling mirror if it is running."""
    global styling_process

    if styling_process and styling_process.poll() is None:
        styling_process.terminate()
        styling_process = None
        speak("Styling mirror closed.")
    else:
        speak("The styling mirror is not running.")

# -------- LOCAL COMMANDS --------
STYLING_TRIGGER_PHRASES = [
    "start styling", "show styling", "open styling",
    "start stylist", "open stylist", "show stylist",
    "show my style", "what should i wear", "style me",
    "fashion advice", "clothing advice", "outfit advice",
    "styling options", "show styling options",
    "give me styling options", "give me some styling options",
    "show me styling", "show me some styling",
    "open the mirror", "start the mirror", "show the mirror",
]

STYLING_STOP_PHRASES = [
    "stop styling", "close styling", "stop stylist",
    "close stylist", "close mirror", "stop mirror",
]

def local_cmd(text):
    t = text.lower().strip()

    # --- Styling mirror commands ---
    if any(phrase in t for phrase in STYLING_TRIGGER_PHRASES):
        start_styling_mirror()
        return "__HANDLED__"

    if any(phrase in t for phrase in STYLING_STOP_PHRASES):
        stop_styling_mirror()
        return "__HANDLED__"

    # --- Quit assistant ---
    if "quit" in t:
        stop_styling_mirror()   # clean up mirror if open
        speak("Goodbye!")
        mm("__QUIT__")
        exit(0)

    return None

# ---------- MAIN PROGRAM ----------
def main():
    mm("Waiting for wake word.")

    porcupine = pvporcupine.create(
        access_key=PICOVOICE_ACCESS_KEY,
        keyword_paths=[str(WAKEWORD_PPN)]
    )
    pa = pyaudio.PyAudio()
    stream = pa.open(
        rate=porcupine.sample_rate,
        channels=1,
        format=pyaudio.paInt16,
        input=True,
        frames_per_buffer=porcupine.frame_length
    )

    while True:
        pcm = struct.unpack_from(
            "h" * porcupine.frame_length,
            stream.read(porcupine.frame_length)
        )
        if porcupine.process(pcm) >= 0:
            mm("Wake word detected!")
            break

    stream.stop_stream()
    stream.close()
    pa.terminate()
    porcupine.delete()

    speak("Hello! I'm Luna. Say 'start styling' to open the styling mirror, or ask me anything.")

    mm("Continuous mode started.")

    while True:
        wav  = record_clip()
        url  = upload(wav)
        text = transcribe(url)

        if not text:
            speak("Please repeat.")
            continue

        mm(f"You said: {text}")

        local = local_cmd(text)
        if local:
            continue        # already handled locally, no LLM needed

        speak("Let me think.")
        reply = ask_llm(text)
        speak(reply)
        mm("Ready.")

if __name__ == "__main__":
    main()
