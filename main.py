import os
import sys
import time
import subprocess
import io
import re
import scipy.io.wavfile
import sounddevice as sd
import soundfile as sf
import numpy as np
import wave
import requests
import threading
import itertools
from datetime import datetime
from scipy import signal
from duckduckgo_search import DDGS

# Force CPU usage to avoid Metal/GPU errors on Intel Macs
os.environ["GGML_METAL_DISABLE"] = "1"

from openwakeword.model import Model
from faster_whisper import WhisperModel
from llama_cpp import Llama
from piper import PiperVoice

def log_event(message):
    timestamp = datetime.now().strftime("[%H:%M:%S.%f]")[:-3]
    print(f"\n{timestamp} {message}")

class ThinkingIndicator:
    def __init__(self, message="Thinking...", sound_file=None):
        self.message = message
        self.sound_file = sound_file
        self.stop_event = threading.Event()
        self.thread = None

    def __enter__(self):
        self.stop_event.clear()
        
        # Play sound non-blocking
        if self.sound_file and os.path.exists(self.sound_file):
            try:
                data, fs = sf.read(self.sound_file)
                sd.play(data, fs, blocking=False)
            except:
                pass

        self.thread = threading.Thread(target=self._animate)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        # Stop the thinking sound immediately
        if self.sound_file:
            sd.stop()

    def _animate(self):
        chars = itertools.cycle(['|', '/', '-', '\\'])
        while not self.stop_event.is_set():
            sys.stdout.write(f'\r{self.message} {next(chars)}')
            sys.stdout.flush()
            time.sleep(0.1)
        sys.stdout.write('\r' + ' ' * (len(self.message) + 4) + '\r')
        sys.stdout.flush()

# --- Configuration ---
WAKE_WORD_MODEL = "alexa" 
MODELS_DIR = "models"
PIPER_DIR = "piper_resources"
PIPER_VOICE_PATH = os.path.join(PIPER_DIR, "en_US-libritts_r-medium.onnx")

# Available LLM Models
MODEL_1B = os.path.join(MODELS_DIR, "llama-3.2-1b-instruct-q4_k_m.gguf")
MODEL_3B = os.path.join(MODELS_DIR, "llama-3.2-3b-instruct-q4_k_m.gguf")

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280 # 80ms chunks for openwakeword

# --- State ---
conversation_history = [
    {"role": "system", "content": "You are Alexa, a helpful AI assistant. You have access to the internet. \n\nRULES:\n1. If the user asks for real-time info or explicitly asks to search, use [SEARCH].\n2. You CAN and MUST share URLs/Links found in search results. Do not say 'I cannot provide links'.\n3. If user says a single keyword or nonsense, ignore it.\n4. Be concise."}
]

# --- Helper Functions ---
def create_bandpass_filter(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def is_speech(audio_chunk, b, a, threshold=0.03):
    # 1. Filter audio to keep only human voice frequencies (300-3400Hz)
    filtered = signal.lfilter(b, a, audio_chunk)
    # 2. Check energy of the FILTERED audio
    energy = np.max(np.abs(filtered))
    return energy > threshold

def check_internet():
    try:
        requests.get("https://www.google.com", timeout=3)
        return True
    except:
        return False

def search_web(query):
    # Clean the query (Competitor Standard: Strip conversational filler)
    clean_query = query.lower()
    for word in ["alexa", "search for", "search", "get me", "tell me", "can you", "please"]:
        clean_query = clean_query.replace(word, "")
    clean_query = clean_query.strip()
    
    print(f"Searching web for: {clean_query}")
    try:
        # region='wt-wt' is worldwide, 'us-en' is US English. 
        # timelimit='y' ensures results from the last year (more relevant)
        results = DDGS().text(clean_query, region='wt-wt', safesearch='moderate', timelimit='y', max_results=3)
        if not results:
            return "No search results found."
        
        summary = "Search Results:\n"
        for res in results:
            summary += f"- {res['title']}: {res['body']}\n"
        return summary
    except Exception as e:
        print(f"Search error: {e}")
        return "Error occurred during search."

def play_audio(file_path):
    data, fs = sf.read(file_path)
    # Increase buffer size to prevent crackling on some systems
    sd.play(data, fs, blocking=True) 

def generate_beep(output_file, frequency=440, duration=0.2):
    # Generate a simple sine wave beep at LOW volume
    sample_rate = 16000
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(frequency * t * 2 * np.pi)
    # Normalize to 16-bit PCM at VERY low volume (0.05 amplitude)
    audio_int16 = (tone * 32767 * 0.05).astype(np.int16)
    with wave.open(output_file, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())

def generate_processing_sound(output_file):
    # Generate a pulsating "breathing" drone for thinking
    sr = 16000
    duration = 10.0 # Long enough to cover slow responses
    t = np.linspace(0, duration, int(sr * duration), False)
    
    # Base Drone: Low + Mid frequencies for warmth
    f1, f2, f3 = 220.0, 440.0, 660.0 # A3, A4, E5 harmonic series
    
    # LFO (Low Frequency Oscillator) for the "Pulse" (1 pulse per second)
    lfo_speed = 1.0 
    lfo = (np.sin(2 * np.pi * lfo_speed * t) + 1) / 2 # 0.0 to 1.0
    lfo = lfo * 0.8 + 0.2 # Min volume 0.2, Max 1.0 (Never silent)
    
    # Generate Tones
    signal = (np.sin(2 * np.pi * f1 * t) * 0.5 + 
              np.sin(2 * np.pi * f2 * t) * 0.3 + 
              np.sin(2 * np.pi * f3 * t) * 0.2)
    
    # Apply Pulse & Smooth Fade In
    envelope = np.ones_like(t)
    envelope[:int(sr*0.5)] = np.linspace(0, 1, int(sr*0.5)) # 0.5s fade in
    
    audio = signal * lfo * envelope
    
    # Low volume (Background ambiance)
    audio = audio / np.max(np.abs(audio)) * 0.1 
    audio_int16 = (audio * 32767).astype(np.int16)
    
    with wave.open(output_file, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(audio_int16.tobytes())

def clean_text_for_tts(text):
    # 1. Remove Markdown links [Title](url) -> Title
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    # 2. Remove raw URLs (http://...) -> "" (or could simplify to domain)
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # 3. Clean Markdown formatting (*, **, `)
    text = text.replace("*", "").replace("#", "").replace("`", "")
    # 4. Remove excessive whitespace
    text = " ".join(text.split())
    return text

def speak(text, voice):
    log_event(f"TTS START: {text[:30]}...")
    print(f"Jarvis: {text}")
    
    # Clean text for TTS (Humanizing)
    tts_text = clean_text_for_tts(text)
    
    try:
        stream = sd.RawOutputStream(
            samplerate=voice.config.sample_rate,
            channels=1,
            dtype='int16',
        )
        
        with stream:
            for chunk in voice.synthesize(tts_text):
                if len(chunk.audio_int16_bytes) > 0:
                    stream.write(chunk.audio_int16_bytes)
            
    except Exception as e:
        print(f"Error speaking: {e}")

def listen_for_command():
    print("Listening for command...")
    
    # Init Filter (Human Voice Range: 300Hz - 3400Hz)
    b, a = create_bandpass_filter(300, 3400, SAMPLE_RATE, order=5)
    
    recording = []
    silent_chunks = 0
    # Dynamic Timeout: Short pauses (thinking) are okay, long silence ends it.
    max_silence_duration = 0.8 
    min_recording_duration = 0.5 
    
    has_speech = False
    
    # Wrap in retry for stability
    while True:
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=None) as stream:
                while True:
                    audio_chunk, overflowed = stream.read(CHUNK_SIZE)
                    audio_data = audio_chunk.flatten()
                    recording.append(audio_data)
                    
                    # Standardized VAD Check
                    if is_speech(audio_data, b, a, threshold=0.035):
                        has_speech = True
                        silent_chunks = 0
                    elif has_speech:
                        silent_chunks += 1
                    
                    # Stop conditions
                    duration = (len(recording) * CHUNK_SIZE) / SAMPLE_RATE
                    
                    if duration > min_recording_duration:
                        if has_speech and (silent_chunks * CHUNK_SIZE / SAMPLE_RATE) > max_silence_duration:
                            break
                        if duration > 8.0: 
                            log_event("MAX RECORDING DURATION REACHED")
                            break
                break # Success
        except Exception as e:
            print(f"Mic error during recording: {e}. Retrying...")
            time.sleep(0.5)
            recording = [] # Reset recording if failed
    
    if not has_speech:
        return None

    # Process audio in RAM
    audio_full = np.concatenate(recording)
    
    # Create virtual WAV file in RAM
    virtual_file = io.BytesIO()
    scipy.io.wavfile.write(virtual_file, SAMPLE_RATE, (audio_full * 32767).astype(np.int16))
    virtual_file.seek(0)
    
    return virtual_file

def main():
    print("\n=== Jarvis Brain Selection ===")
    print("1. 1B Model (Fast - Minimal RAM)")
    print("2. 3B Model (Smart - Better reasoning)")
    
    choice = input("\nSelect model (1 or 2, default is 1): ").strip()
    if choice == "2":
        llama_model_path = MODEL_3B
        print("Using Smarter 3B Brain.")
    else:
        llama_model_path = MODEL_1B
        print("Using Fast 1B Brain.")

    # 1. Init Wake Word
    print("Loading Wake Word Model...")
    try:
        owwModel = Model(wakeword_models=[WAKE_WORD_MODEL])
    except:
        # Fallback if specific model not found locally, try to download or use default
        import openwakeword
        openwakeword.utils.download_models()
        owwModel = Model(wakeword_models=[WAKE_WORD_MODEL])

    # 2. Init Whisper
    # 'base.en' is significantly better for accents than 'tiny', with minimal speed cost.
    print("Loading Whisper (Base English)...")
    whisper = WhisperModel("base.en", device="cpu", compute_type="int8")

    # 3. Init Llama
    print(f"Loading Llama Brain from {llama_model_path}...")
    llm = Llama(
        model_path=llama_model_path,
        n_ctx=2048,
        n_gpu_layers=0, # CPU only
        n_batch=512, # Reduce batch size slightly
        verbose=False # Clean UI
    )
    
    # 4. Init Piper
    print("Loading Piper TTS...")
    piper_voice = PiperVoice.load(PIPER_VOICE_PATH)
    
    # Pre-generate beeps
    print("Generating sounds...")
    beep_low = "beep_low.wav"
    beep_high = "beep_high.wav"
    beep_sleep = "sleep.wav"
    beep_process = "processing.wav"
    generate_beep(beep_low, frequency=440) 
    generate_beep(beep_high, frequency=660)
    generate_beep(beep_sleep, frequency=200, duration=0.4)
    generate_processing_sound(beep_process)

    print("\n--- Jarvis is Ready ---")
    print("Say 'Alexa'...")

    is_active = False
    last_interaction = 0
    last_pulse = time.time()
    pending_query = None 

    while True:
        if not is_active:
            # --- Wake Word Mode ---
            try:
                with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=CHUNK_SIZE) as mic_stream:
                    print(" (Waiting for Wake Word...) ", end="\r")
                    
                    while not is_active:
                        audio_chunk, overflowed = mic_stream.read(CHUNK_SIZE)
                        audio_int16 = (audio_chunk * 32767).astype(np.int16).flatten()
                        
                        if time.time() - last_pulse > 2.0:
                            peak = np.max(np.abs(audio_chunk))
                            print(f" (Listening... mic level: {peak:.4f}) ", end="\r")
                            last_pulse = time.time()
                        
                        prediction = owwModel.predict(audio_int16)
                        
                        if prediction[WAKE_WORD_MODEL] > 0.5:
                            log_event(f"WAKE WORD DETECTED ({prediction[WAKE_WORD_MODEL]:.2f})")
                            is_active = True
                            last_interaction = time.time()
                            
                            # Standard "Listening" Ding
                            if os.path.exists(beep_low):
                                play_audio(beep_low) 
                            break 
            except Exception as e:
                print(f"\nAudio Error: {e}. Retrying in 1s...")
                time.sleep(1)
                continue
        else:
            # --- Active Mode ---
            if time.time() - last_interaction > 60:
                print("\nTimeout reached. Going to sleep...")
                if os.path.exists(beep_sleep):
                    play_audio(beep_sleep)
                is_active = False
                pending_query = None 
                owwModel.reset()
                continue

            wav_file = listen_for_command()
            
            if wav_file:
                if os.path.exists(beep_high):
                    play_audio(beep_high)
                
                log_event("TRANSCRIPTION START")
                with ThinkingIndicator("Transcribing..."):
                    # initial_prompt helps guide the model for accents and context
                    segments, info = whisper.transcribe(
                        wav_file, 
                        beam_size=1, 
                        language="en", 
                        initial_prompt="A conversation with a voice assistant."
                    )
                user_text = " ".join([segment.text for segment in segments]).strip()
                log_event(f"TRANSCRIPTION END: User said '{user_text}'")
                
                # --- Filter Noise/Gibberish ---
                # Competitor Standard: Don't respond to empty audio, single letters, or simple noise.
                if len(user_text) < 2 or user_text.lower() in [".", "?", "!", "you"]:
                    log_event("Ignoring noise/short input.")
                    continue
                
                if user_text:
                    last_interaction = time.time() 
                    
                    retry_keywords = ["okay", "ok", "retry", "try again", "yes", "go ahead", "connect"]
                    if pending_query and any(k in user_text.lower() for k in retry_keywords):
                        print("Retrying pending search...")
                        user_text = pending_query
                        pending_query = None
                    
                    conversation_history.append({"role": "user", "content": user_text})
                    
                    # --- Subconscious Hint: Force Search if requested ---
                    # The 1B model is small and stubborn. This helps it decide.
                    search_keywords = ["search", "look up", "google", "find out", "check the net", "online"]
                    if any(k in user_text.lower() for k in search_keywords):
                        # Temporarily inject a hint for this turn only
                        hint = {"role": "system", "content": "(Hidden Instruction: User explicitly asked to search. You MUST reply with [SEARCH])"}
                        recent_history = [conversation_history[0], hint] + conversation_history[-6:]
                    elif len(conversation_history) > 7:
                        recent_history = [conversation_history[0]] + conversation_history[-6:]
                    else:
                        recent_history = conversation_history

                    prompt = ""
                    for msg in recent_history:
                        prompt += f"<|start_header_id|>{msg['role']}<|end_header_id|>\n\n{msg['content']}<|eot_id|>"
                    prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                    
                    log_event("LLM INFERENCE START")
                    with ThinkingIndicator("Thinking...", sound_file="processing.wav"):
                        output = llm(prompt, max_tokens=128, stop=["<|eot_id|>"])
                    log_event("LLM INFERENCE END")
                    response_text = output['choices'][0]['text'].strip()
                    
                    if "[SEARCH]" in response_text:
                        print("Alexa decided to search the web...")
                        if check_internet():
                            speak("One moment, let me check that for you.", piper_voice)
                            with ThinkingIndicator("Searching..."):
                                search_results = search_web(user_text)
                            
                            prompt = f"<|start_header_id|>system<|end_header_id|>\n\nSEARCH RESULTS:\n{search_results}\n\nINSTRUCTION: Provide a direct and natural response.\nRULES:\n1. Provide only the TOP 3 most relevant results.\n2. DO NOT include URLs or web addresses unless the user explicitly asked for 'links' or 'URLs'.\n3. Format as: '**Name**: Brief one-sentence description'.\n4. Never mention the search process or result quality.<|eot_id|>"
                            prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|>"
                            prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                            
                            log_event("LLM SEARCH RESPONSE START")
                            with ThinkingIndicator("Thinking...", sound_file="processing.wav"):
                                output = llm(prompt, max_tokens=256, stop=["<|eot_id|>"])
                            log_event("LLM SEARCH RESPONSE END")
                            response_text = output['choices'][0]['text'].strip()
                            
                            if "[SEARCH]" in response_text or "cannot" in response_text.lower():
                                response_text = f"Here is what I found: {search_results.splitlines()[1]}" if len(search_results) > 20 else "I couldn't process the results."
                            
                        else:
                            speak("I need to search for that, but I'm currently offline.", piper_voice)
                            pending_query = user_text 
                            conversation_history.pop() 
                            response_text = None 
                    
                    if response_text:
                        conversation_history.append({"role": "assistant", "content": response_text})
                        speak(response_text, piper_voice)
                    
                    last_interaction = time.time() 
            else:
                pass

if __name__ == "__main__":
    main()