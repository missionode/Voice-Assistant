# Jarvis: Optimized Local AI Voice Assistant

A high-performance, private, and intelligent CLI voice assistant designed specifically for local execution on resource-constrained hardware (e.g., 8GB RAM Intel Macs). Jarvis integrates state-of-the-art open-source models into a seamless, low-latency "Lean Stack."

## 🚀 Key Features

- **Wake Word Activation**: Powered by `openwakeword`, listening for "Hey Jarvis" with minimal CPU overhead.
- **Active Mode**: After the first wake-up, Jarvis stays active for **60 seconds**, allowing for natural back-and-forth conversation without repeating the wake word.
- **Internet Search**: Integrated with `DuckDuckGo`. If Jarvis doesn't know an answer, he automatically searches the web, processes the results, and provides an up-to-date response.
- **Human-like Voice**: Uses a high-quality **LibriTTS** voice engine via `Piper TTS`, tuned for clarity and a "sweet," natural tone.
- **Stateful Memory**: Remembers the context of your current conversation (limited to the last 6 messages to ensure consistent performance).
- **Subtle Feedback**: Barely audible beeps provide non-distracting cues for "Ready," "Thinking," and "Sleeping."

## 🛠 The "Lean Stack" Architecture

- **The Listener**: `openwakeword` (v0.6.0)
- **The Ear (STT)**: `faster-whisper` (Tiny model, CPU optimized)
- **The Brain (LLM)**: `Llama-3.2-1B-Instruct` (Quantized GGUF via `llama-cpp-python`)
- **The Mouth (TTS)**: `Piper TTS` (ONNX runtime, LibriTTS voice)
- **Search**: `duckduckgo-search`

## ⚡ Performance Optimizations

- **Zero-Disk I/O**: Audio recording and Text-to-Speech synthesis happen entirely in **RAM** (using `io.BytesIO`). No temporary files are written to disk, cutting latency by hundreds of milliseconds.
- **Aggressive VAD**: Silence detection is tuned to **0.8 seconds**, providing a snappier response time while remaining compatible with natural speech pauses.
- **CPU-Only Execution**: Forced CPU mode (`GGML_METAL_DISABLE=1`) prevents GPU/Metal initialization errors common on older Intel Macs, ensuring rock-solid stability.
- **Anti-Crackling Audio**: Optimized `sounddevice` playback buffer management to ensure smooth, stutter-free voice output.

## 📥 Prerequisites

- **macOS**: Tested on Intel and Apple Silicon.
- **Python**: 3.12+ recommended.
- **Permissions**: Terminal must have **Microphone Access** enabled in *System Settings > Privacy & Security*.

## 🏁 Quick Start

1. **Automated Run**:
   Jarvis comes with a `run.sh` script that handles environment setup, dependencies, model downloads, and execution in one go.
   ```bash
   chmod +x run.sh
   ./run.sh
   ```

2. **Manual Execution**:
   If the environment is already set up:
   ```bash
   source ai_assistant/bin/activate
   export GGML_METAL_DISABLE=1
   python main.py
   ```

## 🎙 Interaction Flow

1. **Wake Up**: Say **"Hey Jarvis"**.
2. **Beep (Low)**: Jarvis is listening.
3. **Command**: Speak your request.
4. **Beep (High)**: Jarvis heard you and is processing.
5. **Response**: Jarvis speaks his answer.
6. **Active Mode**: You have **60 seconds** to ask follow-up questions directly.
7. **Sleep Beep**: After 60s of inactivity, Jarvis plays a long low beep and returns to wake-word mode.

## 🛡 Privacy & Security

- **100% Local**: All processing (Speech-to-Text, LLM, Text-to-Speech) happens on your machine.
- **Private Search**: Web searches are performed via DuckDuckGo, which does not track your IP or search history.
- **No Telemetry**: No data is ever sent to external servers other than the anonymous search queries you authorize.