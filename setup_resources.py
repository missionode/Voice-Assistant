import os
import sys
import platform
import urllib.request
import tarfile
import zipfile
from huggingface_hub import hf_hub_download

MODELS_DIR = "models"
PIPER_DIR = "piper_resources"

def download_file(url, path):
    print(f"Downloading {url} to {path}...")
    urllib.request.urlretrieve(url, path)
    print("Done.")

def setup_llama():
    print("\n--- Setting up Llama 3.2 1B (Quantized) ---")
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Downloading GGUF model
    repo_id = "hugging-quants/Llama-3.2-1B-Instruct-Q4_K_M-GGUF"
    filename = "llama-3.2-1b-instruct-q4_k_m.gguf"
    
    dest_path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(dest_path):
        print(f"Llama model already exists at {dest_path}")
        return dest_path
        
    try:
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=MODELS_DIR,
            local_dir_use_symlinks=False
        )
        print(f"Model downloaded to: {model_path}")
        return model_path
    except Exception as e:
        print(f"Error downloading Llama model: {e}")
        sys.exit(1)

def setup_piper():
    print("\n--- Setting up Piper TTS ---")
    os.makedirs(PIPER_DIR, exist_ok=True)
    
    # Determine OS for Piper binary
    system = platform.system().lower()
    machine = platform.machine().lower()
    
    piper_binary = os.path.join(PIPER_DIR, "piper", "piper")
    if system == "windows":
        piper_binary += ".exe"
        
    if os.path.exists(piper_binary):
        print(f"Piper binary found at {piper_binary}")
    else:
        # URL logic for piper releases
        # Using a fixed recent release for stability
        base_url = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2"
        
        if system == "darwin":
            if "arm" in machine or "aarch64" in machine:
                archive_name = "piper_macos_aarch64.tar.gz"
            else:
                archive_name = "piper_macos_x64.tar.gz"
        elif system == "linux":
            if "arm" in machine or "aarch64" in machine:
                archive_name = "piper_linux_aarch64.tar.gz"
            else:
                archive_name = "piper_linux_x86_64.tar.gz"
        # Add windows logic if needed, but user is on darwin
        
        url = f"{base_url}/{archive_name}"
        archive_path = os.path.join(PIPER_DIR, archive_name)
        
        download_file(url, archive_path)
        
        print("Extracting Piper...")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=PIPER_DIR)
        os.remove(archive_path)
    
    # Download Voice
    voice_name = "en_US-libritts_r-medium" # High quality, clear, neutral/sweet American English
    voice_file = f"{voice_name}.onnx"
    json_file = f"{voice_name}.onnx.json"
    
    # HuggingFace link for piper voices
    hf_voice_base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium"
    
    voice_path = os.path.join(PIPER_DIR, voice_file)
    json_path = os.path.join(PIPER_DIR, json_file)
    
    if not os.path.exists(voice_path):
        download_file(f"{hf_voice_base}/{voice_file}", voice_path)
    if not os.path.exists(json_path):
        download_file(f"{hf_voice_base}/{json_file}", json_path)
        
    return piper_binary, voice_path

if __name__ == "__main__":
    setup_llama()
    setup_piper()
    print("\nSetup complete!")
