
import os
import sys
import json
import threading
import pyaudio
from vosk import Model, KaldiRecognizer
import torch
from transformers import MarianMTModel, MarianTokenizer
import subprocess
import signal
import time

# ============= CONFIGURATION =============
MODEL_PATH = "model"  # Vosk speech recognition model
TRANSLATOR_PATH = "my_hi_translator"  # Your trained translation model
SAMPLE_RATE = 16000
CHUNK_SIZE = 4096

# Global flag for graceful shutdown
running = True

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully"""
    global running
    print("\n[SYSTEM] Shutdown signal received...")
    running = False

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# ============= AUDIO ROUTING =============
def setup_bluetooth_audio():
    """Configure audio routing for Bluetooth devices"""
    try:
        print("[Audio] Checking for Bluetooth audio devices...")
        
        # List PulseAudio sinks (outputs)
        result = subprocess.run(
            ['pactl', 'list', 'short', 'sinks'],
            capture_output=True,
            text=True
        )
        
        # Look for bluez (Bluetooth) sink
        bluetooth_sink = None
        for line in result.stdout.split('\n'):
            if 'bluez_sink' in line.lower():
                bluetooth_sink = line.split()[1]
                print(f"[Audio] Found Bluetooth sink: {bluetooth_sink}")
                break
        
        if bluetooth_sink:
            # Set as default output
            subprocess.run(['pactl', 'set-default-sink', bluetooth_sink])
            print("[Audio] ✓ Bluetooth audio output configured")
        else:
            print("[Audio] No Bluetooth audio found, using default")
        
        # List sources (inputs/microphones)
        result = subprocess.run(
            ['pactl', 'list', 'short', 'sources'],
            capture_output=True,
            text=True
        )
        
        # Look for Bluetooth or best available microphone
        bluetooth_source = None
        for line in result.stdout.split('\n'):
            if 'bluez_source' in line.lower() or 'input' in line.lower():
                parts = line.split()
                if len(parts) > 1:
                    bluetooth_source = parts[1]
                    print(f"[Audio] Found audio source: {bluetooth_source}")
                    break
        
        if bluetooth_source:
            subprocess.run(['pactl', 'set-default-source', bluetooth_source])
            print("[Audio] ✓ Audio input configured")
        
    except Exception as e:
        print(f"[Audio] Warning: Could not configure Bluetooth audio: {e}")
        print("[Audio] Will use default audio devices")

# ============= TEXT-TO-SPEECH (BLUETOOTH COMPATIBLE) =============
def speak_text_offline(text):
    """
    Speak Hindi text using espeak through Bluetooth
    espeak automatically uses the default PulseAudio sink (your AirPods)
    """
    if not text or not text.strip():
        return
    
    try:
        print(f"[Speaking] {text}")
        # espeak will output through PulseAudio default sink (Bluetooth)
        subprocess.run(
            ['espeak', '-v', 'hi', '-s', '150', '-a', '200', text],
            check=True,
            stderr=subprocess.DEVNULL
        )
    except FileNotFoundError:
        print("[TTS Error] espeak not installed!")
        print("Install with: sudo apt-get install espeak")
    except subprocess.CalledProcessError as e:
        print(f"[TTS Error] espeak failed: {e}")
    except Exception as e:
        print(f"[TTS Error] {e}")

# Alternative: pyttsx3 with PulseAudio (better quality)
_use_pyttsx3 = False
try:
    import pyttsx3
    _use_pyttsx3 = True
except ImportError:
    pass

def speak_text_pyttsx3(text):
    """Speak using pyttsx3 through Bluetooth"""
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        for voice in voices:
            if 'hindi' in voice.name.lower():
                engine.setProperty('voice', voice.id)
                break
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"[TTS Error] pyttsx3 failed: {e}")
        speak_text_offline(text)

def speak_text(text):
    """Main TTS function - uses best available method"""
    if _use_pyttsx3:
        speak_text_pyttsx3(text)
    else:
        speak_text_offline(text)

# ============= TRANSLATOR SETUP =============
class Translator:
    def __init__(self, model_path=TRANSLATOR_PATH):
        print("[Translator] Loading model...")
        
        if not os.path.exists(model_path):
            print(f"[ERROR] Model not found at: {model_path}")
            sys.exit(1)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Translator] Using device: {self.device}")
        
        try:
            self.tokenizer = MarianTokenizer.from_pretrained(
                model_path, 
                local_files_only=True
            )
            self.model = MarianMTModel.from_pretrained(
                model_path, 
                local_files_only=True
            ).to(self.device)
            self.model.eval()
            print("[Translator] Model loaded successfully!")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            sys.exit(1)
    
    def translate(self, text, max_length=128, num_beams=4):
        """Translate English text to Hindi"""
        if not text or not text.strip():
            return ""
        
        try:
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True, 
                max_length=max_length
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                translated = self.model.generate(
                    **inputs, 
                    max_length=max_length, 
                    num_beams=num_beams
                )
            
            return self.tokenizer.decode(translated[0], skip_special_tokens=True)
        except Exception as e:
            print(f"[Translation Error] {e}")
            return ""

# ============= SPEECH RECOGNITION SETUP (BLUETOOTH COMPATIBLE) =============
def init_audio():
    """Initialize audio input - supports Bluetooth microphones"""
    print("[Audio] Initializing microphone...")
    
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Vosk model not found at: {MODEL_PATH}")
        sys.exit(1)
    
    try:
        vosk_model = Model(MODEL_PATH)
        print("[Audio] Speech recognition model loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load Vosk model: {e}")
        sys.exit(1)
    
    recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
    
    # Setup PyAudio
    p = pyaudio.PyAudio()
    
    # List and select input device
    print("[Audio] Available input devices:")
    input_device_index = None
    bluetooth_device_index = None
    
    for i in range(p.get_device_count()):
        dev_info = p.get_device_info_by_index(i)
        if dev_info['maxInputChannels'] > 0:
            print(f"  [{i}] {dev_info['name']}")
            
            # Prefer Bluetooth devices
            if 'bluez' in dev_info['name'].lower() or 'bluetooth' in dev_info['name'].lower():
                bluetooth_device_index = i
            elif input_device_index is None:
                input_device_index = i
    
    # Use Bluetooth device if available, otherwise default
    if bluetooth_device_index is not None:
        input_device_index = bluetooth_device_index
        print(f"[Audio] ✓ Using Bluetooth microphone")
    
    if input_device_index is None:
        print("[ERROR] No microphone found!")
        p.terminate()
        sys.exit(1)
    
    selected_device = p.get_device_info_by_index(input_device_index)
    print(f"[Audio] Selected: {selected_device['name']}")
    
    # Open stream
    try:
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            input_device_index=input_device_index,
            frames_per_buffer=8192
        )
    except Exception as e:
        print(f"[ERROR] Failed to open audio stream: {e}")
        p.terminate()
        sys.exit(1)
    
    return p, stream, recognizer

# ============= MAIN PROGRAM =============
def main():
    global running
    
    # Print banner
    print("\n" + "="*70)
    print(" "*15 + "ENGLISH → HINDI SPEECH TRANSLATOR")
    print(" "*18 + "(BLUETOOTH READY - RASPBERRY PI)")
    print("="*70)
    
    # Setup Bluetooth audio routing
    setup_bluetooth_audio()
    
    # Wait a bit for audio system to stabilize
    time.sleep(2)
    
    # Initialize translator
    translator = Translator()
    
    # Initialize audio
    p, stream, recognizer = init_audio()
    
    # Status
    print("\n[System Status]")
    print("  ✓ Translator model loaded")
    print("  ✓ Speech recognition ready")
    print("  ✓ Text-to-speech ready")
    print("  ✓ Bluetooth audio configured")
    print("\n[Instructions]")
    print("  • Speak English into your AirPods/Bluetooth mic")
    print("  • Translation plays through your AirPods/Bluetooth speaker")
    print("\n[Commands]")
    print("  • Say 'exit', 'stop', or 'quit' to shutdown")
    print("  • Press Ctrl+C to force stop")
    print("="*70 + "\n")
    
    stream.start_stream()
    
    try:
        while running:
            try:
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                
                if len(data) == 0:
                    break
                
                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get('text', '').strip()
                    
                    if text:
                        print(f"\n{'─'*70}")
                        print(f"[YOU SAID] {text}")
                        
                        # Check for exit commands
                        if text.lower() in ['exit', 'stop', 'quit', 'bye', 'shutdown']:
                            print("\n[SYSTEM] Shutting down... Goodbye!")
                            running = False
                            break
                        
                        # Translate to Hindi
                        try:
                            hindi_text = translator.translate(text)
                            
                            if hindi_text:
                                print(f"[HINDI]    {hindi_text}")
                                
                                # Speak Hindi translation
                                tts_thread = threading.Thread(
                                    target=speak_text, 
                                    args=(hindi_text,)
                                )
                                tts_thread.daemon = True
                                tts_thread.start()
                            else:
                                print("[WARNING] Empty translation")
                                
                        except Exception as e:
                            print(f"[ERROR] Translation failed: {e}")
            
            except IOError as e:
                if e.errno == -9981:
                    continue
                else:
                    raise
    
    except KeyboardInterrupt:
        print("\n\n[SYSTEM] Interrupted by user")
    
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        print("\n[SYSTEM] Cleaning up...")
        if stream.is_active():
            stream.stop_stream()
        stream.close()
        p.terminate()
        print("[SYSTEM] Program terminated.\n")

if __name__ == "__main__":
    main()