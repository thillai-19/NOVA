import sounddevice as sd
import soundfile as sf
from pathlib import Path

class AudioPlayer:
    def play(self,source:str) -> tuple[bool , str|None]:
        
        if not Path(source).is_file():
            return False,"Exception: FileNotFoundError"
        
        try:
            data,sample_rate = sf.read(source,dtype="float32")
        except Exception as e:
            return False,f"Unreadable audio file: {e}"
        try:
            sd.play(data,samplerate=sample_rate)
            sd.wait()
        except Exception as e:
            return False,f"PlayBack Error: {e}"
        
        return True,None
    
    def stop(self):
        sd.stop()