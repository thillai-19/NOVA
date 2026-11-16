import soundfile as sf
from nova.audio import AudioValidator,AudioPlayer

def main():
    file_path = "experiments/test_audio.wav"

    validator = AudioValidator()
    is_valid,errors = validator.validate(file_path)

    if is_valid:
        info = sf.info(file_path)
        print("Adudio Validations\n","-"*10)
        print("File Exist: True")
        print(f"Sample Rate: {info.samplerate} Hz")
        print(f"Channels: {info.channels}")
        print(f"Duration: {info.duration}")
        print(f"Format: {info.format} {info.subtype}")
        print("Status: Valid")
        
        print("Playing audio...")
        player = AudioPlayer()
        sucess , error = player.play(file_path)
        if sucess:
            print("Playback completed.")
        else:
            print("Playback Failed:\n",error)
    else:
        print("Validation Failed:\n",errors)
        
if __name__ == "__main__":
    main()