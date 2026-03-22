from chatterbox.tts import ChatterboxTTS
import torchaudio as ta

# Load model
model = ChatterboxTTS.from_pretrained(
    "ResembleAI/chatterbox-multilingual",
    device="cpu"
)

# Generate speech
wav = model.generate("Hello Ashmith, your Chatterbox model is working!")

# Save audio
ta.save("output.wav", wav, model.sr)

print("Audio saved as output.wav")