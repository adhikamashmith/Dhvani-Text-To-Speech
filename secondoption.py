import os
import uuid
import tempfile
from pathlib import Path

import torchaudio as ta
import torch
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ── Your original device detection ──────────────────────────────────────────
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

# ── Your original model loading ──────────────────────────────────────────────
model = ChatterboxTTS.from_pretrained(device=device)
multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device=device)

print("Models ready!")

Path("outputs").mkdir(exist_ok=True)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": device})


@app.route("/api/synthesize", methods=["POST"])
def synthesize():
    input_type = request.form.get("input_type", "text")
    language   = request.form.get("language", "en")
    text       = request.form.get("text", "").strip()
    voice_file = request.files.get("voice_clone")

    # If document uploaded, read its text
    if input_type == "document":
        doc = request.files.get("document")
        if not doc:
            return jsonify({"error": "No document uploaded"}), 400
        text = doc.read().decode("utf-8", errors="ignore").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    # Save voice clone to temp file if provided
    voice_path = None
    tmp_voice  = None
    if voice_file and voice_file.filename:
        suffix    = Path(voice_file.filename).suffix or ".wav"
        tmp_voice = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        voice_file.save(tmp_voice.name)
        voice_path = tmp_voice.name

    try:
        out_path = f"outputs/{uuid.uuid4().hex}.wav"

        if language == "en":
            # Your original English generation
            if voice_path:
                wav = model.generate(text, audio_prompt_path=voice_path)
            else:
                wav = model.generate(text)
            ta.save(out_path, wav, model.sr)
        else:
            # Your original multilingual generation
            wav = multilingual_model.generate(text, language_id=language)
            ta.save(out_path, wav, multilingual_model.sr)

        return send_file(
            out_path,
            mimetype="audio/wav",
            as_attachment=True,
            download_name="synthesized.wav",
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    finally:
        if tmp_voice:
            try:
                os.unlink(tmp_voice.name)
            except Exception:
                pass


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)