import os
import uuid
import tempfile
import re
from pathlib import Path

import torchaudio as ta
import torch
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ── Device detection ──────────────────────────────────────────
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

# ── Model loading ──────────────────────────────────────────────
model = ChatterboxTTS.from_pretrained(device=device)
multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device=device)

print("Models ready!")

Path("outputs").mkdir(exist_ok=True)
Path("voices").mkdir(exist_ok=True)


# ── Language detection ─────────────────────────────────────────
def detect_language(text):

    hindi_chars = re.search(r'[\u0900-\u097F]', text)

    if hindi_chars:
        return "hi"

    hindi_words = ["hai","kya","ka","ki","ke","aur","nahi","bhai","yeh"]

    for w in hindi_words:
        if f" {w} " in text.lower():
            return "hi"

    return "en"


# ── Script parser ─────────────────────────────────────────────
def parse_script(script):

    dialogues = []

    lines = script.split("\n")

    for line in lines:

        line = line.strip()

        if not line:
            continue

        if ":" in line:

            speaker, text = line.split(":", 1)

            dialogues.append((speaker.strip(), text.strip()))

    return dialogues


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": device})


@app.route("/api/synthesize", methods=["POST"])
def synthesize():

    input_type = request.form.get("input_type", "text")
    language   = request.form.get("language", "en")
    text       = request.form.get("text", "").strip()

    # document input
    if input_type == "document":

        doc = request.files.get("document")

        if not doc:
            return jsonify({"error": "No document uploaded"}), 400

        text = doc.read().decode("utf-8", errors="ignore").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400


    try:

        dialogues = parse_script(text)

        # If script has no speakers → behave like original API
        if not dialogues:

            out_path = f"outputs/{uuid.uuid4().hex}.wav"

            if language == "en":
                wav = model.generate(text)
                ta.save(out_path, wav, model.sr)

            else:
                wav = multilingual_model.generate(text, language_id=language)
                ta.save(out_path, wav, multilingual_model.sr)

            return send_file(
                out_path,
                mimetype="audio/wav",
                as_attachment=True,
                download_name="synthesized.wav",
            )


        segments = []
        sr = model.sr


        for speaker, dialogue in dialogues:

            voice_path = f"voices/{speaker}.wav"

            if not os.path.exists(voice_path):

                return jsonify({
                    "error": f"Voice not found for speaker: {speaker}"
                }), 400


            lang = detect_language(dialogue)


            if lang == "en":

                wav = model.generate(
                    dialogue,
                    audio_prompt_path=voice_path
                )

                sr = model.sr

            else:

                wav = multilingual_model.generate(
                    dialogue,
                    language_id="hi"
                )

                sr = multilingual_model.sr


            segments.append(wav)

            # pause between dialogues
            pause = torch.zeros(1, int(sr * 0.5))
            segments.append(pause)


        final_audio = torch.cat(segments, dim=1)

        out_path = f"outputs/{uuid.uuid4().hex}.wav"

        ta.save(out_path, final_audio, sr)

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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)