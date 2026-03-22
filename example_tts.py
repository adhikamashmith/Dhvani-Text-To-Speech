import os
import gc
import uuid
import re
import json
import zipfile
import time
from pathlib import Path

import torchaudio as ta
import torch
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


print ("i am testing bot")




# ── Supported languages ────────────────────────────────────────
SUPPORTED_LANGUAGES = {
    "ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek",
    "en": "English", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "he": "Hebrew", "hi": "Hindi", "it": "Italian", "ja": "Japanese",
    "ko": "Korean", "ms": "Malay", "nl": "Dutch", "no": "Norwegian",
    "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish",
    "sw": "Swahili", "tr": "Turkish", "zh": "Chinese",
}

# ── Unicode script ranges per language ────────────────────────
SCRIPT_RANGES = {
    "ar": r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]",
    "he": r"[\u0590-\u05FF\uFB1D-\uFB4F]",
    "hi": r"[\u0900-\u097F]",
    "ru": r"[\u0400-\u04FF]",
    "el": r"[\u0370-\u03FF\u1F00-\u1FFF]",
    "zh": r"[\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]",
    "ja": r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]",
    "ko": r"[\uAC00-\uD7AF\u1100-\u11FF]",
    "tr": r"[ğüşıöçĞÜŞİÖÇ]",
    "de": r"[äöüÄÖÜß]",
    "fr": r"[àâæçéèêëïîôœùûüÿÀÂÆÇÉÈÊËÏÎÔŒÙÛÜŸ]",
    "es": r"[áéíóúüñÁÉÍÓÚÜÑ¿¡]",
    "pt": r"[ãõáéíóúâêôàçÃÕÁÉÍÓÚÂÊÔÀÇ]",
    "pl": r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]",
    "sv": r"[åäöÅÄÖ]",
    "fi": r"[äöÄÖ]",
    "da": r"[æøåÆØÅ]",
    "no": r"[æøåÆØÅ]",
}

LATIN_KEYWORD_HINTS = {
    "hi": ["hai", "kya", "ka", "ki", "ke", "aur", "nahi", "bhai", "yeh", "nahin", "hoon", "hain",
           "toh", "mein", "main", "pe", "se", "wahi", "soch", "raha", "tha", "upar", "mat", "haar"],
    "tr": ["bir", "bu", "ile", "için", "değil", "ama", "çok", "daha", "ben", "sen"],
    "ms": ["yang", "dan", "untuk", "dengan", "tidak", "ada", "saya", "anda", "itu", "ini"],
    "sw": ["na", "kwa", "ni", "ya", "wa", "la", "za", "cha", "mwa", "katika"],
    "de": ["der", "die", "das", "und", "ist", "ein", "nicht", "ich", "sie", "wir"],
    "fr": ["les", "des", "une", "est", "pas", "que", "qui", "dans", "pour", "sur"],
    "es": ["los", "las", "una", "está", "pero", "para", "como", "que", "con", "por"],
    "pt": ["que", "não", "com", "para", "uma", "por", "isso", "mas", "como", "são"],
    "nl": ["het", "een", "van", "zijn", "dat", "niet", "ook", "maar", "door", "als"],
    "pl": ["nie", "tak", "ale", "już", "się", "jest", "jak", "tego", "czy", "jestem"],
    "sv": ["och", "att", "det", "som", "för", "inte", "till", "på", "med", "ett"],
    "fi": ["on", "ei", "se", "hän", "minä", "sinä", "olla", "että", "kun", "niin"],
    "da": ["og", "er", "det", "den", "ikke", "til", "at", "på", "med", "fra"],
    "no": ["og", "er", "det", "ikke", "til", "på", "med", "fra", "som", "han"],
    "it": ["sono", "non", "per", "che", "con", "una", "del", "della", "anche", "come"],
}

# ── Device detection ───────────────────────────────────────────
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

model = ChatterboxTTS.from_pretrained(device=device)
multilingual_model = None
print("Model ready!")

Path("outputs").mkdir(exist_ok=True)
Path("voices").mkdir(exist_ok=True)


# ── CUDA memory management ─────────────────────────────────────
def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def print_vram(label=""):
    if not torch.cuda.is_available():
        return
    alloc  = torch.cuda.memory_allocated()  / 1e9
    reserv = torch.cuda.memory_reserved()   / 1e9
    total  = torch.cuda.get_device_properties(0).total_memory / 1e9
    free   = total - reserv
    print(f"  [VRAM{' ' + label if label else '':10s}] "
          f"allocated={alloc:.2f}GB  reserved={reserv:.2f}GB  "
          f"free≈{free:.2f}GB / {total:.2f}GB")

def get_multilingual_model():
    global multilingual_model
    if multilingual_model is None:
        print("  [INFO] Loading multilingual model on demand...")
        clear_cuda()
        print_vram("before MTL load")
        multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        print_vram("after  MTL load")
    return multilingual_model


# ── Language detection ─────────────────────────────────────────
def detect_language(text: str) -> str:
    for lang in ["ar", "he", "hi", "ru", "el", "zh", "ja", "ko"]:
        if re.search(SCRIPT_RANGES[lang], text):
            return lang
    for lang in ["tr", "de", "fr", "es", "pt", "pl", "sv", "fi", "da", "no"]:
        pattern = SCRIPT_RANGES.get(lang)
        if pattern and re.search(pattern, text):
            return lang
    tokens = set(re.findall(r"\b\w+\b", text.lower()))
    best_lang, best_count = None, 0
    for lang, keywords in LATIN_KEYWORD_HINTS.items():
        count = sum(1 for kw in keywords if kw in tokens)
        if count > best_count:
            best_count = count
            best_lang = lang
    if best_lang and best_count >= 2:
        return best_lang
    return "en"


# ── Script parser ──────────────────────────────────────────────
def normalize_script_line(line: str):
    line = line.strip()
    if not line:
        return None
    line = re.sub(r"^\d+[\.\)]\s*", "", line)
    m = re.match(r"^[\[\(]([^\]\)]+)[\]\)]\s*:?\s*(.+)$", line)
    if m:
        s, d = m.group(1).strip(), m.group(2).strip()
        if s and d: return s, d
    m = re.match(r"^([A-Za-z][A-Za-z0-9 _'-]*?)\s*(?:\([^)]*\))?\s*:\s*(.+)$", line)
    if m:
        s, d = m.group(1).strip(), m.group(2).strip()
        if s and d: return s, d
    m = re.match(r"^([A-Za-z][A-Za-z0-9 _'-]{0,40})\s+[-–—]\s+(.+)$", line)
    if m:
        s, d = m.group(1).strip(), m.group(2).strip()
        if s and d: return s, d
    return None

def parse_script(script: str):
    return [r for line in script.splitlines() if (r := normalize_script_line(line))]


# ── Voice helper ───────────────────────────────────────────────
def get_voice_path(speaker: str):
    for f in Path("voices").glob("*.wav"):
        if f.stem.lower() == speaker.lower():
            return str(f)
    return None

# ── Safe filename helper ───────────────────────────────────────
def safe_filename(speaker: str, line_number: int) -> str:
    """Generate a safe filename: SpeakerName_001.wav"""
    safe_speaker = re.sub(r'[^\w\-]', '_', speaker).strip('_')
    return f"{safe_speaker}_{line_number:03d}.wav"


# ── WAV duration helper ────────────────────────────────────────
def wav_duration_seconds(wav_tensor: torch.Tensor, sr: int) -> float:
    """Return duration in seconds from a (1, N) waveform tensor."""
    return round(wav_tensor.shape[-1] / sr, 3)

def format_duration(seconds: float) -> str:
    """Format seconds as mm:ss.mmm"""
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{m:02d}:{s:06.3f}"


# ── Core generation with OOM retry ────────────────────────────
def generate_line(dialogue: str, lang: str, voice_path: str | None) -> tuple[torch.Tensor, int]:
    needs_mtl = lang not in ("en", "hi") and lang in SUPPORTED_LANGUAGES

    def _gen():
        if needs_mtl:
            mtl = get_multilingual_model()
            if voice_path:
                return mtl.generate(dialogue, language_id=lang,
                                    audio_prompt_path=voice_path), mtl.sr
            return mtl.generate(dialogue, language_id=lang), mtl.sr
        else:
            if voice_path:
                return model.generate(dialogue, audio_prompt_path=voice_path,
                                      exaggeration=0.8, cfg_weight=0.5), model.sr
            return model.generate(dialogue, exaggeration=0.8,
                                  cfg_weight=0.5), model.sr

    try:
        return _gen()
    except torch.cuda.OutOfMemoryError:
        print("  [OOM] Clearing cache and retrying...")
        clear_cuda()
        print_vram("after OOM clear")
        try:
            return _gen()
        except torch.cuda.OutOfMemoryError:
            print("  [OOM] Offloading model to CPU for this line...")
            model.to("cpu")
            clear_cuda()
            wav, sr = _gen()
            model.to(device)
            return wav, sr


# ── Routes ─────────────────────────────────────────────────────
@app.route("/api/health", methods=["GET"])
def health():
    info = {"status": "ok", "device": device, "supported_languages": SUPPORTED_LANGUAGES}
    if torch.cuda.is_available():
        info["vram"] = {
            "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "reserved_gb":  round(torch.cuda.memory_reserved()  / 1e9, 2),
            "total_gb":     round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        }
    return jsonify(info)


@app.route("/api/voices", methods=["GET"])
def list_voices():
    voices = [f.stem for f in Path("voices").glob("*.wav")]
    return jsonify({"voices": voices})


@app.route("/api/upload_voice", methods=["POST"])
def upload_voice():
    saved, errors = [], []
    files = request.files.getlist("voices[]") or []
    single = request.files.get("voice")
    if single:
        files.append(single)
    if not files:
        return jsonify({"error": "No voice files provided"}), 400
    for f in files:
        filename = Path(f.filename).name
        stem = Path(filename).stem
        if not stem:
            errors.append(f"Could not derive speaker name from '{filename}'")
            continue
        if not filename.lower().endswith(".wav"):
            errors.append(f"'{filename}' is not a .wav file")
            continue
        f.save(str(Path("voices") / f"{stem}.wav"))
        saved.append(stem)
    return jsonify({"saved_speakers": saved, "errors": errors})


@app.route("/api/synthesize", methods=["POST"])
def synthesize():
    """
    Synthesize speech and return a ZIP file containing:
      - {Speaker}_{NNN}.wav  for each dialogue line
      - manifest.json        with full metadata + per-line stats
    """

    # ── 0. Save any inline voice uploads ─────────────────────
    all_inline = request.files.getlist("voices[]")
    single_inline = request.files.get("voice")
    if single_inline:
        all_inline.append(single_inline)
    for f in all_inline:
        if f:
            stem = Path(f.filename).stem
            if stem:
                f.save(str(Path("voices") / f"{stem}.wav"))

    # ── 1. Get text ───────────────────────────────────────────
    input_type = request.form.get("input_type", "text")
    language   = request.form.get("language", "en")
    text       = request.form.get("text", "").strip()

    if input_type == "document":
        doc = request.files.get("document")
        if not doc:
            return jsonify({"error": "No document uploaded"}), 400
        text = doc.read().decode("utf-8", errors="ignore").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    try:
        dialogues = parse_script(text)
        session_id = uuid.uuid4().hex
        session_dir = Path("outputs") / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        synthesis_start = time.time()

        # ── Plain monologue (no speaker tags) ─────────────────
        if not dialogues:
            detected_lang = detect_language(text)
            final_lang = detected_lang if detected_lang != "en" else language

            print(f"\n[SIMPLE] lang={final_lang}  chars={len(text)}")
            print_vram("before")
            clear_cuda()

            gen_start = time.time()
            wav, sr = generate_line(text, final_lang, None)
            gen_time = round(time.time() - gen_start, 3)

            duration_s = wav_duration_seconds(wav, sr)
            out_path = session_dir / "monologue_001.wav"
            ta.save(str(out_path), wav.cpu(), sr)
            del wav
            clear_cuda()
            print_vram("after")

            # Build manifest
            manifest = {
                "session_id": session_id,
                "mode": "monologue",
                "total_dialogues": 1,
                "total_duration_seconds": duration_s,
                "total_duration_formatted": format_duration(duration_s),
                "total_synthesis_time_seconds": round(time.time() - synthesis_start, 3),
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "device": device,
                "dialogues": [
                    {
                        "index": 1,
                        "filename": "monologue_001.wav",
                        "speaker": "narrator",
                        "language": final_lang,
                        "language_name": SUPPORTED_LANGUAGES.get(final_lang, final_lang),
                        "text": text,
                        "char_count": len(text),
                        "word_count": len(text.split()),
                        "duration_seconds": duration_s,
                        "duration_formatted": format_duration(duration_s),
                        "synthesis_time_seconds": gen_time,
                        "voice_used": "default",
                        "sample_rate": sr,
                    }
                ]
            }

            zip_path = Path("outputs") / f"{session_id}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(out_path, "monologue_001.wav")
                zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))

            return send_file(str(zip_path), mimetype="application/zip",
                             as_attachment=True, download_name="synthesized.zip")

        # ── Multi-speaker script ──────────────────────────────
        all_speakers        = list(dict.fromkeys(s for s, _ in dialogues))
        speakers_with_voice = [s for s in all_speakers if get_voice_path(s)]
        speakers_no_voice   = [s for s in all_speakers if not get_voice_path(s)]

        # Track per-speaker dialogue counter for numbering
        speaker_line_count: dict[str, int] = {}

        print(f"\n{'='*60}")
        print(f"  SCRIPT  —  {len(dialogues)} lines  |  {len(all_speakers)} speakers")
        print(f"  Custom voices  : {speakers_with_voice or 'none'}")
        print(f"  Default voices : {speakers_no_voice   or 'none'}")
        print_vram("start")
        print(f"{'='*60}")

        dialogue_meta = []
        sr = model.sr

        for i, (speaker, dialogue) in enumerate(dialogues):
            # Increment per-speaker counter
            speaker_line_count[speaker] = speaker_line_count.get(speaker, 0) + 1
            speaker_seq = speaker_line_count[speaker]

            filename   = safe_filename(speaker, speaker_seq)
            out_path   = session_dir / filename
            voice_path = get_voice_path(speaker)
            lang       = detect_language(dialogue)
            voice_label = f"custom  → {voice_path}" if voice_path else "default → [no file uploaded]"

            print(f"\n  [{i+1:02d}/{len(dialogues):02d}] Speaker  : {speaker}")
            print(f"           File     : {filename}")
            print(f"           Language : {lang}")
            print(f"           Voice    : {voice_label}")
            print(f"           Dialogue : {dialogue[:80]}{'...' if len(dialogue) > 80 else ''}")
            print_vram("before gen")

            clear_cuda()
            gen_start = time.time()
            wav, sr   = generate_line(dialogue, lang, voice_path)
            gen_time  = round(time.time() - gen_start, 3)

            duration_s = wav_duration_seconds(wav, sr)
            ta.save(str(out_path), wav.cpu(), sr)
            del wav
            clear_cuda()
            print_vram("after  gen")

            dialogue_meta.append({
                "index": i + 1,
                "filename": filename,
                "speaker": speaker,
                "speaker_dialogue_number": speaker_seq,
                "language": lang,
                "language_name": SUPPORTED_LANGUAGES.get(lang, lang),
                "text": dialogue,
                "char_count": len(dialogue),
                "word_count": len(dialogue.split()),
                "duration_seconds": duration_s,
                "duration_formatted": format_duration(duration_s),
                "synthesis_time_seconds": gen_time,
                "voice_used": voice_path if voice_path else "default",
                "sample_rate": sr,
            })

        # ── Build manifest ────────────────────────────────────
        total_duration = sum(d["duration_seconds"] for d in dialogue_meta)
        total_synth    = round(time.time() - synthesis_start, 3)

        # Per-speaker summary
        speaker_summary = {}
        for d in dialogue_meta:
            sp = d["speaker"]
            if sp not in speaker_summary:
                speaker_summary[sp] = {
                    "speaker": sp,
                    "total_dialogues": 0,
                    "total_duration_seconds": 0.0,
                    "total_duration_formatted": "",
                    "voice_used": d["voice_used"],
                    "languages_used": [],
                }
            speaker_summary[sp]["total_dialogues"]        += 1
            speaker_summary[sp]["total_duration_seconds"] += d["duration_seconds"]
            if d["language"] not in speaker_summary[sp]["languages_used"]:
                speaker_summary[sp]["languages_used"].append(d["language"])

        for sp in speaker_summary:
            dur = round(speaker_summary[sp]["total_duration_seconds"], 3)
            speaker_summary[sp]["total_duration_seconds"] = dur
            speaker_summary[sp]["total_duration_formatted"] = format_duration(dur)

        manifest = {
            "session_id": session_id,
            "mode": "multi_speaker",
            "total_dialogues": len(dialogue_meta),
            "total_speakers": len(all_speakers),
            "total_duration_seconds": round(total_duration, 3),
            "total_duration_formatted": format_duration(total_duration),
            "total_synthesis_time_seconds": total_synth,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": device,
            "speakers_with_custom_voice": speakers_with_voice,
            "speakers_with_default_voice": speakers_no_voice,
            "speaker_summary": list(speaker_summary.values()),
            "dialogues": dialogue_meta,
        }

        # ── Pack ZIP ──────────────────────────────────────────
        print(f"\n  Packing ZIP with {len(dialogue_meta)} audio files + manifest...")
        zip_path = Path("outputs") / f"{session_id}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for d in dialogue_meta:
                file_path = session_dir / d["filename"]
                zf.write(str(file_path), d["filename"])
            zf.writestr("manifest.json",
                        json.dumps(manifest, indent=2, ensure_ascii=False))

        print(f"  ✅ Done  →  {zip_path}")
        print_vram("final")
        print(f"{'='*60}\n")

        return send_file(str(zip_path), mimetype="application/zip",
                         as_attachment=True,
                         download_name=f"script_{dialogues[0][0]}.zip")

    except torch.cuda.OutOfMemoryError:
        clear_cuda()
        return jsonify({
            "error": "CUDA out of memory. Restart the server to fully clear VRAM, then try again."
        }), 500

    except Exception as e:
        import traceback
        traceback.print_exc()
        clear_cuda()
        return jsonify({"error": str(e)}), 500


# ── NEW: Download a single dialogue file by session + filename ──
@app.route("/api/download/<session_id>/<filename>", methods=["GET"])
def download_single(session_id: str, filename: str):
    """
    Serve a single dialogue WAV from a previous synthesis session.
    GET /api/download/{session_id}/{Speaker_001.wav}
    """
    if not re.match(r'^[a-f0-9]{32}$', session_id):
        return jsonify({"error": "Invalid session_id"}), 400
    safe = re.sub(r'[^\w\-.]', '', filename)
    if not safe.endswith(".wav"):
        return jsonify({"error": "Only .wav files are served here"}), 400

    file_path = Path("outputs") / session_id / safe
    if not file_path.exists():
        return jsonify({"error": "File not found"}), 404

    return send_file(str(file_path), mimetype="audio/wav",
                     as_attachment=True, download_name=safe)


# ── NEW: Download full ZIP for a session ──────────────────────
@app.route("/api/download/<session_id>", methods=["GET"])
def download_session_zip(session_id: str):
    """
    Return the pre-built ZIP for a session.
    GET /api/download/{session_id}
    """
    if not re.match(r'^[a-f0-9]{32}$', session_id):
        return jsonify({"error": "Invalid session_id"}), 400

    zip_path = Path("outputs") / f"{session_id}.zip"
    if not zip_path.exists():
        return jsonify({"error": "Session ZIP not found"}), 404

    return send_file(str(zip_path), mimetype="application/zip",
                     as_attachment=True,
                     download_name=f"session_{session_id}.zip")


# ── NEW: Get manifest JSON for a session ──────────────────────
@app.route("/api/manifest/<session_id>", methods=["GET"])
def get_manifest(session_id: str):
    """
    Return the manifest.json for a session as JSON.
    GET /api/manifest/{session_id}
    """
    if not re.match(r'^[a-f0-9]{32}$', session_id):
        return jsonify({"error": "Invalid session_id"}), 400

    zip_path = Path("outputs") / f"{session_id}.zip"
    if not zip_path.exists():
        return jsonify({"error": "Session not found"}), 404

    with zipfile.ZipFile(zip_path, "r") as zf:
        if "manifest.json" not in zf.namelist():
            return jsonify({"error": "Manifest not found in session"}), 404
        data = json.loads(zf.read("manifest.json").decode("utf-8"))

    return jsonify(data)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)