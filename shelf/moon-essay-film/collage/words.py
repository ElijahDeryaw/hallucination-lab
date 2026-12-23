"""Voice essay -> word-level timestamps, and phrase lookup for timing."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np


def transcribe(audio, out, model="small.en"):
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8")
    # decode with ffmpeg ourselves: handles any format and avoids PyAV version clashes
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    samples = np.frombuffer(raw, np.float32)
    segments, _ = m.transcribe(samples, word_timestamps=True, vad_filter=True, language="en" if model.endswith(".en") else None)
    words, lines = [], []
    for s in segments:
        lines.append(f"[{s.start:7.2f}] {s.text.strip()}")
        words += [dict(w=w.word.strip(), s=round(w.start, 3), e=round(w.end, 3)) for w in s.words]
    data = dict(audio=str(audio), duration=round(len(samples) / 16000, 3), words=words)
    Path(out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data, lines


def norm(s):
    return re.sub(r"[^a-z0-9']", "", s.lower().replace("’", "'"))


def find(words, phrase, after=0.0):
    """Start time of the first occurrence of `phrase` at or after `after`."""
    target = [norm(x) for x in phrase.split() if norm(x)]
    seq = [norm(w["w"]) for w in words]
    for i, w in enumerate(words):
        if w["s"] >= after - 0.05 and seq[i:i + len(target)] == target:
            return w["s"]
    raise KeyError(f"phrase {phrase!r} not found after {after:.2f}s")


def captions(words, max_words=5, max_gap=0.45):
    """Group words into short caption chunks: (start, end, text)."""
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w["s"] - cur[-1]["e"] > max_gap or cur[-1]["w"][-1:] in ".!?,;:"):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    res = []
    for i, c in enumerate(out):
        nxt = out[i + 1][0]["s"] if i + 1 < len(out) else c[-1]["e"] + 0.6
        res.append((c[0]["s"], min(nxt, c[-1]["e"] + 0.6), " ".join(x["w"] for x in c).rstrip(",;:.")))
    return res
