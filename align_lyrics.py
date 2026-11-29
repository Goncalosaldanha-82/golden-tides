"""Time our own lyrics against the sung audio with Whisper (faster-whisper, free, runs on CPU).

    python align_lyrics.py song.mp3 lyrics.txt out.lrc [--model small]

Whisper transcribes the song with word timestamps; each lyric line is then matched, in order, to the best
window of transcribed words (fuzzy, so imperfect hearing of sung words is fine). Lines that cannot be found
are left out (better no subtitle than a wrong one). Output lines: 'start - end: text' (seconds).
"""
import argparse
import difflib
import re
from pathlib import Path


def norm(s):
    return re.findall(r"[a-z0-9áéíóúàâêôãõçñü']+", s.lower())


def lyric_lines(text):
    out = []
    for line in text.splitlines():
        line = re.sub(r"\([^)]*\)", "", line).strip()          # (whispered), (choir) ...
        if line and not line.startswith("[") and norm(line):
            out.append(line)
    return out


def align(audio, lyrics_text, model="small", lang=None):
    from faster_whisper import WhisperModel
    wm = WhisperModel(model, device="cpu", compute_type="int8")
    import subprocess
    import imageio_ffmpeg
    import numpy as np
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(audio), "-ac", "1", "-ar",
                          "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    samples = np.frombuffer(raw, np.float32)                     # decode with ffmpeg (avoids PyAV issues)
    segments, _ = wm.transcribe(samples, word_timestamps=True, language=lang, vad_filter=False,
                                condition_on_previous_text=False, initial_prompt=" ".join(lyric_lines(lyrics_text))[:800])
    words = []
    for seg in segments:
        for w in seg.words or []:
            for tok in norm(w.word):
                words.append((tok, w.start, w.end))
    toks = [w[0] for w in words]
    lines = lyric_lines(lyrics_text)
    # candidate positions of every line (fuzzy), then the best increasing sequence over the whole song
    cands = []
    for line in lines:
        lt = norm(line)
        c = []
        for j in range(len(toks)):
            sc = difflib.SequenceMatcher(None, lt, toks[j:j + len(lt) + 1]).ratio()
            if sc >= 0.5 and toks[j][:2] == lt[0][:2]:
                c.append((j, sc, len(lt)))
        cands.append(c)
    best = {}                                                   # (line index, cand index) -> (score, prev)
    for i, c in enumerate(cands):
        for k, (j, sc, n) in enumerate(c):
            top, prev = sc, None
            for (pi, pk), (ps, _) in best.items():
                pj, _, pn = cands[pi][pk]
                if pi < i and pj + pn - 1 <= j and ps + sc > top:
                    top, prev = ps + sc, (pi, pk)
            best[(i, k)] = (top, prev)
    result = []
    if best:
        node = max(best, key=lambda x: best[x][0])
        while node:
            i, k = node
            j, sc, n = cands[i][k]
            result.append((words[j][1], words[min(len(words) - 1, j + n - 1)][2], lines[i]))
            node = best[node][1]
        result.reverse()
    return result, len(words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("lyrics")
    ap.add_argument("out")
    ap.add_argument("--model", default="small")
    ap.add_argument("--lang")
    a = ap.parse_args()
    res, n = align(a.audio, Path(a.lyrics).read_text(encoding="utf-8"), a.model, a.lang)
    Path(a.out).write_text("\n".join(f"{s:.2f} - {e:.2f}: {t}" for s, e, t in res), encoding="utf-8")
    total = len(lyric_lines(Path(a.lyrics).read_text(encoding="utf-8")))
    print(f"aligned {len(res)}/{total} lyric lines ({n} words heard)")


if __name__ == "__main__":
    main()
