"""Narrated MP4 of a lecture deck: the animated clips of the last build, voiced by the "Andrew" voice.

    python video.py session01              # voice (cached) + video/session01.mp4 + video/session01.srt
    python video.py session01 --limit 4    # first 4 clicks only (quick check)
    python video.py session01 --burn       # also video/session01_subtitled.mp4 with subtitles burned in

Narration is the `say=` text of every click, stored by the scenes in build/<deck>/pages/<Scene>.json.
Each click: its animation plays, the narration starts LEAD s in, and the last frame is held until the
narration ends plus PAUSE s.

Voice: Microsoft's neural voice en-US-AndrewNeural through the free `edge-tts` package (pip install edge-tts).
Only the narration text is sent to Microsoft's online speech service. Each sentence is voiced on its own and
followed by an exact digital silence, which also gives the subtitle timing. Wavs are cached in
video/<deck>_wav/ by a hash of their text, so editing one click re-voices only that click.
Everything in video/ is git-ignored: keep the video local.
"""
from __future__ import annotations
import argparse, asyncio, hashlib, io, json, math, re, sys, textwrap, wave
from fractions import Fraction
from pathlib import Path
import numpy as np
import av

ROOT = Path(__file__).resolve().parent
VOICE, RATE, PITCH = "en-US-AndrewNeural", "-6%", "-2Hz"
SR, SENT_PAUSE = 24000, 0.45      # seconds of silence after each sentence
LEAD, PAUSE = 0.35, 0.9           # narration starts LEAD s into a click; PAUSE s of silence after it
MIN_GAP = 0.38
CUE_CHARS, LINE_CHARS = 84, 46


# ------------------------------------------------------------------ deck
def clicks(deck):
    """[(clip path, narration text)] for every click of the deck, in order."""
    b = ROOT / "build" / deck; out = []
    for sc in json.loads((b / "scenes.json").read_text()):
        slides = json.loads((b / "slides" / f"{sc}.json").read_text())["slides"]
        nar = json.loads((b / "pages" / f"{sc}.json").read_text(encoding="utf-8"))["narration"]
        for i, s in enumerate(slides):
            out.append((b / s["file"].replace("\\", "/"), nar.get(str(i), "")))
    return out


# ------------------------------------------------------------------ voice
def sentences(text):
    return [s for s in re.split(r"(?<=[.!?:])\s+", text.strip()) if s]


def _decode(mp3):
    c = av.open(io.BytesIO(mp3)); rs = av.AudioResampler(format="s16", layout="mono", rate=SR)
    out = [f.to_ndarray().reshape(-1) for fr in c.decode(audio=0) for f in rs.resample(fr)]
    out += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    a = np.concatenate(out).astype(np.int16)
    a[np.abs(a) < 2] = 1                  # keep exact zeros only for the sentence pauses we add
    return a


async def _say(text, tries=5):
    """One sentence -> int16 samples. The online service drops connections now and then: retry with backoff."""
    import edge_tts
    for k in range(tries):
        try:
            buf = b""
            async for ch in edge_tts.Communicate(text, VOICE, rate=RATE, pitch=PITCH).stream():
                if ch["type"] == "audio": buf += ch["data"]
            return _decode(buf)
        except Exception as e:                       # edge_tts raises several connection errors
            if k == tries - 1: raise
            print(f"   voice service: {type(e).__name__}, retrying in {2 ** k} s", flush=True)
            await asyncio.sleep(2 ** k)


def wav_path(deck, text):
    h = hashlib.sha1(f"{VOICE}|{RATE}|{PITCH}|{SENT_PAUSE}|{text}".encode()).hexdigest()[:16]
    d = ROOT / "video" / f"{deck}_wav"; d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}.wav"


async def voice_all(deck, texts):
    for k, t in enumerate(texts, 1):
        if not t: continue
        p = wav_path(deck, t)
        if p.exists(): continue
        parts = []
        for s in sentences(t):
            parts += [await _say(s), np.zeros(int(SR * SENT_PAUSE), np.int16)]
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(np.concatenate(parts).tobytes())
        print(f"voiced click {k}/{len(texts)}", flush=True)


def load_wav(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


# ------------------------------------------------------------------ subtitles
def spans(voice, n):
    z = np.concatenate([[0], (voice == 0).astype(np.int8), [0]]); d = np.diff(z)
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    gaps = [(a, b) for a, b in zip(st, en) if b - a >= MIN_GAP * SR and a > 0]
    if len(gaps) != n: return None
    out, prev = [], 0
    for a, b in gaps: out.append((prev / SR, a / SR)); prev = b
    return out


def split_cue(s):
    if len(s) <= CUE_CHARS: return [s]
    mid = len(s) / 2
    best = min((i for i, ch in enumerate(s) if ch == " "), key=lambda i: abs(i - mid) - (len(s) * .3 if s[i - 1] in ",;:" else 0))
    return split_cue(s[:best]) + split_cue(s[best + 1:])


def lines(cue):
    if len(cue) <= LINE_CHARS: return [cue]
    w = math.ceil(len(cue) / 2) + 2
    while len(ls := textwrap.wrap(cue, w)) > 2: w += 2
    return ls


def cues_for(text, voice, t0):
    ss = sentences(text); sp = spans(voice, len(ss))
    if sp is None:
        tot = len(voice) / SR; L = sum(map(len, ss)); t = 0; sp = []
        for s in ss: dt = tot * len(s) / L; sp.append((t, t + dt)); t += dt
    out = []
    for s, (a, b) in zip(ss, sp):
        parts = split_cue(s); L = sum(map(len, parts)); t = a
        for p in parts:
            dt = (b - a) * len(p) / L; out.append((t0 + t, t0 + t + dt, p)); t += dt
    return out


def srt(cues, path):
    def ts(t):
        ms = round(t * 1000); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    with open(path, "w", encoding="utf-8") as f:
        for i, (a, b, t) in enumerate(cues, 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b)}\n" + "\n".join(lines(t)) + "\n\n")


class Burner:
    def __init__(self, W, H):
        from PIL import ImageFont
        for c in [Path.home() / "AppData/Local/Microsoft/Windows/Fonts/Montserrat-Medium.ttf", Path("C:/Windows/Fonts/Montserrat-Medium.ttf"),
                  Path("C:/Windows/Fonts/segoeui.ttf")]:
            if c.is_file(): self.font = ImageFont.truetype(str(c), round(H * 0.034)); break
        else: self.font = ImageFont.load_default(round(H * 0.034))
        self.W, self.H, self.cache = W, H, {}

    def burn(self, rgb, text):
        from PIL import Image, ImageDraw
        if not text: return rgb
        if text not in self.cache:
            W, H, f = self.W, self.H, self.font
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
            ls = lines(text); lh = round(f.size * 1.32); ws = [d.textlength(l, font=f) for l in ls]
            bw, bh = max(ws) + 2 * f.size, lh * len(ls) + f.size * 0.6; x0, y1 = (W - bw) / 2, H * 0.975; y0 = y1 - bh
            d.rounded_rectangle((x0, y0, x0 + bw, y1), radius=f.size * 0.4, fill=(10, 10, 40, 215))
            for i, (l, w) in enumerate(zip(ls, ws)):
                d.text(((W - w) / 2, y0 + f.size * 0.3 + i * lh), l, font=f, fill=(255, 255, 255, 255))
            self.cache[text] = im
        base = Image.fromarray(rgb).convert("RGBA"); base.alpha_composite(self.cache[text])
        return np.asarray(base.convert("RGB"))


# ------------------------------------------------------------------ video
class Out:
    def __init__(self, path, W, H, fps):
        self.c = av.open(str(path), "w"); self.path = path
        self.vs = self.c.add_stream("libx264", rate=fps); self.vs.width, self.vs.height, self.vs.pix_fmt = W, H, "yuv420p"
        self.vs.options = {"crf": "20", "preset": "medium"}
        self.a = self.c.add_stream("aac", rate=SR); self.a.layout = "mono"; self.a.bit_rate = 96000
        self.vpts = self.apts = 0

    def video(self, rgb):
        fr = av.VideoFrame.from_ndarray(rgb, format="rgb24"); fr.pts = self.vpts; self.vpts += 1
        for pk in self.vs.encode(fr): self.c.mux(pk)

    def audio(self, a):
        for i in range(0, len(a), 1024):
            fr = av.AudioFrame.from_ndarray(a[i:i + 1024].reshape(1, -1), format="s16", layout="mono")
            fr.sample_rate = SR; fr.pts = self.apts; self.apts += fr.samples
            for pk in self.a.encode(fr): self.c.mux(pk)

    def close(self):
        for s in (self.vs, self.a):
            for pk in s.encode(): self.c.mux(pk)
        self.c.close()


def run(deck, limit=None, burn=False):
    cl = clicks(deck)
    if limit: cl = cl[:limit]
    asyncio.run(voice_all(deck, [t for _, t in cl]))
    with av.open(str(cl[0][0])) as c0:
        v0 = c0.streams.video[0]; W, H = v0.codec_context.width, v0.codec_context.height
        fps = Fraction(v0.guessed_rate or v0.base_rate)
    vd = ROOT / "video"; vd.mkdir(exist_ok=True)
    out = vd / f"{deck}.mp4"
    clean = Out(out, W, H, fps); sub = Out(vd / f"{deck}_subtitled.mp4", W, H, fps) if burn else None
    bn = Burner(W, H) if burn else None
    cues, t_end, n_out = [], 0.0, 0

    def emit(rgb, cs):
        nonlocal n_out
        clean.video(rgb)
        if sub:
            t = n_out / fps; tx = next((c[2] for c in cs if c[0] <= t < c[1]), "")
            sub.video(bn.burn(rgb, tx))
        n_out += 1

    for k, (clip, text) in enumerate(cl, 1):
        voice = load_wav(wav_path(deck, text)) if text else np.zeros(0, np.int16)
        cs = cues_for(text, voice, t_end + LEAD) if text else []; cues += cs
        last, n = None, 0
        with av.open(str(clip)) as ci:
            for fr in ci.decode(video=0):
                if (fr.width, fr.height) != (W, H): fr = fr.reformat(W, H)
                last = fr.to_ndarray(format="rgb24"); emit(last, cs); n += 1
        seg = max(n / fps, (LEAD + len(voice) / SR + PAUSE) if text else n / fps + 0.6)
        t_end += seg
        while n_out < round(t_end * fps): emit(last, cs)
        a = np.zeros(round(t_end * SR) - clean.apts, np.int16)
        s0 = int(LEAD * SR); a[s0:s0 + len(voice)] = voice[:max(0, len(a) - s0)]
        clean.audio(a)
        if sub: sub.audio(a)
        print(f"click {k:3d}/{len(cl)}  {seg:5.1f} s   total {t_end / 60:5.1f} min", flush=True)
    clean.close()
    if sub: sub.close()
    srt(cues, out.with_suffix(".srt"))
    print(f"VIDEO -> {out}  ({t_end / 60:.1f} min, {out.stat().st_size / 1e6:.0f} MB)\nSUBS  -> {out.with_suffix('.srt')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("deck"); p.add_argument("--limit", type=int)
    p.add_argument("--burn", action="store_true", help="also write a copy with subtitles burned in")
    a = p.parse_args(); run(a.deck, a.limit, a.burn)
