#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ctf_decoders.py - signal/bit decoders used by sdrflag.py (numpy only).

Audio-level : voice detector, DTMF, Morse, SSTV (Martin/Scottie/Robot/PD),
              line-raster images (NOAA APT, WEFAX, custom), AFSK 1200 + AX.25,
              RTTY/Baudot, generic AFSK, spectrogram "painting"
Bit-level   : ASCII (MSB/LSB, offsets, 7/8 bit), UART framing, Manchester,
              NRZI, HDLC/AX.25, POCSAG, base64/hex/base32, file carving,
              bits-as-image (QR codes, bitmaps)
RF helpers  : RDS (from FM MPX)

Every tester returns Result objects with a 0..1 score so the triage script
can rank scenarios.
"""

import base64
import os
import binascii
import math
import re
import struct
import wave
import zlib

import numpy as np

EPS = 1e-20
DEFAULT_FLAG_RE = r"(?i)(?:flag|ctf|htb|thm|picoctf|ductf|[a-z0-9_]{2,12})\{[^{}\n]{1,120}\}"


# =============================================================================
#  Result container
# =============================================================================

class Result:
    def __init__(self, name, score, summary, files=None, text=None, details=None):
        self.name = name
        self.score = float(max(0.0, min(1.0, score)))
        self.summary = summary
        self.files = list(files or [])
        self.text = text
        self.details = details or {}
        self.flags = []

    def to_dict(self):
        return dict(name=self.name, score=round(self.score, 3), summary=self.summary,
                    files=self.files, text=(self.text[:4000] if self.text else None),
                    flags=self.flags, details=self.details)


# =============================================================================
#  Generic DSP helpers
# =============================================================================

def movavg(x, n):
    x = np.asarray(x)
    n = int(max(1, min(int(n), len(x))))
    if n <= 1:
        return x.astype(np.complex128 if np.iscomplexobj(x) else np.float64)
    dt = np.complex128 if np.iscomplexobj(x) else np.float64
    c = np.cumsum(np.concatenate(([0], x.astype(dt))))
    y = (c[n:] - c[:-n]) / n
    left = (n - 1) // 2
    return np.concatenate((np.full(left, y[0]), y, np.full(n - 1 - left, y[-1])))


def fft_filter(x, fs, f_lo, f_hi, trans=None):
    """Zero-phase band-pass by FFT. For real x, f_lo/f_hi are >= 0."""
    n = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    if not np.iscomplexobj(x):
        f = np.abs(f)
    trans = trans or max(0.1 * (f_hi - f_lo), 3 * fs / n)
    up = np.clip((f - (f_lo - trans / 2)) / trans, 0, 1)
    dn = np.clip(((f_hi + trans / 2) - f) / trans, 0, 1)
    h = 0.5 * (1 - np.cos(np.pi * up)) * 0.5 * (1 - np.cos(np.pi * dn))
    y = np.fft.ifft(X * h)
    return y if np.iscomplexobj(x) else y.real


def analytic(x):
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h)


def inst_freq(z, fs, smooth=1):
    d = z[1:] * np.conj(z[:-1])
    if smooth > 1:
        d = movavg(d, smooth)
    f = np.angle(d) * fs / (2 * np.pi)
    return np.concatenate((f[:1], f))


def resample(x, fs_in, fs_out):
    """Low-pass + linear interpolation (fine for analysis purposes)."""
    if abs(fs_in - fs_out) < 1e-6:
        return np.asarray(x)
    if fs_out < fs_in:
        y = _lp_complex(x, fs_in, 0.45 * fs_out)
        x = y if np.iscomplexobj(x) else y.real
    n_out = int(len(x) * fs_out / fs_in)
    t = np.arange(n_out) * (fs_in / fs_out)
    i = np.arange(len(x))
    if np.iscomplexobj(x):
        return (np.interp(t, i, x.real) + 1j * np.interp(t, i, x.imag)).astype(np.complex64)
    return np.interp(t, i, x).astype(np.float32)


def _lp_complex(x, fs, cut):
    n = len(x)
    f = np.abs(np.fft.fftfreq(n, 1.0 / fs))
    tr = max(0.1 * cut, 3 * fs / n)
    h = 0.5 * (1 + np.cos(np.pi * np.clip((f - (cut - tr / 2)) / tr, 0, 1)))
    return np.fft.ifft(np.fft.fft(x) * h)


def runs_of(seq):
    seq = np.asarray(seq)
    if len(seq) == 0:
        return np.array([], int), np.array([], int)
    idx = np.flatnonzero(np.diff(seq)) + 1
    starts = np.concatenate(([0], idx))
    ends = np.concatenate((idx, [len(seq)]))
    return seq[starts], ends - starts


def merge_short(vals, lens, min_len):
    vals, lens = list(map(int, vals)), list(map(int, lens))
    for _ in range(3):
        nv, nl = [], []
        for v, l in zip(vals, lens):
            if nl and (l < min_len or nv[-1] == v):
                nl[-1] += l
            else:
                nv.append(v)
                nl.append(l)
        mv, ml = [], []
        for v, l in zip(nv, nl):
            if mv and mv[-1] == v:
                ml[-1] += l
            else:
                mv.append(v)
                ml.append(l)
        if len(ml) == len(lens):
            break
        vals, lens = mv, ml
    return np.array(vals, int), np.array(lens, int)


def otsu(v):
    v = np.asarray(v, float)
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi <= lo:
        return lo
    h, e = np.histogram(np.clip(v, lo, hi), bins=256, range=(lo, hi))
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    k = int(np.argmax(w0 * w1 * (m0 - m1) ** 2))
    return c[k]


def tone_energy(audio, fs, f0, win):
    """Envelope of the component at f0 (complex mixing + moving average)."""
    t = np.arange(len(audio)) / fs
    return np.abs(movavg(audio * np.exp(-2j * np.pi * f0 * t), win))


def audio_peaks(audio, fs, fmin=200, fmax=4000, n=4, min_sep=60):
    """Strongest spectral peaks of real audio: list of (freq, rel_power)."""
    nfft = 1 << int(min(17, max(10, np.log2(len(audio) / 4))))
    seg = audio[:len(audio) // nfft * nfft].reshape(-1, nfft) if len(audio) >= nfft else \
        np.pad(audio, (0, nfft - len(audio)))[None, :]
    seg = seg[:: max(1, len(seg) // 256)]
    P = np.mean(np.abs(np.fft.rfft(seg * np.hanning(nfft), axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    sel = (f >= fmin) & (f <= fmax)
    Ps = movavg(P, 3)
    out = []
    tot = P[sel].sum() + EPS
    idx = np.flatnonzero(sel)
    order = idx[np.argsort(Ps[idx])[::-1]]
    for i in order:
        if all(abs(f[i] - o[0]) > min_sep for o in out):
            out.append((float(f[i]), float(Ps[i] * 3 / tot)))
        if len(out) >= n:
            break
    return out


def estimate_unit(lengths, max_units=40):
    r = np.asarray(lengths, float)
    r = r[r > 0]
    if len(r) < 4:
        return None, None
    b = np.percentile(r, 5) if len(r) >= 20 else r.min()
    rr = r[r <= max_units * b]
    if len(rr) < 3:
        rr = r
    cands = b * np.linspace(1.15, 0.3, 341)
    errs = np.array([np.mean(np.abs(rr / T - np.maximum(1, np.round(rr / T))) /
                             np.sqrt(np.maximum(1, np.round(rr / T)))) for T in cands])
    ok = np.flatnonzero(errs <= errs.min() * 1.2 + 0.01)
    T = cands[ok[0]]
    for _ in range(3):
        T = rr.sum() / np.maximum(1, np.round(rr / T)).sum()
    u = rr / T
    return float(T), float(np.mean(np.abs(u - np.maximum(1, np.round(u)))))


def robust_unit(vals, lens, min0=2):
    best = (None, None, vals, lens)
    m = max(1.0, float(min0))
    for _ in range(10):
        v, l = merge_short(vals, lens, int(math.ceil(m)))
        if len(l) < 8:
            break
        T, err = estimate_unit(l[1:-1] if len(l) > 6 else l)
        if T:
            if best[0] is None or err < best[1] - 0.02:
                best = (T, err, v, l)
            if T >= 2.5 * m and err < 0.15:
                return T, err, v, l
        m *= 1.6
    return best


def runs_to_bits(vals, lens, T, max_units=100000):
    u = np.clip(np.round(np.asarray(lens) / T).astype(int), 1, max_units)
    return "".join(str(int(v)) * int(k) for v, k in zip(vals, u))


# =============================================================================
#  Output helpers: PNG / WAV / spectrogram
# =============================================================================

def write_png(path, img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = to_u8(img)
    h, w = img.shape[:2]
    ct = 0 if img.ndim == 2 else 2
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0)) +
                 chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return path


def to_u8(img, lo_pct=1, hi_pct=99.5):
    img = np.asarray(img, float)
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def write_wav(path, audio, fs):
    a = np.asarray(audio, float)
    a = a - np.mean(a)
    pk = np.percentile(np.abs(a), 99.9) + EPS
    a = np.clip(a / pk * 0.8, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(round(fs)))
        w.writeframes((a * 32767).astype("<i2").tobytes())
    return path


def spectrogram(x, fs, cols=512, max_rows=1500):
    """Return (S_lin[rows, cols], freqs) with time downwards."""
    x = np.asarray(x)
    cplx = np.iscomplexobj(x)
    nfft = int(2 ** round(np.log2(cols if cplx else 2 * cols)))
    nfft = max(32, min(nfft, len(x)))
    hop = max(nfft // 2, (len(x) - nfft) // max_rows + 1)
    nrow = max(1, (len(x) - nfft) // hop + 1)
    idx = np.arange(nfft)[None, :] + hop * np.arange(nrow)[:, None]
    fr = x[idx] * np.hanning(nfft)
    if cplx:
        S = np.abs(np.fft.fftshift(np.fft.fft(fr, axis=1), axes=1)) ** 2
        f = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs))
    else:
        S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        f = np.fft.rfftfreq(nfft, 1.0 / fs)
    return S, f


def save_spectrogram(path, x, fs, cols=512):
    S, f = spectrogram(x, fs, cols)
    img = to_u8(10 * np.log10(S + EPS), 5, 99.8)
    write_png(path, img)
    return S, f


def painting_score(S):
    """How much a spectrogram looks like a picture drawn in the waterfall.

    A painting shows several simultaneous tones in many different
    combinations, each held steady for a while (pixels). Ordinary
    modulations show one segment (PSK/OFDM/FSK) or gliding harmonics (voice).
    """
    S = np.asarray(S, float)
    if S.shape[0] < 16 or S.shape[1] < 16:
        return 0.0
    r = max(1, S.shape[0] // 300)
    c = max(1, S.shape[1] // 256)
    S = S[:S.shape[0] // r * r, :S.shape[1] // c * c]
    S = S.reshape(S.shape[0] // r, r, S.shape[1] // c, c).mean(axis=(1, 3))
    # cells within ~8 dB of the row's strongest: painted tones are equal
    # strength, while sinc sidelobes of OOK/FSK are >= 13 dB down
    B = (S > np.median(S) * 10) & (S > 0.15 * S.max(axis=1, keepdims=True))
    occ = np.flatnonzero(B.mean(axis=0) > 0.02)
    if len(occ) < 2 or occ[-1] - occ[0] < 8:
        return 0.0
    B = B[:, occ[0]:occ[-1] + 1]
    Ba = B[B.any(axis=1)]
    if len(Ba) < 10:
        return 0.0
    seg = np.array([np.sum(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))) == 1) for row in Ba])
    mean_k = float(np.mean(seg))
    w = Ba.shape[1]
    q = Ba[:, : w // 4 * 4].reshape(len(Ba), -1, 4).any(axis=2) if w >= 16 else Ba
    distinct = len(set(map(bytes, np.packbits(q, axis=1))))
    persist = float(np.sum(Ba[1:] & Ba[:-1]) / (np.sum(Ba[1:]) + EPS))
    # A pulsed wideband signal switches every column on and off together
    # (one time pattern explains the whole image) and fills its rows; a
    # painting's columns follow different patterns and its rows have gaps.
    prof = np.array([movavg(row.astype(float), 3) for row in B])
    prof = prof[:, prof.mean(axis=0) > 0.05]
    if prof.shape[1] >= 2:
        sv = np.linalg.svd(prof, compute_uv=False)
        rank1 = float(sv[0] ** 2 / (np.sum(sv ** 2) + EPS))
    else:
        rank1 = 1.0
    fill = float(np.median(Ba.mean(axis=1)))
    structure = max(np.clip((0.9 - rank1) / 0.1, 0, 1), np.clip((0.75 - fill) / 0.25, 0, 1))
    return float(np.clip((mean_k - 1.4) / 1.0, 0, 1) * np.clip((distinct - 4) / 10, 0, 1) *
                 np.clip((persist - 0.55) / 0.3, 0, 1) * structure)


# =============================================================================
#  Text / flag helpers
# =============================================================================

_PRINT = np.zeros(256, bool)
_PRINT[32:127] = True
_PRINT[[9, 10, 13]] = True


def strings_of(b, minlen=4):
    """Like `strings`: list of printable runs."""
    arr = np.frombuffer(bytes(b), np.uint8)
    if len(arr) == 0:
        return []
    p = _PRINT[arr]
    v, l = runs_of(p.astype(np.int8))
    out, pos = [], 0
    for vi, li in zip(v, l):
        if vi and li >= minlen:
            out.append(bytes(arr[pos:pos + li]).decode("ascii", "replace"))
        pos += li
    return out


def text_score(b):
    """Fraction of bytes inside printable runs >= 4, penalising repetitive filler."""
    b = bytes(b)
    if len(b) < 4:
        return 0.0
    ss = strings_of(b, 4)
    cov = sum(len(s) for s in ss) / len(b)
    if not ss:
        return 0.0
    joined = "".join(ss)
    distinct = len(set(joined))
    if distinct < 4:   # e.g. 'UUUU' from a 0101 preamble
        cov *= 0.2
    # random printable bytes are ~65% alphanumeric; text/base64/hex are >90%
    good = sum(c.isalnum() or c in " _{}-.,!?:'\"\r\n=/+" for c in joined) / max(1, len(joined))
    lt = [c for c in joined.lower() if c.isalpha() or c == " "]
    common = sum(c in "etaoinshrdlu " for c in lt) / max(1, len(lt))
    english = np.clip((common - 0.42) / 0.2, 0, 1)
    hexlike = all(c in "0123456789abcdefABCDEF \n" for c in joined)
    b64like = re.fullmatch(r"[A-Za-z0-9+/=\s]+", joined) is not None and len(joined) >= 16
    form = 1.0 if (english > 0 or hexlike) else (0.6 if b64like else 0.0)
    form = max(form * (0.6 + 0.4 * english),
               1.0 if re.search(r"[A-Za-z0-9_]{2,}\{[ -~]{3,80}\}", joined) else 0)
    # character entropy: 'UUUUqZUUU' or 'ooooow_w' are not messages
    cnt = np.bincount(np.frombuffer(joined.encode("ascii", "replace"), np.uint8), minlength=256)
    pr = cnt[cnt > 0] / cnt.sum()
    H = float(-(pr * np.log2(pr)).sum())
    ent = np.clip((H - 2.8) / 0.9, 0, 1)
    size = min(1.0, len(joined) / 12)
    return float(cov * np.clip((good - 0.72) / 0.2, 0, 1) * form * ent * size)


_KNOWN_PREFIX = re.compile(r"(?i)(?:^|[^a-z])(flag|ctf|htb|thm|picoctf|ductf|grcon|grc|key|secret|cyber)\d*$")


_NUMWORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
             "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13"}
PLAIN_FLAG_RE = re.compile(r"(?i)(?:\bf|\?)lag\s*#?\s*(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|"
                           r"eleven|twelve|thirteen)?\s*(?:is|=|:)\s+([A-Za-z0-9_\-]{3,40})")


def find_flags(text, flag_re=DEFAULT_FLAG_RE):
    """Flag-like strings. With the default pattern, a generic prefix only
    counts if the body looks like a real flag (not random decoded bytes).
    Also catches plain-language flags as sent over CW/voice/RTTY, e.g.
    'FLAG 1 IS KALADIN' -> 'flag1: KALADIN'."""
    if not text:
        return []
    out = set()
    if flag_re == DEFAULT_FLAG_RE:
        for m in PLAIN_FLAG_RE.finditer(text):
            word = m.group(2)
            if word.lower() not in ("is", "the", "a", "an", "flag", "opening", "open"):
                num = m.group(1) or ""
                out.add("flag%s: %s" % (_NUMWORDS.get(num.lower(), num), word))
    for m in re.finditer(flag_re, text):
        f = m.group(0)
        if flag_re != DEFAULT_FLAG_RE:
            out.add(f)
            continue
        pre, body = f.split("{", 1)
        body = body[:-1]
        clean = "\\x" not in body and len(body) >= 3 and \
            sum(c.isalnum() or c in "_-!.@#$?" for c in body) / len(body) >= 0.85
        known = bool(_KNOWN_PREFIX.search(pre))
        # unknown prefixes: only flag-shaped bodies (words joined by _ or -)
        generic = (re.fullmatch(r"[A-Za-z]{2,12}\d{0,2}", pre or "") is not None and
                   re.search(r"[A-Za-z0-9]{2,}[_\-][A-Za-z0-9]{2,}", body) is not None)
        if clean and (known or generic):
            out.add(f)
    # a flag cut off at the end of a recording is a prefix of a complete one
    out = {f for f in out if not any(g != f and g.startswith(f) for g in out)}
    return sorted(out)


def try_text_decodings(s):
    """base64 / base32 / hex / binary-in-ascii decodings of a string."""
    out = []
    t = s.strip()
    cands = re.findall(r"[A-Za-z0-9+/=]{16,}", t)
    for c in cands:
        for name, fn in (("base64", lambda z: base64.b64decode(z + "=" * (-len(z) % 4))),
                         ("base32", lambda z: base64.b32decode(z + "=" * (-len(z) % 8))),
                         ("hex", lambda z: binascii.unhexlify(z) if len(z) % 2 == 0 else b"")):
            try:
                d = fn(c)
            except Exception:
                continue
            if d and text_score(d) > 0.8:
                out.append((name, c, d.decode("ascii", "replace")))
    for c in re.findall(r"[01 ]{32,}", t):
        z = c.replace(" ", "")
        d = bytes(int(z[i:i + 8], 2) for i in range(0, len(z) // 8 * 8, 8))
        if text_score(d) > 0.8:
            out.append(("binary-text", c[:40], d.decode("ascii", "replace")))
    return out


FILE_MAGIC = [(b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpg"), (b"GIF8", "gif"),
              (b"PK\x03\x04", "zip"), (b"%PDF-", "pdf"), (b"\x1f\x8b\x08", "gz"),
              (b"7z\xbc\xaf\x27\x1c", "7z"), (b"OggS\x00", "ogg"), (b"RIFF", "riff")]


def _valid(ext, d):
    """Cheap structural checks so random bytes don't count as files."""
    if ext == "png":
        return d[12:16] == b"IHDR"
    if ext == "jpg":
        # any legal marker after SOI: APPn, COM, DQT, DHT, SOFn
        return len(d) > 100 and (0xE0 <= d[3] <= 0xEF or d[3] in (0xFE, 0xDB, 0xC4, 0xC0, 0xC2)) \
            and b"\xff\xd9" in d[4:]
    if ext == "gif":
        return d[:6] in (b"GIF87a", b"GIF89a")
    if ext == "zip":
        return len(d) > 30 and d[8] in (0, 8) and d[9] == 0 and b"PK\x05\x06" in d
    if ext == "pdf":
        return d[5:8] in (b"1.0", b"1.1", b"1.2", b"1.3", b"1.4", b"1.5", b"1.6", b"1.7", b"2.0")
    if ext == "gz":
        return len(d) > 18 and d[3] < 0x20
    if ext == "riff":
        return d[8:12] in (b"WAVE", b"AVI ", b"WEBP")
    return True


def carve_files(b, out_prefix):
    """Save data starting at known (and structurally valid) file signatures.
    Returns [(ext, path, offset)]."""
    out = []
    b = bytes(b)
    for magic, ext in FILE_MAGIC:
        o = b.find(magic)
        while o >= 0:
            end = len(b)
            if ext == "png":
                e = b.find(b"IEND", o)
                end = e + 8 if e > 0 else end
            elif ext == "jpg":
                e = b.find(b"\xff\xd9", o)
                end = e + 2 if e > 0 else end
            if _valid(ext, b[o:end]):
                p = "%s_%d.%s" % (out_prefix, o, ext)
                open(p, "wb").write(b[o:end])
                out.append((ext, p, o))
                break
            o = b.find(magic, o + 1)
    return out


# =============================================================================
#  Bit-level decoders
# =============================================================================

def bits_to_bytes(bits, offset=0, lsb_first=False, width=8):
    a = np.frombuffer(bits[offset:].encode(), np.uint8) - 48
    n = len(a) // width
    if n == 0:
        return b""
    a = a[:n * width].reshape(n, width)
    if lsb_first:
        a = a[:, ::-1]
    w = 1 << np.arange(width - 1, -1, -1)
    return bytes((a * w).sum(axis=1).astype(np.uint8))


def manchester(bits, phase, one="10"):
    s = bits[phase:]
    s = s[:len(s) // 2 * 2]
    out = []
    bad = 0
    for i in range(0, len(s), 2):
        p = s[i:i + 2]
        if p[0] == p[1]:
            bad += 1
            out.append("0")
        else:
            out.append("1" if p == one else "0")
    return "".join(out), bad / max(1, len(s) // 2)


def nrzi_decode(bits):
    """Transition = 0, no transition = 1 (HDLC/AX.25/USB convention)."""
    return "".join("1" if bits[i] == bits[i - 1] else "0" for i in range(1, len(bits)))


def uart_decode(wave01, sps, nbits=8, parity=None, stop=1.0, idle=1):
    """Asynchronous serial decode of a 0/1 waveform with `sps` samples/bit.
    Returns (bytes, valid_fraction)."""
    w = np.asarray(wave01, np.int8)
    if idle == 0:
        w = 1 - w
    n = len(w)
    out, good, total = [], 0, 0
    i = 1
    framelen = (1 + nbits + (1 if parity else 0) + stop) * sps
    while i < n - framelen:
        if w[i - 1] == 1 and w[i] == 0:
            c = i + 0.5 * sps
            if w[int(c)] != 0:
                i += 1
                continue
            val = 0
            for k in range(nbits):
                if w[int(c + (1 + k) * sps)]:
                    val |= 1 << k
            p_ok = True
            pos = c + (1 + nbits) * sps
            if parity:
                pb = w[int(pos)]
                ones = bin(val).count("1") + pb
                p_ok = (ones % 2 == 0) if parity == "E" else (ones % 2 == 1)
                pos += sps
            stop_ok = w[int(min(pos, n - 1))] == 1
            total += 1
            if stop_ok and p_ok:
                good += 1
                out.append(val)
            i = int(pos) + 1          # resume from mid stop bit (tolerates early edges)
        else:
            i += 1
    return bytes(out), good / max(1, total)


def crc16_x25(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc ^ 0xFFFF


def hdlc_frames(bits, min_bytes=8):
    """Find HDLC frames (flags 0x7E, bit-stuffing, CRC-16/X.25). bits: str."""
    frames = []
    flags = [m.start() for m in re.finditer("(?=01111110)", bits)]
    for a, b in zip(flags, flags[1:]):
        seg = bits[a + 8:b]
        if len(seg) < min_bytes * 8:
            continue
        if "1111111" in seg:
            continue
        un = re.sub("111110", "11111", seg)
        nb = len(un) // 8
        if nb < min_bytes:
            continue
        data = bytes(int(un[i * 8:(i + 1) * 8][::-1], 2) for i in range(nb))
        ok = crc16_x25(data[:-2]) == (data[-2] | (data[-1] << 8))
        frames.append((data, ok))
    return frames


def ax25_parse(data):
    addrs = []
    i = 0
    while i + 7 <= len(data):
        a = data[i:i + 7]
        call = "".join(chr(c >> 1) for c in a[:6]).strip()
        ssid = (a[6] >> 1) & 0x0F
        addrs.append(call + ("-%d" % ssid if ssid else ""))
        i += 7
        if a[6] & 1:
            break
    if len(addrs) < 2 or i + 2 > len(data):
        return None
    ctrl = data[i]
    info = data[i + 2:-2] if ctrl == 0x03 else data[i + 1:-2]
    path = (",".join(addrs[2:])) if len(addrs) > 2 else ""
    return "%s>%s%s:%s" % (addrs[1], addrs[0], ("," + path) if path else "",
                           info.decode("ascii", "replace"))


POCSAG_SYNC = 0x7CD215D8
POCSAG_IDLE = 0x7A89C197
_NUMERIC = "0123456789*U -)("


def pocsag_decode(bits):
    """Decode POCSAG batches from a bit string. Returns list of dicts."""
    msgs = []
    for inv in (False, True):
        b = bits if not inv else bits.translate(str.maketrans("01", "10"))
        sync = format(POCSAG_SYNC, "032b")
        pos = b.find(sync)
        if pos < 0:
            continue
        cur = None
        while pos >= 0 and pos + 32 + 512 <= len(b):
            batch = b[pos + 32: pos + 32 + 512]
            for k in range(16):
                cw = int(batch[k * 32:(k + 1) * 32], 2)
                if cw == POCSAG_IDLE:
                    if cur:
                        msgs.append(cur)
                    cur = None
                elif not (cw >> 31):
                    if cur:
                        msgs.append(cur)
                    addr = (((cw >> 13) & 0x3FFFF) << 3) | (k // 2)
                    cur = dict(address=addr, function=(cw >> 11) & 3, data="")
                elif cur is not None:
                    cur["data"] += format((cw >> 11) & 0xFFFFF, "020b")
            nxt = pos + 32 + 512
            pos = nxt if b[nxt:nxt + 32] == sync else b.find(sync, nxt)
        if cur:
            msgs.append(cur)
        if msgs:
            break
    for m in msgs:
        d = m["data"]
        m["alpha"] = "".join(chr(int(d[i:i + 7][::-1], 2)) for i in range(0, len(d) // 7 * 7, 7)) \
            .rstrip("\x00\x04\x17 ")
        m["numeric"] = "".join(_NUMERIC[int(d[i:i + 4][::-1], 2)] for i in range(0, len(d) // 4 * 4, 4)) \
            .rstrip(" ")
        del m["data"]
    return msgs


def bits_as_image(bits, out_path, min_w=16, max_w=1024):
    """Look for a row width where the bit stream repeats -> bitmap / QR code."""
    if len(bits) < 256:
        return None
    a = np.frombuffer(bits.encode(), np.uint8).astype(float) - 48.5
    a = a[:200000]
    n = len(a)
    F = np.fft.rfft(a, 2 * n)
    r = np.fft.irfft(np.abs(F) ** 2)[:n]
    r /= r[0] + EPS
    hi = min(max_w, n // 6)
    if hi <= min_w:
        return None
    seg = r[min_w:hi + 1]
    w = int(np.argmax(seg)) + min_w
    strength = float(seg.max())
    # prefer the fundamental width
    for d in (2, 3, 4):
        if w // d >= min_w and r[w // d] > 0.97 * strength:
            w //= d
            strength = float(r[w])
            break
    if strength < 0.4 or len(bits) // w < 12 or w % 8 == 0 and strength < 0.7:
        return None
    rows = min(len(bits) // w, 2048)
    img = (np.frombuffer(bits[:rows * w].encode(), np.uint8) - 48).reshape(rows, w)
    scale = max(1, min(8, 512 // max(w, rows)))
    img = np.kron(1 - img, np.ones((scale, scale), np.uint8)) * 255   # 1 = black
    write_png(out_path, img.astype(np.uint8))
    return dict(width=w, rows=rows, strength=strength,
                qr_like=(w in (21, 25, 29, 33, 37, 41, 45, 49, 53, 57)))


def analyze_bits(bits, out_prefix, label, flag_re=DEFAULT_FLAG_RE, max_bits=60000):
    """Run every bit-level interpretation; return a list of Results."""
    results = []
    bits = bits[:max_bits]
    if len(bits) < 16:
        return results
    variants = {}
    for pol, b in (("", bits), ("inverted ", bits.translate(str.maketrans("01", "10")))):
        variants[pol + "NRZ"] = b
        if pol == "":
            variants["NRZI-decoded"] = nrzi_decode(b)
            for ph in (0, 1):
                m, bad = manchester(b, ph, "10")
                if bad < 0.1:
                    variants["Manchester(10=1,phase%d)" % ph] = m
                    variants["Manchester(01=1,phase%d)" % ph] = m.translate(str.maketrans("01", "10"))
    best = None
    all_text = []
    for vname, vb in variants.items():
        cands = []
        for lsb in (False, True):
            for off in range(8):
                cands.append(("%s, 8-bit %s, offset %d" % (vname, "LSB" if lsb else "MSB", off),
                              bits_to_bytes(vb, off, lsb, 8)))
            for off in range(7):
                cands.append(("%s, 7-bit %s, offset %d" % (vname, "LSB" if lsb else "MSB", off),
                              bits_to_bytes(vb, off, lsb, 7)))
        wv = np.frombuffer(vb.encode(), np.uint8) - 48
        for nb, par, st, tag in ((8, None, 1, "8N1"), (7, "E", 1, "7E1"), (7, None, 1, "7N1"),
                                 (8, None, 2, "8N2"), (5, None, 1.5, "5N1.5 Baudot")):
            if tag.startswith("5"):
                continue
            data, valid = uart_decode(wv, 1, nb, par, st)
            if len(data) >= 4 and valid > 0.6:
                cands.append(("%s, UART %s" % (vname, tag), data))
        for cname, data in cands:
            sc = text_score(data)
            if best is None or sc > best[0]:
                best = (sc, cname, data)
            if sc > 0.5:
                all_text.append((sc, cname, data))
    # file carving on the most likely byte variants
    carved = []
    for vname in ("NRZ", "inverted NRZ"):
        for lsb in (False, True):
            for off in range(8):
                data = bits_to_bytes(variants[vname], off, lsb, 8)
                c = carve_files(data, "%s_%s%s_off%d" % (out_prefix, vname.replace(" ", "_"),
                                                         "_lsb" if lsb else "", off))
                for ext, p, o in c:
                    if ext in ("png", "jpg", "gif", "zip", "pdf", "gz", "7z", "ogg", "riff"):
                        carved.append((ext, p, o, vname, lsb, off))
    if best and best[0] > 0.15:
        sc, cname, data = best
        txt = data.decode("ascii", "replace")
        strings = strings_of(data, 4)
        extra = []
        for s in strings:
            extra += try_text_decodings(s)
        full = "\n".join(strings)
        for name, src, dec in extra:
            full += "\n[%s of %s...] -> %s" % (name, src[:20], dec)
        r = Result("%s: bits -> text (%s)" % (label, cname), min(1.0, sc * 1.05),
                   "%d bytes, %.0f%% printable text. First: %r" % (len(data), 100 * sc, txt[:80]),
                   text=full)
        results.append(r)
    for ext, p, o, vname, lsb, off in carved:
        results.append(Result("%s: embedded %s file" % (label, ext.upper()), 0.9,
                              "%s signature at byte %d (%s, %s, offset %d)" %
                              (ext.upper(), o, vname, "LSB" if lsb else "MSB", off), files=[p]))
    img = bits_as_image(bits, out_prefix + "_bitmap.png")
    if img:
        results.append(Result("%s: bits form an image" % label,
                              min(0.9, 0.2 + 0.6 * img["strength"] + (0.15 if img["qr_like"] else 0)),
                              "bit stream repeats every %d bits -> %dx%d bitmap%s" %
                              (img["width"], img["width"], img["rows"],
                               " (QR-code sized!)" if img["qr_like"] else ""),
                              files=[out_prefix + "_bitmap.png"], details=img))
    hd = [f for f in hdlc_frames(bits) if f[1]] + [f for f in hdlc_frames(nrzi_decode(bits)) if f[1]]
    if hd:
        lines = [ax25_parse(d) or d.hex() for d, ok in hd]
        results.append(Result("%s: HDLC/AX.25 frames" % label, 0.97,
                              "%d frame(s) with valid CRC" % len(hd), text="\n".join(lines)))
    pg = pocsag_decode(bits)
    if pg:
        t = "\n".join("addr %d func %d alpha=%r numeric=%r" % (m["address"], m["function"],
                                                              m["alpha"], m["numeric"]) for m in pg)
        results.append(Result("%s: POCSAG pager" % label, 0.97,
                              "%d message(s)" % len(pg), text=t))
    return results


# =============================================================================
#  Audio-level decoders
# =============================================================================

def voice_score(a, fs):
    """Heuristic speech detector (0..1) + description."""
    a = np.asarray(a, float)
    a = a - np.mean(a)
    if len(a) < fs * 0.5 or np.sqrt(np.mean(a ** 2)) < 1e-9:
        return 0.0, "too short/silent"
    fl = int(0.02 * fs)
    nfr = len(a) // fl
    fr = a[:nfr * fl].reshape(nfr, fl)
    e = np.mean(fr ** 2, axis=1) + EPS
    edb = 10 * np.log10(e)
    dyn = np.percentile(edb, 90) - np.percentile(edb, 10)
    # modulation spectrum of the energy envelope (syllable rate 2-10 Hz)
    env = np.sqrt(e)
    env = env - env.mean()
    M = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
    mf = np.fft.rfftfreq(len(env), 0.02)
    sy = M[(mf >= 1.5) & (mf <= 10)].sum() / (M[(mf >= 0.3) & (mf <= 25)].sum() + EPS)
    # spectrum: speech band share and tonality
    seg = a[: min(len(a), int(fs * 20))]
    nfft = 2048
    nseg = len(seg) // nfft
    if nseg < 2:
        return 0.0, "too short"
    P = np.mean(np.abs(np.fft.rfft(seg[:nseg * nfft].reshape(nseg, nfft) * np.hanning(nfft), axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = P[(f > 250) & (f < 3500)].sum() / (P[(f > 60) & (f < min(fs / 2, 8000))].sum() + EPS)
    inb = P[(f > 250) & (f < 3500)]
    peak = movavg(inb, 3).max() * 3 / (inb.sum() + EPS)
    s_dyn = np.clip((dyn - 6) / 14, 0, 1)
    s_sy = np.clip((sy - 0.3) / 0.35, 0, 1)
    score = (0.4 * s_dyn + 0.35 * s_sy + 0.25 * band)
    if peak > 0.35:
        score *= 0.3      # dominated by a single tone (CW, beacon, data tone)
    if dyn < 4:
        score *= 0.4      # constant envelope: noise, data, SSTV...
    return float(np.clip(score, 0, 1)), "dynamic %.0f dB, syllabic %.2f, speech-band %.0f%%, tonal %.2f" % (
        dyn, sy, 100 * band, peak)


def audio_content(a, fs):
    """Classify demodulated audio as speech / music / tones / noise / silence.

    Speech: pauses between words (many low-energy frames), large dynamic
    range, and a dominant pitch that glides. Music: continuous energy and
    sustained notes (the strongest spectral peak persists frame to frame).
    Returns dict(label, speech, music, features).
    """
    a = np.asarray(a, float)
    a = a - np.mean(a)
    if len(a) < fs * 0.5 or np.std(a) < 1e-9:
        return dict(label="silence", speech=0.0, music=0.0, features={})
    fl = int(0.02 * fs)
    nfr = len(a) // fl
    e = np.mean(a[:nfr * fl].reshape(nfr, fl) ** 2, axis=1) + EPS
    w = 50
    ler = float(np.mean([np.mean(e[i:i + w] < 0.5 * np.mean(e[i:i + w]))
                         for i in range(0, max(1, nfr - w), w)]))
    edb = 10 * np.log10(e)
    dyn = float(np.percentile(edb, 90) - np.percentile(edb, 10))
    n, hop = 2048, 1024
    nf = (len(a) - n) // hop
    if nf < 10:
        return dict(label="unknown", speech=0.0, music=0.0, features={})
    idx = np.arange(n)[None, :] + hop * np.arange(nf)[:, None]
    S = np.abs(np.fft.rfft(a[idx] * np.hanning(n), axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    band = (f > 100) & (f < 4000)
    pk = np.argmax(S[:, band], axis=1)
    persist = float(np.mean(np.abs(np.diff(pk)) <= 1))
    Pm = S.mean(axis=0)
    tonal = float(movavg(Pm[band], 3).max() * 3 / (Pm[band].sum() + EPS))
    flat = float(np.exp(np.mean(np.log(Pm[band] + EPS))) / (np.mean(Pm[band]) + EPS))
    s_pause = np.clip((ler - 0.3) / 0.25, 0, 1)
    s_dyn = np.clip((dyn - 18) / 15, 0, 1)
    s_glide = np.clip((0.55 - persist) / 0.2, 0, 1)
    speech = float(0.4 * s_pause + 0.35 * s_dyn + 0.25 * s_glide)
    sustained = np.clip((persist - 0.4) / 0.15, 0, 1) * np.clip((0.5 - flat) / 0.3, 0, 1)
    # continuous programme: almost no quiet frames, modest dynamics, not noise-flat
    continuous = np.clip((0.3 - ler) / 0.15, 0, 1) * np.clip((14 - dyn) / 8, 0, 1) * \
        np.clip((0.55 - flat) / 0.15, 0, 1)
    music = float((1 - speech) * max(sustained, continuous))
    if tonal > 0.5:
        label = "tone(s)"
    elif flat > 0.6 and dyn < 6:
        label = "noise"
    elif speech >= 0.5 and speech > music:
        label = "speech"
    elif music >= 0.35:
        label = "music"
    elif speech >= 0.35:
        label = "speech?"
    else:
        label = "unclear"
    return dict(label=label, speech=round(speech, 3), music=round(music, 3),
                features=dict(low_energy_ratio=round(ler, 3), dynamic_db=round(dyn, 1),
                              pitch_persistence=round(persist, 3), tonality=round(tonal, 3),
                              flatness=round(flat, 3)))


def _speech_balance(a, fs):
    """dB of the vowel band (300-1000 Hz) above the 4-8 kHz band, measured
    on the loudest 30% of 20 ms frames. Natural speech: roughly +12..+25 dB."""
    fl = int(0.02 * fs)
    nfr = len(a) // fl
    e = np.mean(a[:nfr * fl].reshape(nfr, fl) ** 2, axis=1)
    loud = np.repeat(e > np.percentile(e, 70), fl)
    sp = a[:len(loud)][loud]
    n = 2048
    if len(sp) < 4 * n:
        return None, None
    seg = sp[:len(sp) // n * n].reshape(-1, n)
    P = np.mean(np.abs(np.fft.rfft(seg * np.hanning(n), axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    bal = 10 * np.log10(P[(f > 300) & (f < 1000)].mean() / (P[(f > 4000) & (f < 8000)].mean() + EPS))
    share = P[(f >= 4000) & (f < min(fs / 2, 16000))].sum() / (P[(f > 120) & (f < min(fs / 2, 16000))].sum() + EPS)
    return float(bal), float(share)


def enhance_voice(a, fs, target_db=15.0, lo=120.0, hi=7000.0):
    """Make demodulated speech easy to listen to.

    If the treble during speech is abnormally strong (hash, hiss, distortion,
    pre-emphasis), a smooth high shelf brings the 4-8 kHz band down to a
    natural speech balance instead of cutting it off, so consonants
    (s, sh, f, t) stay intelligible. Then band-limit to 120 Hz-7 kHz and
    normalise the loudness of the speech itself (not of peaks).
    Returns (audio, notes)."""
    a = np.asarray(a, float)
    a = a - np.mean(a)
    notes = []
    if len(a) < fs:
        return a, notes
    bal, share = _speech_balance(a, fs)
    n = len(a)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    g = np.ones_like(f)
    if bal is not None and bal < target_db - 3:
        need = target_db - bal
        g *= 10 ** (-need * np.clip((f - 2500) / 2000, 0, 1) / 20)
        notes.append("treble during speech was %.0f dB too strong (%.0f%% of the energy above 4 kHz, "
                     "masking the voice) - rebalanced" % (need, 100 * share))
    g *= 0.5 * (1 + np.cos(np.pi * np.clip((f - hi) / 800, 0, 1)))       # low-pass
    g *= 0.5 * (1 - np.cos(np.pi * np.clip((f - lo + 60) / 60, 0, 1)))  # remove hum / DC
    y = np.fft.irfft(np.fft.rfft(a) * g, n)
    fl = int(0.02 * fs)
    nfr = len(y) // fl
    e = np.mean(y[:nfr * fl].reshape(nfr, fl) ** 2, axis=1)
    act = e > np.percentile(e, 60)
    rms = np.sqrt(np.mean(e[act])) if act.any() else np.std(y)
    y = np.tanh(y / (rms + EPS) * 0.2 / 0.8) * 0.8     # speech RMS ~0.2, soft-limit peaks
    return y, notes


def write_wav_raw(path, audio, fs):
    """Write audio already scaled to [-1, 1] (no renormalisation)."""
    a = np.clip(np.asarray(audio, float), -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(round(fs)))
        w.writeframes((a * 32767).astype("<i2").tobytes())
    return path


DTMF_LOW = [697, 770, 852, 941]
DTMF_HIGH = [1209, 1336, 1477, 1633]
DTMF_KEYS = ["123A", "456B", "789C", "*0#D"]   # rows 697/770/852/941, cols 1209/1336/1477/1633


def dtmf_groups(a, fs, gap_s=1.0):
    """DTMF digits split into sequences at pauses >= gap_s. Returns list of
    (start_time_s, digits)."""
    ev = dtmf_decode(a, fs, events=True)
    groups = []
    for t, k in ev:
        if groups and t - groups[-1][2] < gap_s:
            groups[-1][1] += k
            groups[-1][2] = t
        else:
            groups.append([t, k, t])
    return [(round(g[0], 2), g[1]) for g in groups]


def repeating_unit(groups):
    """Most common DTMF/morse group and how often it repeats."""
    if not groups:
        return None, 0
    seqs = [g[1] for g in groups]
    best = max(set(seqs), key=seqs.count)
    return best, seqs.count(best)


def dtmf_decode(a, fs, events=False):
    a = np.asarray(a, float)
    fl, hop = int(0.03 * fs), int(0.01 * fs)
    if len(a) < fl * 3:
        return ""
    nfr = (len(a) - fl) // hop + 1
    t = np.arange(fl) / fs
    freqs = DTMF_LOW + DTMF_HIGH
    E = np.exp(-2j * np.pi * np.outer(freqs, t)) * np.hanning(fl)
    keys = []
    for k0 in range(0, nfr, 4096):
        idx = np.arange(fl)[None, :] + hop * np.arange(k0, min(nfr, k0 + 4096))[:, None]
        fr = a[idx]
        P = np.abs(fr @ E.T) ** 2
        tot = np.sum(fr ** 2, axis=1) * fl / 4 + EPS
        lo, hi = P[:, :4], P[:, 4:]
        li, hi_i = lo.argmax(1), hi.argmax(1)
        lsort, hsort = np.sort(lo, 1), np.sort(hi, 1)
        ok = (lsort[:, -1] > 6 * lsort[:, -2]) & (hsort[:, -1] > 6 * hsort[:, -2]) & \
             ((lsort[:, -1] + hsort[:, -1]) > 0.4 * tot) & \
             (np.abs(10 * np.log10((lsort[:, -1] + EPS) / (hsort[:, -1] + EPS))) < 10)
        keys += [DTMF_KEYS[l][h] if o else None for l, h, o in zip(li, hi_i, ok)]
    out, last, cnt, start = [], None, 0, 0
    for i, k in enumerate(keys + [None]):
        if k == last:
            cnt += 1
        else:
            if last is not None and cnt >= 3:
                out.append((start * hop / fs, last))
            last, cnt, start = k, 1, i
    if events:
        return out
    return "".join(k for _, k in out)


MORSE = {".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G",
         "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N",
         "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U",
         "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z", "-----": "0",
         ".----": "1", "..---": "2", "...--": "3", "....-": "4", ".....": "5", "-....": "6",
         "--...": "7", "---..": "8", "----.": "9", ".-.-.-": ".", "--..--": ",", "..--..": "?",
         "-..-.": "/", "-...-": "=", ".-.-.": "+", "-....-": "-", "..--.-": "_", "---...": ":",
         ".----.": "'", "-.-.--": "!", ".-..-.": '"', "-.--.": "(", "-.--.-": ")", ".--.-.": "@",
         "...-..-": "$", ".-...": "&", "-.-.-.": ";"}


def morse_decode_mask(on, fs):
    """Decode Morse from a boolean on/off array. Returns (text, score, wpm)."""
    v, l = runs_of(np.asarray(on, np.int8))
    v, l = merge_short(v, l, max(1, int(0.008 * fs)))
    if len(v) and v[0] == 0:
        v, l = v[1:], l[1:]
    if len(v) and v[-1] == 0:
        v, l = v[:-1], l[:-1]
    on_l = l[v == 1].astype(float)
    if len(on_l) < 6:
        return "", 0.0, 0
    lg = np.log(on_l)
    thr = otsu(lg)
    short, long_ = on_l[lg <= thr], on_l[lg > thr]
    if len(short) == 0 or len(long_) == 0:
        dot = np.median(on_l)
        ratio = 1.0
    else:
        dot = np.median(short)
        ratio = np.median(long_) / dot
    text, sym, chars, valid = [], "", 0, 0
    for vi, li in zip(v, l):
        if vi == 1:
            sym += "." if li < 2 * dot else "-"
        else:
            if li >= 2 * dot:
                if sym:
                    ch = MORSE.get(sym)
                    chars += 1
                    valid += ch is not None
                    text.append(ch if ch else "?")
                    sym = ""
                if li >= 5 * dot:
                    text.append(" ")
    if sym:
        ch = MORSE.get(sym)
        chars += 1
        valid += ch is not None
        text.append(ch if ch else "?")
    if chars == 0:
        return "", 0.0, 0
    # real Morse has tightly clustered dot/dash lengths
    cv = [np.std(c) / (np.mean(c) + EPS) for c in (short, long_) if len(c) > 2]
    consistency = float(np.clip(1.5 - 2.5 * max(cv), 0, 1)) if cv else 0.5
    vf = valid / chars
    rat_ok = 1.0 if 2.0 <= ratio <= 4.5 else (0.3 if ratio == 1.0 else 0.5)
    txt = "".join(text).replace(" ", "")
    if txt:
        top = max(txt.count(c) for c in set(txt)) / len(txt)
        diversity = float(np.clip((0.6 - top) / 0.3, 0, 1)) if len(set(txt)) >= 3 else 0.0
    else:
        diversity = 0.0
    score = vf * rat_ok * min(1.0, chars / 10) * consistency * diversity
    wpm = 1.2 / (dot / fs)
    return "".join(text).strip(), float(score), float(wpm)


def morse_from_audio(a, fs):
    pk = audio_peaks(a, fs, 300, 2500, n=2, min_sep=100)
    if not pk:
        return "", 0.0, 0, None
    f0 = pk[0][0]
    if len(pk) > 1 and pk[1][1] > 0.3 * pk[0][1]:
        return "", 0.0, 0, f0          # two strong tones: FSK, not CW
    env = tone_energy(a, fs, f0, int(0.005 * fs))
    if env.max() <= 0:
        return "", 0.0, 0, f0
    thr = otsu(env)
    text, sc, wpm = morse_decode_mask(env > thr, fs)
    if pk[0][1] < 0.3:
        sc *= 0.5                      # tone does not dominate the audio
    return text, sc, wpm, f0


# ---- SSTV ---------------------------------------------------------------------

def _mode(name, w, groups, period, segs, color, lines_per_group=1):
    return dict(name=name, width=w, groups=groups, period=period, segs=segs, color=color,
                lpg=lines_per_group)


SSTV_MODES = {
    44: _mode("Martin M1", 320, 256, 446.446,
              [("sync", 4.862), ("porch", .572), ("G", 146.432), ("sep", .572), ("B", 146.432),
               ("sep", .572), ("R", 146.432), ("sep", .572)], "RGB"),
    40: _mode("Martin M2", 320, 256, 226.798,
              [("sync", 4.862), ("porch", .572), ("G", 73.216), ("sep", .572), ("B", 73.216),
               ("sep", .572), ("R", 73.216), ("sep", .572)], "RGB"),
    60: _mode("Scottie S1", 320, 256, 428.22,
              [("sep", 1.5), ("G", 138.24), ("sep", 1.5), ("B", 138.24), ("sync", 9.0),
               ("porch", 1.5), ("R", 138.24)], "RGB"),
    56: _mode("Scottie S2", 320, 256, 277.692,
              [("sep", 1.5), ("G", 88.064), ("sep", 1.5), ("B", 88.064), ("sync", 9.0),
               ("porch", 1.5), ("R", 88.064)], "RGB"),
    76: _mode("Scottie DX", 320, 256, 1050.3,
              [("sep", 1.5), ("G", 345.6), ("sep", 1.5), ("B", 345.6), ("sync", 9.0),
               ("porch", 1.5), ("R", 345.6)], "RGB"),
    8: _mode("Robot 36", 320, 120, 300.0,
             [("sync", 9), ("porch", 3), ("Y", 88), ("sep", 4.5), ("porch", 1.5), ("RY", 44),
              ("sync", 9), ("porch", 3), ("Y2", 88), ("sep", 4.5), ("porch", 1.5), ("BY", 44)],
             "YUV", 2),
    12: _mode("Robot 72", 320, 240, 300.0,
              [("sync", 9), ("porch", 3), ("Y", 138), ("sep", 4.5), ("porch", 1.5), ("RY", 69),
               ("sep", 4.5), ("porch", 1.5), ("BY", 69)], "YUV"),
    99: _mode("PD90", 320, 128, 703.04,
              [("sync", 20), ("porch", 2.08), ("Y", 170.24), ("RY", 170.24), ("BY", 170.24),
               ("Y2", 170.24)], "YUV", 2),
    95: _mode("PD120", 640, 248, 508.48,
              [("sync", 20), ("porch", 2.08), ("Y", 121.6), ("RY", 121.6), ("BY", 121.6),
               ("Y2", 121.6)], "YUV", 2),
    96: _mode("PD180", 640, 248, 754.24,
              [("sync", 20), ("porch", 2.08), ("Y", 183.04), ("RY", 183.04), ("BY", 183.04),
               ("Y2", 183.04)], "YUV", 2),
}
VIS_NAMES = {8: "Robot 36", 12: "Robot 72", 44: "Martin M1", 40: "Martin M2", 60: "Scottie S1",
             56: "Scottie S2", 76: "Scottie DX", 93: "PD50", 99: "PD90", 95: "PD120", 96: "PD180",
             97: "PD240", 98: "PD160", 94: "PD290", 55: "Wraase SC2-180", 113: "Pasokon P3",
             32: "Martin M3", 36: "Martin M4"}


def sstv_freq(a, fs):
    z = analytic(fft_filter(a, fs, 900, 2600))
    return inst_freq(z, fs, max(1, int(0.0003 * fs))), z


def sstv_find_vis(f, fs):
    """Return list of (vis_code, image_start_sample, parity_ok)."""
    f10 = movavg(f, int(0.008 * fs))
    lead = np.abs(f10 - 1900) < 70
    v, l = runs_of(lead.astype(np.int8))
    out = []
    pos = 0
    ms = fs / 1000.0
    for vi, li in zip(v, l):
        if vi == 1 and li > 180 * ms:
            e = pos + li
            # refine: where f crosses 1550 near e
            w = f10[max(0, e - int(20 * ms)): e + int(20 * ms)]
            cross = np.flatnonzero(w < 1550)
            if len(cross):
                e = max(0, e - int(20 * ms)) + int(cross[0])
            seg = lambda a_ms, b_ms: f[int(e + a_ms * ms): int(e + b_ms * ms)]
            sb = seg(5, 25)
            if len(sb) and abs(np.median(sb) - 1200) < 90:
                code, par = 0, 0
                for i in range(8):
                    s = seg(30 + 30 * i + 6, 60 + 30 * i - 6)
                    if not len(s):
                        break
                    bit = 1 if np.median(s) < 1200 else 0
                    if i < 7:
                        code |= bit << i
                    else:
                        par = bit
                ok = (bin(code).count("1") % 2) == par
                out.append((code, int(e + 300 * ms), ok))
        pos += li
    return out


def sstv_decode(f, fs, mode, t0, max_groups=None):
    """Decode an image from instantaneous frequency f, image start t0 (samples)."""
    ms = fs / 1000.0
    P = mode["period"] * ms
    segs = mode["segs"]
    sync_off = 0.0
    sync_dur = None
    acc = 0.0
    for name, d in segs:
        if name == "sync" and sync_dur is None:
            sync_off, sync_dur = acc, d
        acc += d
    if mode["name"].startswith("Scottie"):
        t0 += 9.0 * ms          # Scottie has an extra start sync before line 1
    # sync pulse detection for drift tracking
    fs_ = movavg(f, max(1, int(0.5 * ms)))
    sync = fs_ < 1350
    v, l = runs_of(sync.astype(np.int8))
    starts = np.cumsum(np.concatenate(([0], l[:-1])))
    syncs = starts[(v == 1) & (l > 0.5 * sync_dur * ms) & (l < 1.8 * sync_dur * ms)]
    cs = np.concatenate(([0.0], np.cumsum(f)))
    W = mode["width"]
    G = mode["groups"] if max_groups is None else min(mode["groups"], max_groups)
    chans = {}
    matched = 0
    base = t0
    for g in range(G):
        exp = base + g * P + sync_off * ms
        if len(syncs):
            j = np.searchsorted(syncs, exp)
            best = None
            for jj in (j - 1, j):
                if 0 <= jj < len(syncs) and abs(syncs[jj] - exp) < 0.02 * P + 3 * ms:
                    if best is None or abs(syncs[jj] - exp) < abs(best - exp):
                        best = syncs[jj]
            if best is not None:
                matched += 1
                base += 0.2 * (best - exp)       # slowly track drift
                exp = best
        tl = exp - sync_off * ms
        if tl + P >= len(f):
            break
        acc = 0.0
        for name, d in segs:
            if name in ("R", "G", "B", "Y", "Y2", "RY", "BY"):
                a = tl + acc * ms + np.arange(W) * d * ms / W
                b = a + d * ms / W
                ia, ib = a.astype(int), np.maximum(b.astype(int), a.astype(int) + 1)
                vals = (cs[ib] - cs[ia]) / (ib - ia)
                chans.setdefault(name, []).append(np.clip((vals - 1500) / 800, 0, 1))
            acc += d
    if not chans:
        return None, 0.0
    n = min(len(c) for c in chans.values())
    C = {k: np.array(v[:n]) for k, v in chans.items()}
    if mode["color"] == "RGB":
        img = np.stack([C["R"], C["G"], C["B"]], axis=-1)
    else:
        Y = C["Y"]
        RY, BY = C["RY"] - 0.5, C["BY"] - 0.5
        rows = []
        Ys = [Y, C["Y2"]] if "Y2" in C else [Y]
        for yy in Ys:
            r = yy + 1.402 * RY
            gg = yy - 0.344 * BY - 0.714 * RY
            b = yy + 1.772 * BY
            rows.append(np.stack([r, gg, b], axis=-1))
        img = np.stack(rows, axis=1).reshape(-1, W, 3) if len(rows) == 2 else rows[0]
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return img, matched / max(1, G)


def sstv_scan(a, fs, out_prefix):
    f, _ = sstv_freq(a, fs)
    res = []
    vis = sstv_find_vis(f, fs)
    tried = set()
    for code, t0, ok in vis:
        name = VIS_NAMES.get(code, "unknown VIS %d" % code)
        if code in SSTV_MODES and code not in tried:
            tried.add(code)
            img, q = sstv_decode(f, fs, SSTV_MODES[code], t0)
            if img is not None:
                p = write_png("%s_sstv_%s.png" % (out_prefix, name.replace(" ", "")), img)
                res.append(Result("SSTV image (%s)" % name, 0.75 + 0.25 * q,
                                  "VIS code %d%s, %d lines decoded, sync lock %.0f%%" %
                                  (code, "" if ok else " (parity err)", img.shape[0], 100 * q),
                                  files=[p], details=dict(vis=code)))
        elif code not in tried:
            tried.add(code)
            res.append(Result("SSTV (%s)" % name, 0.6,
                              "VIS header found but mode not built in: decode with QSSTV / RX-SSTV / MMSSTV"))
    if not vis:
        # no VIS (maybe trimmed): look for SSTV line syncs at known periods
        fs_ = movavg(f, int(0.001 * fs))
        v, l = runs_of((fs_ < 1350).astype(np.int8))
        starts = np.cumsum(np.concatenate(([0], l[:-1])))
        sy = starts[(v == 1) & (l > 0.003 * fs) & (l < 0.03 * fs)]
        if len(sy) > 10:
            d = np.diff(sy) / fs * 1000
            med = np.median(d)
            inband = np.mean((fs_ > 1400) & (fs_ < 2400))
            for code, m in SSTV_MODES.items():
                per = m["period"] / (2 if m["lpg"] == 2 and m["name"].startswith("Robot 36") else 1)
                if abs(med - per) / per < 0.01 and inband > 0.6:
                    img, q = sstv_decode(f, fs, m, sy[0] - (0 if m["segs"][0][0] == "sync" else
                                                           sum(dd for nn, dd in m["segs"][:4]) * fs / 1000))
                    if img is not None:
                        p = write_png("%s_sstv_noVIS_%s.png" % (out_prefix, m["name"].replace(" ", "")), img)
                        res.append(Result("SSTV image (%s, no VIS)" % m["name"], 0.6 + 0.3 * q,
                                          "line syncs every %.1f ms match %s" % (med, m["name"]), files=[p]))
                    break
    return res


# ---- line-raster images (APT, WEFAX, custom "image over AM/FM") -------------

def line_period(sig, fs, pmin, pmax):
    s = np.asarray(sig, float)
    s = s - np.mean(s)
    n = min(len(s), 1 << 22)
    s = s[:n]
    if np.std(s) < 1e-12:
        return None, 0.0
    F = np.fft.rfft(s, 2 * n)
    r = np.fft.irfft(np.abs(F) ** 2)[:n]
    r /= r[0] + EPS
    lo, hi = int(max(2, pmin * fs)), int(min(n // 4, pmax * fs))
    if hi <= lo + 2:
        return None, 0.0
    k = lo + int(np.argmax(r[lo:hi]))
    for d in (2, 3):     # prefer the fundamental
        if k // d >= lo and r[k // d] > 0.85 * r[k]:
            k = k // d + int(np.argmax(r[max(lo, k // d - 3): k // d + 4])) - min(3, k // d - lo)
    if 0 < k < n - 1:
        a, b, c = r[k - 1], r[k], r[k + 1]
        dd = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
    else:
        dd = 0
    # contrast against surrounding lags (a broad decay is not a line structure)
    nb = r[max(lo, int(k * 0.8)):int(k * 0.9)]
    strength = float(r[k] - (np.median(nb) if len(nb) else 0))
    return float(k + dd), strength


def raster(sig, fs, period_samples, width=None, max_rows=2000, refine=True):
    P = float(period_samples)
    if refine:
        best = (-1, P)
        for cand in P * (1 + np.linspace(-0.003, 0.003, 61)):
            img = _raster(sig, cand, 256, 60)
            if img is None:
                break
            c = np.mean([np.corrcoef(img[i], img[i + 1])[0, 1] for i in range(len(img) - 1)])
            if c > best[0]:
                best = (c, cand)
        P = best[1]
    W = width or int(np.clip(round(P), 64, 2048))
    return _raster(sig, P, W, max_rows), P


def _raster(sig, P, W, max_rows):
    nrows = int((len(sig) - 1) // P)
    if nrows < 4:
        return None
    nrows = min(nrows, max_rows)
    t = (np.arange(nrows)[:, None] * P + np.arange(W)[None, :] * (P / W)).ravel()
    return np.interp(t, np.arange(len(sig)), sig).reshape(nrows, W)


def raster_scan(a, fs, out_prefix, label):
    """Try the audio as a line-scanned image: AM envelope and FM frequency."""
    res = []
    pk = audio_peaks(a, fs, 300, 4000, n=3)
    has2400 = any(abs(p[0] - 2400) < 40 and p[1] > 0.05 for p in pk)
    env = np.abs(analytic(fft_filter(a, fs, 300, min(fs / 2 - 100, 4500))))
    z = analytic(fft_filter(a, fs, 1000, 2600))
    fr = inst_freq(z, fs, max(1, int(0.0005 * fs)))
    dec = max(1, int(fs // 8000))
    for kind, sig in (("AM", env[::dec]), ("FM", fr[::dec])):
        fsd = fs / dec
        if kind == "AM" and np.std(sig) / (np.mean(sig) + EPS) < 0.08:
            continue
        if kind == "FM" and (np.std(sig) < 80 or np.mean((sig > 1300) & (sig < 2500)) < 0.6):
            continue
        P, st = line_period(sig, fsd, 0.05, 2.0)
        if P is None or st < 0.25:
            continue
        per_s = P / fsd
        name, width = "line-scanned image (%s, %.1f ms/line)" % (kind, per_s * 1000), None
        sc = float(np.clip(0.2 + 1.4 * (st - 0.25), 0, 0.9))    # real images: adjacent lines alike
        if kind == "AM" and has2400 and abs(per_s - 0.5) < 0.005:
            name, width, sc = "NOAA APT weather-satellite image", 2080, max(sc, 0.9)
        elif kind == "FM" and abs(per_s - 0.5) < 0.005:
            name, width, sc = "WEFAX / HF fax (120 lpm)", 1809, max(sc, 0.85)
        elif kind == "FM" and abs(per_s - 1.0) < 0.01:
            name, width, sc = "WEFAX / HF fax (60 lpm)", 1809, max(sc, 0.8)
        img, Pr = raster(sig, fsd, P, width)
        if img is None or len(img) < 16:
            continue
        p = write_png("%s_raster_%s.png" % (out_prefix, kind), to_u8(img))
        res.append(Result("%s: %s" % (label, name), sc,
                          "%d lines, period %.3f ms (autocorr %.2f). Horizontal offset/skew may "
                          "need adjusting." % (len(img), Pr / fsd * 1000, st), files=[p]))
    return res


# ---- AFSK / AX.25 / RTTY / generic FSK ----------------------------------------

def afsk_binary(a, fs, f_mark, f_space, baud):
    win = max(1, int(fs / baud * 0.6))
    m = tone_energy(a, fs, f_mark, win)
    s = tone_energy(a, fs, f_space, win)
    act = (m + s) > 0.3 * np.percentile(m + s, 95)
    return (m > s).astype(np.int8), act


def ax25_scan(a, fs, label):
    res = []
    for mark, space, baud, nm in ((1200, 2200, 1200, "Bell 202 / APRS 1200 Bd"),
                                  (1600, 1800, 300, "HF packet 300 Bd")):
        b, act = afsk_binary(a, fs, mark, space, baud)
        v, l = runs_of(b)
        sps = fs / baud
        v, l = merge_short(v, l, max(1, int(0.3 * sps)))
        u = np.clip(np.round(l / sps).astype(int), 1, 32)
        bits = "".join(str(x) * k for x, k in zip(v, u))
        frames = [f for f in hdlc_frames(nrzi_decode(bits)) if f[1]]
        if frames:
            lines = [ax25_parse(d) or d.hex() for d, _ in frames]
            res.append(Result("%s: AX.25 packet (%s)" % (label, nm), 0.98,
                              "%d frame(s) with valid CRC" % len(frames), text="\n".join(lines)))
    return res


ITA2_LTRS = "\x00E\nA SIU\rDRJNFCKTZLWHYPQOBG\x1bMXV\x1f"
ITA2_FIGS = "\x003\n- \x0787\r$4',!:(5\")2#6019?&\x1b./;\x1f"


def baudot(codes):
    out, figs = [], False
    for c in codes:
        if c == 0x1B:
            figs = True
        elif c == 0x1F:
            figs = False
        else:
            ch = (ITA2_FIGS if figs else ITA2_LTRS)[c]
            if ch not in "\x00":
                out.append(ch)
    return "".join(out)


def rtty_scan(a, fs, label):
    tt = two_tones(a, fs, 300, 3500, min_sep=100)
    if not tt or tt[2] < 0.5:
        return []
    f1, f2, share = tt
    shift = f2 - f1
    if not any(abs(shift - s_) / s_ < 0.15 for s_ in (170, 200, 425, 450, 850)):
        return []
    best = None
    for baud in (45.45, 50, 75, 100):
        sps = fs / baud
        for mark_hi in (True, False):
            fm, fsp = (f2, f1) if mark_hi else (f1, f2)
            b, act = afsk_binary(a, fs, fm, fsp, baud)
            data, valid = uart_decode(b, sps, 5, None, 1.5)
            if len(data) >= 5 and (best is None or valid > best[0]):
                best = (valid, data, baud, mark_hi)
    if not best or best[0] < 0.8:
        return []
    valid, data, baud, mh = best
    txt = baudot(data)
    letters = sum(c.isalpha() or c == " " for c in txt) / max(1, len(txt))
    words = len(re.findall(r"[A-Z]{2,}", txt))
    q = np.clip((letters - 0.6) / 0.3, 0, 1) * min(1, words / 4)
    if q < 0.2:
        return []
    return [Result("%s: RTTY (Baudot)" % label, (0.55 + 0.45 * valid) * q,
                   "%.2f Bd, tones %.0f/%.0f Hz (shift %.0f), %.0f%% valid frames" %
                   (baud, f1, f2, shift, 100 * valid), text=txt)]


def two_tones(a, fs, fmin=200, fmax=4000, min_sep=150):
    """Find the two dominant (possibly modulation-spread) tones of an FSK audio.
    Returns (f_low, f_high, share_of_band_energy) or None."""
    nfft = 8192 if fs > 16000 else 2048
    nseg = len(a) // nfft
    if nseg < 2:
        return None
    seg = a[:nseg * nfft].reshape(nseg, nfft)[:: max(1, nseg // 256)]
    P = np.mean(np.abs(np.fft.rfft(seg * np.hanning(nfft), axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    df = f[1] - f[0]
    Ps = movavg(P, max(3, int(30 / df)))
    sel = np.flatnonzero((f >= fmin) & (f <= fmax))
    i1 = sel[np.argmax(Ps[sel])]
    far = sel[np.abs(f[sel] - f[i1]) >= min_sep]
    if not len(far):
        return None
    i2 = far[np.argmax(Ps[far])]
    if Ps[i2] < 0.2 * Ps[i1]:
        return None
    fl, fh = sorted((f[i1], f[i2]))
    # refine with the instantaneous-frequency histogram (true tone values)
    z = analytic(fft_filter(a[: int(min(len(a), 30 * fs))], fs, max(50, fl - 300), fh + 300))
    fi = inst_freq(z, fs, max(1, int(0.0015 * fs)))
    lo_, hi_ = fl - 300, fh + 300
    h, e = np.histogram(fi, bins=int((hi_ - lo_) / 5), range=(lo_, hi_))
    hs = movavg(h.astype(float), 5)
    c = 0.5 * (e[1:] + e[:-1])
    j1 = int(np.argmax(hs))
    far2 = np.flatnonzero(np.abs(c - c[j1]) >= 0.6 * min_sep)
    if len(far2):
        j2 = far2[np.argmax(hs[far2])]
        if hs[j2] > 0.25 * hs[j1]:
            fl, fh = sorted((float(c[j1]), float(c[j2])))
    half = max(60.0, 0.4 * (fh - fl))
    band = P[sel].sum() + EPS
    share = (P[(np.abs(f - fl) < half)].sum() + P[(np.abs(f - fh) < half)].sum()) / band
    return float(fl), float(fh), float(share)


def afsk_generic(a, fs, out_prefix, label, flag_re=DEFAULT_FLAG_RE):
    """Any 2-tone audio FSK (Bell 103/202, minimodem, custom) -> bits -> text."""
    tt = two_tones(a, fs)
    if not tt or tt[2] < 0.5:
        return []
    f1, f2, _ = tt
    # chunked so hours of audio don't need gigabytes: bandpass -> analytic ->
    # instantaneous frequency -> slice, 60 s at a time with overlap
    a = np.asarray(a, np.float32)
    b = np.empty(len(a), np.int8)
    step, ov = int(60 * fs), int(0.05 * fs)
    sm = max(1, int(fs / (4 * (f2 - f1))))
    for i0 in range(0, len(a), step):
        lo, hi = max(0, i0 - ov), min(len(a), i0 + step + ov)
        z = analytic(fft_filter(a[lo:hi].astype(np.float64), fs, max(50, f1 - (f2 - f1)), f2 + (f2 - f1)))
        fr = inst_freq(z, fs, sm)
        b[i0:min(len(a), i0 + step)] = (fr[i0 - lo:i0 - lo + min(step, len(a) - i0)] > 0.5 * (f1 + f2))
    v, l = runs_of(b)
    T, err, vv, ll = robust_unit(v, l, max(2, fs / (f2 - f1)))
    if not T or err > 0.2:
        return []
    baud = fs / T
    res = []
    bits = runs_to_bits(vv, ll, T)
    # async (UART) at sample level is more reliable for minimodem-style data
    for idle_hi in (1, 0):
        for nb, par, st, tag in ((8, None, 1, "8N1"), (7, "E", 1, "7E1"), (7, None, 2, "7N2")):
            data, valid = uart_decode(b if idle_hi else 1 - b, T, nb, par, st)
            if len(data) >= 4 and valid > 0.8 and text_score(data) > 0.5:
                res.append(Result("%s: AFSK %.0f/%.0f Hz %.0f Bd, UART %s" % (label, f1, f2, baud, tag),
                                  0.5 + 0.5 * text_score(data),
                                  "%d chars, %.0f%% valid frames" % (len(data), 100 * valid),
                                  text=data.decode("ascii", "replace")))
    for r in analyze_bits(bits, out_prefix + "_afsk", "%s AFSK %.0f/%.0f Hz %.0f Bd" % (label, f1, f2, baud),
                          flag_re):
        res.append(r)
    return res


# PSK31 varicode (G3PLX), ASCII 0-127
VARICODE = {
    '\x00': '1010101011', '\x01': '1011011011', '\x02': '1011101101', '\x03': '1101110111',
    '\x04': '1011101011', '\x05': '1101011111', '\x06': '1011101111', '\x07': '1011111101',
    '\x08': '1011111111', '\t': '11101111', '\n': '11101', '\x0b': '1101101111', '\x0c': '1011011101',
    '\r': '11111', '\x0e': '1101110101', '\x0f': '1110101011', '\x10': '1011110111', '\x11': '1011110101',
    '\x12': '1110101101', '\x13': '1110101111', '\x14': '1101011011', '\x15': '1101101011',
    '\x16': '1101101101', '\x17': '1101010111', '\x18': '1101111011', '\x19': '1101111101',
    '\x1a': '1110110111', '\x1b': '1101010101', '\x1c': '1101011101', '\x1d': '1110111011',
    '\x1e': '1011111011', '\x1f': '1101111111', ' ': '1', '!': '111111111', '"': '101011111',
    '#': '111110101', '$': '111011011', '%': '1011010101', '&': '1010111011', "'": '101111111',
    '(': '11111011', ')': '11110111', '*': '101101111', '+': '111011111', ',': '1110101', '-': '110101',
    '.': '1010111', '/': '110101111', '0': '10110111', '1': '10111101', '2': '11101101', '3': '11111111',
    '4': '101110111', '5': '101011011', '6': '101101011', '7': '110101101', '8': '110101011',
    '9': '110110111', ':': '11110101', ';': '110111101', '<': '111101101', '=': '1010101', '>': '111010111',
    '?': '1010101111', '@': '1010111101', 'A': '1111101', 'B': '11101011', 'C': '10101101', 'D': '10110101',
    'E': '1110111', 'F': '11011011', 'G': '11111101', 'H': '101010101', 'I': '1111111', 'J': '111111101',
    'K': '101111101', 'L': '11010111', 'M': '10111011', 'N': '11011101', 'O': '10101011', 'P': '11010101',
    'Q': '111011101', 'R': '10101111', 'S': '1101111', 'T': '1101101', 'U': '101010111', 'V': '110110101',
    'W': '101011101', 'X': '101110101', 'Y': '101111011', 'Z': '1010101101', '[': '111110111',
    '\\': '111101111', ']': '111111011', '^': '1010111111', '_': '101101101', '`': '1011011111', 'a': '1011',
    'b': '1011111', 'c': '101111', 'd': '101101', 'e': '11', 'f': '111101', 'g': '1011011', 'h': '101011',
    'i': '1101', 'j': '111101011', 'k': '10111111', 'l': '11011', 'm': '111011', 'n': '1111', 'o': '111',
    'p': '111111', 'q': '110111111', 'r': '10101', 's': '10111', 't': '101', 'u': '110111', 'v': '1111011',
    'w': '1101011', 'x': '11011111', 'y': '1011101', 'z': '111010101', '{': '1010110111', '|': '110111011',
    '}': '1010110101', '~': '1011010111', '\x7f': '1110110101',
}
VARICODE_DEC = {v: k for k, v in VARICODE.items()}


def varicode_decode(bits, stats=False):
    """PSK31 varicode: characters are separated by two or more zeros.
    With stats=True also returns the fraction of tokens that are valid codes
    (real PSK31 ~1.0; noise decodes to many invalid tokens)."""
    out, bad = [], 0
    for tok in re.split("00+", bits):
        if not tok:
            continue
        if tok in VARICODE_DEC:
            out.append(VARICODE_DEC[tok])
        else:
            bad += 1
    txt = "".join(out)
    return (txt, len(out) / max(1, len(out) + bad)) if stats else txt


def psk31_decode(z, fs, baud=31.25):
    """BPSK31 / PSK31 from complex baseband `z` (signal near 0 Hz).

    Carrier from the squared signal (BPSK -> tone at twice the offset),
    symbol timing from the amplitude dips at phase reversals, then
    differential detection: a reversal is a 0 bit, no change a 1 bit;
    characters are varicode separated by '00'. Returns (text, quality)."""
    z = np.asarray(z, np.complex128)
    fs_d = 16 * baud * 4                                   # 2000 Hz: 64 samples/symbol
    if fs > fs_d * 1.5:
        z = resample(_lp_complex(z, fs, 4 * baud * 2), fs, fs_d)
        fs = fs_d
    if len(z) < 40 * fs / baud:
        return "", 0.0
    z = z / (np.std(z) + EPS)
    n = 1 << int(np.ceil(np.log2(len(z))))
    S = np.abs(np.fft.fft(z ** 2, n))
    f = np.fft.fftfreq(n, 1 / fs)
    sel = np.abs(f) < min(fs / 2.2, 600)
    f2 = f[sel][np.argmax(S[sel])]
    t = np.arange(len(z)) / fs
    z = z * np.exp(-1j * np.pi * f2 * t)                   # remove carrier offset (f2 / 2)
    z = _lp_complex(z, fs, 1.5 * baud)
    sps = fs / baud
    best = None
    for off in np.linspace(0, sps, 16, endpoint=False):
        k = (off + sps * np.arange(int((len(z) - off) / sps))).astype(int)
        sm = z[k]
        d = sm[1:] * np.conj(sm[:-1])
        q = np.mean(np.abs(d.real)) / (np.mean(np.abs(d)) + EPS)
        if best is None or q > best[0]:
            best = (q, d)
    q, d = best
    bits = "".join("1" if v > 0 else "0" for v in d.real)
    text, valid = varicode_decode(bits, stats=True)
    # quality: clean +-180/0 degree phase steps AND almost every token a valid code
    return text, float(q * valid)


def psk31_scan_audio(a, fs, max_tones=3):
    """Look for narrow PSK31 carriers in audio (e.g. SSB-received) and decode."""
    res = []
    for f0, rel in audio_peaks(a, fs, 200, min(fs / 2 - 200, 3500), n=max_tones, min_sep=100):
        if rel < 0.02:
            continue
        t = np.arange(len(a)) / fs
        z = _lp_complex(np.asarray(a, float) * np.exp(-2j * np.pi * f0 * t), fs, 120)
        txt, q = psk31_decode(z, fs)
        if len(txt) >= 6 and q > 0.95 and text_score(txt.encode("latin-1", "replace")) > 0.4:
            res.append((f0, txt, q))
    return res


# =============================================================================
#  RDS (from FM multiplex)
# =============================================================================

_RDS_POLY = 0x5B9
_RDS_OFFSETS = {0x0FC: "A", 0x198: "B", 0x168: "C", 0x350: "C'", 0x1B4: "D"}


def _rds_syndrome(block26):
    reg = block26
    for i in range(25, 9, -1):
        if reg & (1 << i):
            reg ^= _RDS_POLY << (i - 10)
    return reg & 0x3FF


def rds_decode(mpx, fs):
    """Decode RDS PI/PS/RadioText from FM baseband (MPX) sampled at fs >= 120 kHz.
    Tried at 228 kHz (exactly 12 x 19 kHz, 16 samples per RDS bit after
    decimation) and at the original rate; the first that decodes wins."""
    if fs < 120e3:
        return None
    rates = [228000.0] if abs(fs - 228000.0) > 1 else []
    for fs_try in rates + [fs]:
        m = resample(np.asarray(mpx, np.float64), fs, fs_try) if fs_try != fs else mpx
        out = _rds_decode_at(m, fs_try)
        if out:
            return out
    return None


def _rds_decode_at(mpx, fs):
    t = np.arange(len(mpx)) / fs
    bb = mpx * np.exp(-2j * np.pi * 57000 * t)
    bb = _lp_complex(bb, fs, 2400)
    dec = int(fs // 19000)
    bb = bb[::dec]
    fsd = fs / dec
    if np.mean(np.abs(bb) ** 2) < 1e-12:
        return None
    # residual carrier/phase via squaring (BPSK)
    sq = bb ** 2
    n = len(sq)
    S = np.abs(np.fft.fft(sq * np.hanning(n)))
    fq = np.fft.fftfreq(n, 1 / fsd)
    sel = np.abs(fq) < 50
    fo = fq[sel][np.argmax(S[sel])] / 2
    bb = bb * np.exp(-2j * np.pi * fo * np.arange(n) / fsd)
    ph = 0.5 * np.angle(np.mean(bb[: n] ** 2))
    r = np.real(bb * np.exp(-1j * ph))
    sps = fsd / 1187.5
    best = None
    for off in np.linspace(0, sps, 24, endpoint=False):
        nb = int((len(r) - off) / sps) - 1
        k = off + np.arange(nb) * sps
        h1 = np.array([r[int(a):int(a + sps / 2)].sum() for a in k[:400]])
        h2 = np.array([r[int(a + sps / 2):int(a + sps)].sum() for a in k[:400]])
        e = np.mean(np.abs(h1 - h2))
        if best is None or e > best[0]:
            best = (e, off)
    off = best[1]
    nb = int((len(r) - off) / sps) - 1
    cs = np.concatenate(([0], np.cumsum(r)))
    k = off + np.arange(nb) * sps
    a0, am, a1 = k.astype(int), (k + sps / 2).astype(int), (k + sps).astype(int)
    sym = ((cs[am] - cs[a0]) - (cs[a1] - cs[am])) > 0
    bits = (sym[1:] ^ sym[:-1]).astype(int)       # differential decoding
    for inv in (0, 1):
        bb_ = bits ^ inv
        out = _rds_groups(bb_)
        if out and out["groups"] > 2:
            return out
    return None


def _rds_groups(bits):
    n = len(bits)
    val = 0
    blocks = []
    synced_at = None
    for i in range(n):
        val = ((val << 1) | int(bits[i])) & ((1 << 26) - 1)
        if i >= 25:
            s = _rds_syndrome(val)
            name = _RDS_OFFSETS.get(s)
            if name == "A" and synced_at is None:
                synced_at = i
            if synced_at is not None and (i - synced_at) % 26 == 0:
                blocks.append((name, val >> 10))
    groups, ps, rt, pi = 0, [" "] * 8, [" "] * 64, None
    for j in range(len(blocks) - 3):
        names = [b[0] for b in blocks[j:j + 4]]
        if names[0] == "A" and names[1] == "B" and names[2] in ("C", "C'") and names[3] == "D":
            A, B, C, D = [b[1] for b in blocks[j:j + 4]]
            groups += 1
            pi = A
            gt, ver = B >> 12, (B >> 11) & 1
            if gt == 0:
                seg = B & 3
                ps[seg * 2] = chr(D >> 8)
                ps[seg * 2 + 1] = chr(D & 0xFF)
            elif gt == 2 and ver == 0:
                seg = B & 0xF
                for q, ch in enumerate((C >> 8, C & 0xFF, D >> 8, D & 0xFF)):
                    rt[seg * 4 + q] = chr(ch)
    if not groups:
        return None
    return dict(groups=groups, pi="%04X" % pi if pi is not None else None,
                ps="".join(ps).strip(), radiotext="".join(rt).rstrip().replace("\r", ""))


# =============================================================================
#  Speech-to-text and spoken-flag reconstruction
# =============================================================================

SPOKEN_SYMBOLS = [
    (r"(open|opening|left)( curly)? (brace|bracket)|curly (brace|bracket) open|open curly", "{"),
    (r"(close|closing|right)( curly)? (brace|bracket)|curly (brace|bracket) close|close curly", "}"),
    (r"under ?score|under ?scored", "_"), (r"dash|hyphen|minus", "-"), (r"dot|period|full stop", "."),
    (r"at sign|at symbol", "@"), (r"exclamation (mark|point)", "!"), (r"question mark", "?"),
    (r"colon", ":"), (r"slash", "/"), (r"hash|pound sign", "#"), (r"dollar sign", "$"),
]
NUMBER_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}
FLAG_PREFIXES = ["DUCTF", "CTF", "FLAG", "HTB", "THM", "PICOCTF", "CYBER", "KEY"]


def _sphinx_letters(prefix):
    if prefix.upper() == "FLAG":
        return "flag | ( f. l. a. g. )"
    return " ".join(c.lower() + "." for c in prefix)


def transcribe(wav_path, prefixes=FLAG_PREFIXES):
    """Speech-to-text with Whisper if installed, else offline pocketsphinx.
    Returns dict(engine, text, words=[(word, t0, t1)], prefix_guess) or None."""
    try:
        import whisper   # pip install openai-whisper (needs model download)
        model = whisper.load_model("base")
        out = model.transcribe(wav_path)
        return dict(engine="whisper", text=out.get("text", "").strip(), words=[], prefix_guess=None)
    except Exception:
        pass
    try:
        from pocketsphinx import Decoder   # pip install pocketsphinx (model bundled)
    except ImportError:
        return None
    w = wave.open(wav_path)
    fs = w.getframerate()
    a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
    n = int(len(a) * 16000 / fs)
    a16 = np.interp(np.arange(n) * fs / 16000, np.arange(len(a)), a)
    a16 = (a16 / (np.max(np.abs(a16)) + EPS) * 20000).astype("<i2")
    d = Decoder(samprate=16000, loglevel="FATAL")
    d.start_utt()
    d.process_raw(a16.tobytes(), full_utt=True)
    d.end_utt()
    if not d.hyp():
        return dict(engine="pocketsphinx", text="", words=[], prefix_guess=None)
    words = [(sg.word, sg.start_frame / 100, sg.end_frame / 100) for sg in d.seg()
             if not sg.word.startswith("<") and sg.word != "[NOISE]"]
    res = dict(engine="pocketsphinx", text=d.hyp().hypstr, words=words, prefix_guess=None)
    # Re-score the stretch between "flag is" and "{": spelled prefixes are
    # where free recognition fails, but known CTF prefixes are few.
    names = [w_[0] for w_ in words]
    try:
        i_is = max(i for i, w_ in enumerate(names) if w_ in ("is", "flag", "colon"))
        i_br = min(i for i, w_ in enumerate(names) if w_ in ("opening", "open", "left", "curly") and i > i_is)
    except ValueError:
        return res
    if i_br > i_is + 1:
        t0, t1 = words[i_is][2], words[i_br][1]
        seg = a16[int(max(0, t0 - 0.05) * 16000):int((t1 + 0.05) * 16000)]
        alts = {p_: _sphinx_letters(p_) for p_ in prefixes}
        g = "#JSGF V1.0;\ngrammar pre;\npublic <s> = %s ;\n" % " | ".join("( %s )" % v for v in alts.values())
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".gram", delete=False) as fh:
            fh.write(g)
        try:
            d2 = Decoder(samprate=16000, jsgf=fh.name, loglevel="FATAL")
            d2.start_utt()
            d2.process_raw(seg.tobytes(), full_utt=True)
            d2.end_utt()
            if d2.hyp():
                hyp = d2.hyp().hypstr.replace(".", "").replace(" ", "").upper()
                res["prefix_guess"] = next((p_ for p_ in prefixes if p_.upper() == hyp), hyp)
        except Exception:
            pass
        res["prefix_span"] = (i_is + 1, i_br)
    return res


NATO = {"alfa": "a", "alpha": "a", "bravo": "b", "charlie": "c", "delta": "d", "echo": "e", "foxtrot": "f",
        "golf": "g", "hotel": "h", "india": "i", "juliet": "j", "kilo": "k", "lima": "l", "mike": "m",
        "november": "n", "oscar": "o", "papa": "p", "quebec": "q", "romeo": "r", "sierra": "s", "tango": "t",
        "uniform": "u", "victor": "v", "whiskey": "w", "whisky": "w", "x-ray": "x", "yankee": "y", "zulu": "z",
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "niner": "9", "underscore": "_", "dash": "-"}


NATO_INV = {v: k for k, v in NATO.items() if k not in ("alfa", "whisky", "niner")}


def _wav16k(wav_path):
    w = wave.open(wav_path)
    fs, ch = w.getframerate(), w.getnchannels()
    a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
    if ch > 1:
        a = a.reshape(-1, ch)[:, 0]
    n = int(len(a) * 16000 / fs)
    a = np.interp(np.arange(n) * fs / 16000, np.arange(len(a)), a)
    return (a / (np.percentile(np.abs(a), 99.9) + EPS) * 16000).clip(-32767, 32767).astype("<i2")


_FREE_PASS = {}


def phonetic_flag(wav_path, max_s=60.0, digits=True, decoder_kw=None, margin_scale=1.0):
    """Recover a flag that is read out in the NATO phonetic alphabet
    ("... the flag is: november november sierra x-ray ...").

    Pass 1: free recognition finds "flag [is]" and where the phrase ends
    (the next "this is" of a looping message, or a long pause).
    Pass 2: the stretch after it is decoded with a grammar that only allows
    phonetic letters and digits, which is far more reliable than free
    recognition of isolated words. Returns dict(letters, words, flag, text) or None."""
    try:
        from pocketsphinx import Decoder
    except ImportError:
        return None
    import tempfile
    a16 = _wav16k(wav_path)[: int(max_s * 16000)]
    key = (os.path.abspath(wav_path), os.path.getmtime(wav_path), max_s)
    if key not in _FREE_PASS:
        d = Decoder(samprate=16000, loglevel="FATAL")
        d.start_utt()
        d.process_raw(a16.tobytes(), full_utt=True)
        d.end_utt()
        segs = [(sg.word.split("(")[0], sg.start_frame / 100, sg.end_frame / 100) for sg in d.seg()] \
            if d.hyp() else []
        _FREE_PASS[key] = segs
    segs = _FREE_PASS[key]
    if not segs:
        return None
    words = [s_ for s_ in segs if not s_[0].startswith("<") and s_[0] not in ("[NOISE]", "<sil>")]
    text = " ".join(w_[0] for w_ in words)
    idx = [i for i, w_ in enumerate(words) if w_[0] in ("flag", "flags", "flagged")]
    margin = 0.6                    # the grammar's optional "flag is" absorbs the overlap
    starts = []
    for i in idx:
        j = i + 1 if i + 1 < len(words) and words[i + 1][0] in ("is", "its", "it's", "as") else i
        starts.append(words[j][2])
    if not starts:
        # fallback anchors when "the flag is" itself was misheard: the end of
        # "number <n>" (whatever <n> was heard as), else ~1 s after "challenge"
        margin = 0.0
        starts = [words[i + 1][2] for i in range(len(words) - 1) if words[i][0] == "number"]
        if not starts:
            starts = [words[i][2] + 1.0 for i in range(len(words)) if words[i][0] == "challenge"]
    if not starts:
        return None
    best = None
    for t0 in sorted(set(starts)):
        j = max([k for k in range(len(words)) if words[k][2] <= t0 + 1e-6], default=0)
        t1 = None
        for k in range(j + 1, len(words) - 1):
            if words[k][0] == "this" and words[k + 1][0] in ("is", "this"):
                t1 = words[k][1]
                break
            if words[k + 1][1] - words[k][2] > 1.5:          # long pause ends the flag
                t1 = words[k][2]
                break
        if t1 is None:
            t1 = words[-1][2] if words[-1][2] > t0 + 1 else t0 + 15
        if t1 - t0 > 1.0 and (best is None or t1 - t0 > best[1] - best[0]):
            best = (t0, t1)
    if not best:
        return None
    t0, t1 = best
    seg = a16[int(max(0, t0 - margin * margin_scale) * 16000): int((t1 + 0.3) * 16000)]
    alts = sorted(w_ for w_ in set(NATO) - {"whisky", "alfa", "niner"} if digits or NATO[w_].isalpha())
    g = ("#JSGF V1.0;\ngrammar nato;\npublic <s> = [<pre>] <w>+ ;\n"
         "<pre> = [the] (flag | flags) [is] | is | the flag ;\n<w> = %s ;\n" % " | ".join(alts))
    with tempfile.NamedTemporaryFile("w", suffix=".gram", delete=False) as fh:
        fh.write(g)
    try:
        d2 = Decoder(samprate=16000, jsgf=fh.name, loglevel="FATAL", **(decoder_kw or {}))
        d2.start_utt()
        d2.process_raw(seg.tobytes(), full_utt=True)
        d2.end_utt()
        # every phonetic word lasts >= ~0.35 s; shorter hits are fragments of
        # a neighbouring word (e.g. the "m" of "uniform" read as "mike")
        hyp = [sg.word.split("(")[0] for sg in d2.seg()
               if (sg.end_frame - sg.start_frame) >= 30] if d2.hyp() else []
    except Exception:
        hyp = []
    finally:
        os.unlink(fh.name)
    hyp = [w_ for w_ in hyp if w_ in NATO]
    letters = "".join(NATO[w_] for w_ in hyp)
    if len(letters) < 4:
        return None
    return dict(letters=letters, words=hyp, flag="flag{%s}" % letters, text=text)


def _edit_align(a, b):
    """Levenshtein alignment of b onto a: list of (a_index or None, b_char or None)."""
    n, m = len(a), len(b)
    D_ = np.zeros((n + 1, m + 1), int)
    D_[:, 0] = np.arange(n + 1)
    D_[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D_[i, j] = min(D_[i - 1, j] + 1, D_[i, j - 1] + 1, D_[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and D_[i, j] == D_[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            out.append((i - 1, b[j - 1]))
            i, j = i - 1, j - 1
        elif i and D_[i, j] == D_[i - 1, j] + 1:
            out.append((i - 1, None))
            i -= 1
        else:
            out.append((None, b[j - 1]))
            j -= 1
    return out[::-1]


def consensus(cands):
    """ROVER-style vote over several recognitions of the same letters: align
    each candidate to the medoid, keep a character when most agree."""
    cands = [c for c in cands if c]
    if not cands:
        return ""
    dist = lambda x, y: len([1 for k, ch in _edit_align(x, y) if k is None or ch is None or x[k] != ch])
    med = min(cands, key=lambda x: sum(dist(x, y) for y in cands))
    votes = [dict() for _ in med]
    ins = {}
    for c in cands:
        last = -1
        for k, ch in _edit_align(med, c):
            if k is None:
                ins.setdefault((last, ch), 0)
                ins[(last, ch)] += 1
            else:
                votes[k][ch] = votes[k].get(ch, 0) + 1
                last = k
    half = len(cands) / 2.0
    out = []
    for k in range(-1, len(med)):
        if k >= 0:
            ch, cnt = max(votes[k].items(), key=lambda t: (t[0] is not None, t[1]))
            best = max(votes[k].items(), key=lambda t: t[1])
            if best[0] is not None and best[1] > half - 1e-9:
                out.append(best[0])
            elif best[0] is None and best[1] > half:
                pass
            elif ch is not None:
                out.append(ch)
        for (kk, ch), cnt in ins.items():
            if kk == k and cnt > half:
                out.append(ch)
    return "".join(out)


def consensus_detail(cands, best):
    """`best` with the letters the recogniser variants disagreed on shown as
    [chosen|alternative], so a human knows which ones to check by ear."""
    cands = [c for c in cands if c]
    if len(cands) < 2:
        return best
    alts = [dict() for _ in best]
    for c in cands:
        for k, ch in _edit_align(best, c):
            if k is not None and ch is not None:
                alts[k][ch] = alts[k].get(ch, 0) + 1
    out = []
    for k, ch in enumerate(best):
        tot = sum(alts[k].values()) or 1
        others = [o for o, n in sorted(alts[k].items(), key=lambda t: -t[1]) if o != ch and n / tot >= 0.2]
        out.append("[%s|%s]" % (ch, "|".join(others)) if others else ch)
    return "".join(out)


def phonetic_flag_robust(wav_path, max_s=60.0, quick=False):
    """phonetic_flag over several decoder settings and segment margins,
    combined by per-character vote. Whisper, when installed, is used first."""
    t = _whisper_text(wav_path)
    if t:
        letters = nato_from_text(t)
        if letters and len(letters) >= 4:
            return dict(letters=letters, flag="flag{%s}" % letters, text=t, engine="whisper", candidates=[letters])
    # pocketsphinx flips single letters (delta/golf...) on tiny audio
    # differences, so vote over decoder settings AND slightly different
    # versions of the audio: as given, low-passed, +-4 % speed (sox)
    import shutil
    import subprocess
    import tempfile
    cands, text = [], ""
    settings = [(None, 1.0), (1e-4, 1.0)] if quick else [(None, 1.0), (1e-4, 1.0), (None, 0.0)]
    audios, tmp = [wav_path], []
    if not quick and shutil.which("sox"):
        for fx in (["sinc", "-3800"], ["speed", "0.96"], ["speed", "1.04"]):
            fd, pth = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            if subprocess.run(["sox", wav_path, pth] + fx, capture_output=True).returncode == 0:
                audios.append(pth)
            tmp.append(pth)
    try:
        for au in audios:
            for wip, ms in settings:
                r = phonetic_flag(au, max_s * (1.05 if au != wav_path else 1.0), digits=False,
                                  decoder_kw={"wip": wip} if wip else None, margin_scale=ms)
                if r:
                    cands.append(r["letters"])
                    text = text or r["text"]
    finally:
        for pth in tmp:
            if os.path.exists(pth):
                os.unlink(pth)
    if not cands:
        return None
    letters = consensus(cands)
    return dict(letters=letters, flag="flag{%s}" % letters, text=text, engine="pocketsphinx",
                candidates=sorted(set(cands)), uncertain=consensus_detail(cands, letters))


_WHISPER = {}


def _whisper_text(wav_path):
    try:
        import whisper
    except Exception:
        return None
    try:
        if "m" not in _WHISPER:
            _WHISPER["m"] = whisper.load_model(os.environ.get("SDRFLAG_WHISPER_MODEL", "base"))
        return _WHISPER["m"].transcribe(wav_path).get("text", "")
    except Exception:
        return None


def nato_from_text(text):
    """Letters spelled with the phonetic alphabet after "flag is" in free text
    (fuzzy-matched, so "x ray", "juliett", "alfa" still count)."""
    import difflib
    t = re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("x-ray", "xray").replace("x ray", "xray"))
    w = t.split()
    keys = list(NATO) + ["xray", "juliett"]
    m = None
    for i in range(len(w) - 1):
        if w[i].startswith("flag"):
            m = i + (2 if w[i + 1] in ("is", "its") else 1)
    if m is None:
        return None
    out = []
    for x in w[m:]:
        if x in ("this", "repeat", "again", "end", "that"):
            break
        hit = difflib.get_close_matches(x, keys, 1, 0.75)
        if hit:
            k = {"xray": "x-ray", "juliett": "juliet"}.get(hit[0], hit[0])
            out.append(NATO[k])
        elif out and len(x) > 2:
            break
    return "".join(out)


def spoken_to_flag(tr):
    """Rebuild a flag from a transcript like 'the flag is d u c t f opening
    curly brace shifting underscore your ... closing curly brace'."""
    if not tr or not tr.get("text"):
        return None
    words = tr["text"].lower().split()
    if tr.get("prefix_guess") and tr.get("prefix_span"):
        a, b = tr["prefix_span"]
        words = words[:a] + ["<PREFIX>"] + words[b:]
    t = " ".join(words)
    for pat, sym in SPOKEN_SYMBOLS:
        t = re.sub(r"\b(%s)\b" % pat, " %s " % sym, t)
    if "{" not in t:
        return None
    pre, body = t.split("{", 1)
    if "}" in body:
        body = body.split("}", 1)[0]
    else:   # closing brace mis-heard: keep words up to the last symbol-joined word
        toks = body.split()
        keep = len(toks)
        for i in range(len(toks) - 1, 0, -1):
            if toks[i - 1] in "_-." or toks[i] in "_-.":
                keep = i + 1
                break
        body = " ".join(toks[:keep])
    pw = pre.split()
    if "<prefix>" in pw or "<PREFIX>" in pw:
        prefix = tr["prefix_guess"]
    else:
        tail = []
        for w_ in reversed(pw):
            if w_ in ("is", "flag", "the", "colon", "reads", "says"):
                break
            tail.insert(0, w_)
        prefix = "".join(x.rstrip(".") for x in tail).upper() or "flag"
    out = []
    for w_ in body.split():
        out.append(NUMBER_WORDS.get(w_, w_.rstrip(".")))
    joined = ""
    for w_ in out:
        if joined and w_ not in "_-.{}" and joined[-1] not in "_-." and \
                not (w_.isdigit() and joined[-1].isdigit()):
            joined += "_"          # spoken flags are usually word_word
        joined += w_
    return "%s{%s}" % (prefix, joined)


# =============================================================================
#  M17 identification (decoding is delegated to m17-demod)
# =============================================================================

M17_SYNC = {"LSF (link setup)": 0x55F7, "STREAM (voice/data)": 0xFF5D, "PACKET (SMS/data)": 0x75FF,
            "BERT": 0xDF55, "EOT": 0x555D}
_M17_DIBIT = {0b01: 3, 0b00: 1, 0b10: -1, 0b11: -3}


def _m17_symbols(word):
    return np.array([_M17_DIBIT[(word >> (14 - 2 * i)) & 3] for i in range(8)], float)


# ---- M17 voice/data decoder (no external demodulator needed) ---------------
# Constants from the M17 specification (as implemented by m17-cxx-demod):
# 368-bit frame payload = scrambled with a 46-byte sequence, interleaved with
# the quadratic polynomial P(i) = (45 i + 92 i^2) mod 368, rate-1/2 K=5
# convolutional code (G1 = 1+D^3+D^4, G2 = 1+D+D^2+D^4) punctured with
# P1 (LSF, 61-entry) or P2 (stream, 11 of 12 kept).

M17_SCRAMBLE = bytes([0xd6, 0xb5, 0xe2, 0x30, 0x82, 0xFF, 0x84, 0x62, 0xba, 0x4e, 0x96, 0x90, 0xd8, 0x98,
                      0xdd, 0x5d, 0x0c, 0xc8, 0x52, 0x43, 0x91, 0x1d, 0xf8, 0x6e, 0x68, 0x2F, 0x35, 0xda,
                      0x14, 0xea, 0xcd, 0x76, 0x19, 0x8d, 0xd5, 0x80, 0xd1, 0x33, 0x87, 0x13, 0x57, 0x18,
                      0x2d, 0x29, 0x78, 0xc3])
_M17_DC = np.unpackbits(np.frombuffer(M17_SCRAMBLE, np.uint8))
_M17_IDX = (45 * np.arange(368) + 92 * np.arange(368) ** 2) % 368
M17_P1 = np.array([0 if (i >= 2 and (i - 2) % 4 == 0) else 1 for i in range(61)], np.int8)
M17_P2 = np.array([1] * 11 + [0], np.int8)
M17_P3 = np.array([1] * 7 + [0], np.int8)
M17_CALLSIGN_CHARS = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/."


def _viterbi_k5(llr):
    """Soft Viterbi for the M17 K=5 rate-1/2 code, vectorised over frames.
    llr: (frames, 2*T), >0 means bit 0, 0 = punctured. Returns (frames, T) bits."""
    F, n2 = llr.shape
    T = n2 // 2
    par = lambda v: bin(v).count("1") & 1
    ns = np.arange(16)
    preds = np.stack([ns >> 1, (ns >> 1) | 8], axis=1)              # (16, 2)
    sgn = np.zeros((16, 2, 2))
    for st in range(16):
        u = st & 1
        for k in range(2):
            reg = ((preds[st, k] << 1) | u) & 0x1F
            sgn[st, k, 0] = 1 - 2 * par(reg & 0x19)
            sgn[st, k, 1] = 1 - 2 * par(reg & 0x17)
    m = np.full((F, 16), -1e9)
    m[:, 0] = 0.0
    dec = np.zeros((T, F, 16), np.uint8)
    for t in range(T):
        a, b = llr[:, 2 * t][:, None, None], llr[:, 2 * t + 1][:, None, None]
        bm = a * sgn[None, :, :, 0] + b * sgn[None, :, :, 1]         # (F, 16, 2)
        cand = m[:, preds] + bm
        dec[t] = np.argmax(cand, axis=2)
        m = np.max(cand, axis=2)
    st = np.zeros(F, int)                                           # flushed to state 0
    out = np.zeros((F, T), np.uint8)
    rows = np.arange(F)
    for t in range(T - 1, -1, -1):
        out[:, t] = st & 1
        st = preds[st, dec[t, rows, st]]
    return out


def _m17_payload_llr(sym):
    """184 soft symbols (+-1/+-3 scale) -> 368 de-scrambled, de-interleaved LLRs."""
    sym = np.asarray(sym, float)
    llr = np.empty(sym.shape[:-1] + (368,))
    llr[..., 0::2] = sym                       # MSB: sign (+ -> 0)
    llr[..., 1::2] = 2.0 - np.abs(sym)         # LSB: inner (|v|=1 -> 0) vs outer (|v|=3 -> 1)
    llr = llr * (1.0 - 2.0 * _M17_DC.astype(float))   # de-scramble (uint8 would wrap)
    return llr[..., _M17_IDX]                  # de-interleave: tx_in[i] = rx[P(i)]


def _depuncture(llr, pattern, n_out):
    out = np.zeros(llr.shape[:-1] + (n_out,))
    keep = np.resize(pattern, n_out).astype(bool)
    out[..., keep] = llr[..., : keep.sum()]
    return out


def m17_crc(data, poly=0x5935, init=0xFFFF):
    """CRC-16 used by M17 (poly 0x5935, init 0xFFFF, MSB first)."""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def m17_callsign(b6):
    v = int.from_bytes(bytes(b6), "big")
    if v == 0xFFFFFFFFFFFF:
        return "BROADCAST"
    s_ = ""
    while v:
        s_ += M17_CALLSIGN_CHARS[v % 40] if v % 40 < 40 else "?"
        v //= 40
    return s_


def m17_frames(d, fs=48000.0):
    """Frame starts by correlating the (scaled) discriminator output with
    the sync words, then per-frame soft symbols. d is frequency at 48 kHz
    scaled so symbols sit near +-1/+-3. Returns list of (kind, t_s, symbols[184])."""
    sps = int(round(fs / 4800))
    n = len(d)
    hits = []
    for kind, word in (("LSF", M17_SYNC["LSF (link setup)"]), ("STREAM", M17_SYNC["STREAM (voice/data)"]),
                       ("PACKET", M17_SYNC["PACKET (SMS/data)"])):
        syms = np.array([_M17_DIBIT[(word >> (14 - 2 * k)) & 3] for k in range(8)])
        h = np.zeros(8 * sps)
        h[::sps] = syms
        L = 1 << int(np.ceil(np.log2(n + len(h))))
        c = np.fft.irfft(np.fft.rfft(d, L) * np.conj(np.fft.rfft(h, L)), L)[:n]
        thr = 0.6 * 3 * np.sum(np.abs(syms))
        idx = np.flatnonzero(c > thr)
        if not len(idx):
            continue
        # local maxima, one per cluster
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > sps) + 1)
        for g in groups:
            j = g[np.argmax(c[g])]
            k = j + sps * np.arange(192)
            if k[-1] >= n:
                continue
            v = d[k]
            hard = np.where(v[:8] > 2, 3, np.where(v[:8] > 0, 1, np.where(v[:8] > -2, -1, -3)))
            if np.array_equal(hard, syms):
                hits.append((j, c[j], kind, v[8:]))
    hits.sort(key=lambda h_: h_[0])
    out = []
    for j, cj, kind, v in hits:                 # a frame is 1920 samples: keep the best per frame
        if out and j - out[-1][0] < 150 * sps:
            if cj > out[-1][1]:
                out[-1] = (j, cj, kind, v)
            continue
        out.append((j, cj, kind, v))
    return [(kind, j / fs, v) for j, cj, kind, v in out]


def m17_decode(ch, fs, out_prefix=None):
    """Decode M17 from a complex channel: LSF (callsigns, type) and voice
    stream frames -> Codec2 3200 bitstream -> c2dec -> 8 kHz WAV.
    Returns dict(lsf=[...], frames, voice_wav, c2_path, bad_frames) or None."""
    import shutil
    import subprocess
    z = resample(np.asarray(ch, np.complex64), fs, 48000.0)
    env = movavg(np.abs(z), 48)
    p5, p95 = np.percentile(env, [5, 95])
    on = env > 6 * p5 if p95 > 6 * p5 else np.ones(len(env), bool)     # bursty: active samples only
    d = inst_freq(z, 48000.0)
    d = movavg(np.where(on, d - np.median(d[on]), 0.0), 5)
    outer = np.percentile(np.abs(d[on]), 90)
    d = d * 3.0 / (outer + EPS)
    frames = m17_frames(d)
    if not frames:
        return None
    lsf = []
    L = [f for f in frames if f[0] == "LSF"]
    if L:
        llr = _depuncture(_m17_payload_llr(np.array([f[2] for f in L])), M17_P1, 488)
        bits = _viterbi_k5(llr)[:, :240]
        for b in bits:
            by = np.packbits(b)
            if m17_crc(bytes(by[:28])) != int.from_bytes(bytes(by[28:30]), "big"):
                continue                       # false sync / corrupted: the LSF carries a CRC
            lsf.append(dict(dst=m17_callsign(by[0:6]), src=m17_callsign(by[6:12]),
                            type=int.from_bytes(bytes(by[12:14]), "big"), meta=bytes(by[14:28]).hex()))
    S = [f for f in frames if f[0] == "STREAM"]
    voice = bytearray()
    nums = []
    if S:
        llr = _m17_payload_llr(np.array([f[2] for f in S]))[:, 96:]
        llr = _depuncture(llr, M17_P2, 296)
        bits = _viterbi_k5(llr)[:, :144]
        for b in bits:
            by = np.packbits(b)
            nums.append(int.from_bytes(bytes(by[:2]), "big") & 0x7FFF)
            voice += bytes(by[2:18])
    seq_ok = float(np.mean(np.diff(nums) % 0x8000 == 1)) if len(nums) > 2 else 0.0
    # packet mode (SMS, data): 25 data bytes + EOF flag + 5-bit counter per frame
    Pk = [f for f in frames if f[0] == "PACKET"]
    packets, cur = [], bytearray()
    if Pk:
        llr = _depuncture(_m17_payload_llr(np.array([f[2] for f in Pk])), M17_P3, 420)
        bits = _viterbi_k5(llr)[:, :206]
        for b in bits:
            by = np.packbits(b[:200]).tobytes()
            eof, cnt = int(b[200]), int(np.packbits(np.r_[b[201:206], [0, 0, 0]])[0] >> 3)
            if eof:
                cur += by[: min(cnt, 25)]
                packets.append(bytes(cur))
                cur = bytearray()
            else:
                cur += by
        if cur:
            packets.append(bytes(cur))
    sms = []
    for pk in packets:
        body = pk[:-2] if len(pk) > 3 else pk                  # strip CRC
        kind = {0x05: "SMS", 0x00: "RAW", 0x01: "AX.25", 0x02: "APRS", 0x03: "6LoWPAN",
                0x04: "IPv4", 0x06: "Winlink"}.get(body[0] if body else -1, "type 0x%02x" % (body[0] if body else 0))
        sms.append((kind, body[1:].decode("utf-8", "replace").rstrip("\x00")))
    res = dict(lsf=lsf, stream_frames=len(S), lsf_frames=len(L), frame_numbers_in_sequence=seq_ok,
               voice_wav=None, c2_path=None, packets=sms, packet_frames=len(Pk))
    if out_prefix and voice:
        c2 = out_prefix + "_codec2_3200.bin"
        open(c2, "wb").write(bytes(voice))
        res["c2_path"] = c2
        if shutil.which("c2dec"):
            raw = out_prefix + "_voice8k.raw"
            subprocess.run(["c2dec", "3200", c2, raw], capture_output=True, timeout=120)
            if os.path.exists(raw):
                a = np.fromfile(raw, "<i2").astype(float)
                wav = out_prefix + "_voice.wav"
                write_wav(wav, a, 8000)
                res["voice_wav"] = wav
                os.unlink(raw)
    return res


def m17_detect(ch, fs):
    """Identify M17 in a complex channel (centred, any sample rate >= 24 kHz).

    M17: 4-FSK, 4800 symbols/s, symbols +-1/+-3 at +-800/+-2400 Hz, dibits
    01/00/10/11 -> +3/+1/-1/-3, and every 40 ms frame (192 symbols) starts with
    a 16-bit sync word naming the frame type. Like a receiver, this recovers
    symbol timing, slices hard decisions and looks for EXACT sync words that
    recur exactly 192 symbols apart. Returns dict or None."""
    sps = 10
    z = resample(np.asarray(ch, np.complex64), fs, 48000.0)
    env = movavg(np.abs(z), 48)
    # gate on the noise floor, not the peak: transmissions can differ in
    # level by tens of dB (strong preambles, weaker voice/data)
    p5, p95 = np.percentile(env, [5, 95])
    on = env > 6 * p5 if p95 > 6 * p5 else np.ones(len(env), bool)    # continuous: always on
    if on.mean() < 0.01:
        return None
    d = inst_freq(z, 48000.0)
    d = d - np.median(d[on])
    pk = np.percentile(np.abs(d[on]), 98)
    if pk < 1500 or pk > 4500:            # outer symbols at +-2.4 kHz
        return None
    d = movavg(np.where(on, d, 0.0), 5)
    outer = np.percentile(np.abs(d[on]), 90)
    sym_scale = 3.0 / (outer + EPS)
    words = {v: k for k, v in M17_SYNC.items()}
    found = {k: [] for k in M17_SYNC}
    blk = 48000 // 2
    for b0 in range(0, len(d) - blk, blk):
        seg = d[b0:b0 + blk + 200] * sym_scale
        if on[b0:b0 + blk].mean() < 0.2:
            continue
        # timing: offset with the cleanest 4-level eye
        best = None
        for o in range(sps):
            v = seg[o::sps]
            err = np.mean(np.min(np.abs(v[:, None] - np.array([-3, -1, 1, 3])[None, :]), axis=1))
            if best is None or err < best[0]:
                best = (err, o)
        v = seg[best[1]::sps]
        q = np.where(v > 2, 1, np.where(v > 0, 0, np.where(v > -2, 2, 3)))   # dibits 01,00,10,11
        bits = np.zeros(2 * len(q), np.uint8)
        bits[0::2] = q >> 1
        bits[1::2] = q & 1
        if len(bits) < 16:
            continue
        # 16-bit sliding words at every dibit boundary
        w = np.zeros(len(q) - 7, np.int64)
        for k in range(8):
            w = (w << 2) | q[k:len(q) - 7 + k]
        for wv, name in words.items():
            for i in np.flatnonzero(w == wv):
                found[name].append((b0 + best[1] + i * sps) / 48000.0)
    allt = np.sort(np.concatenate([np.array(v) for v in found.values()]))
    if len(allt) < 2:
        return None                       # M17 frames come in runs: one hit is chance
    counts, kept = {}, {}
    for name, ts in found.items():
        ts = np.array(sorted(set(np.round(ts, 4))))
        if not len(ts):
            continue
        ok = np.zeros(len(ts), bool)
        for step in (-0.08, -0.04, 0.04, 0.08):     # another frame sync exactly 40/80 ms away
            j = np.clip(np.searchsorted(allt, ts + step), 1, max(1, len(allt) - 1))
            near = np.minimum(np.abs(allt[j] - ts - step), np.abs(allt[j - 1] - ts - step))
            ok |= near < 0.0005
        if ok.any():
            counts[name] = int(ok.sum())
            kept[name] = ts[ok]
    framed = sum(counts.get(k, 0) for k in ("STREAM (voice/data)", "PACKET (SMS/data)", "LSF (link setup)"))
    if framed < 3:
        return None
    lsf = kept.get("LSF (link setup)", np.array([]))
    return dict(counts=counts, transmissions=int(len(lsf)),
                lsf_times_s=[round(float(t), 2) for t in lsf][:20],
                packet_frames=counts.get("PACKET (SMS/data)", 0),
                stream_frames=counts.get("STREAM (voice/data)", 0),
                symbol_levels=[round(float(x), 2) for x in np.percentile(d[on] * sym_scale, [10, 35, 65, 90])])


# =============================================================================
#  Audio tricks seen in CTFs: subcarriers, reversed and inverted speech
# =============================================================================

def subcarrier_scan(a, fs, fmin, fmax, exclude=(), min_snr_db=15.0, min_share=0.01):
    """Narrowband energy clusters in [fmin, fmax] of a real signal (audio track
    or FM multiplex) that look like a hidden subcarrier. Returns
    [(centre_hz, bandwidth_hz, snr_db)]."""
    nfft = 8192 if fs < 100e3 else 16384
    nseg = len(a) // nfft
    if nseg < 2 or fmax <= fmin:
        return []
    seg = a[:nseg * nfft].reshape(nseg, nfft)[:: max(1, nseg // 200)]
    P = np.mean(np.abs(np.fft.rfft(seg * np.hanning(nfft), axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    Ps = movavg(P, 9)
    # band-limited audio (e.g. WBFM low-passed at 15 kHz) is digital silence
    # above its edge: a floor measured there makes any content look 300 dB up
    live = np.flatnonzero(Ps > 1e-7 * Ps.max())
    if len(live):
        fmax = min(fmax, f[live[-1]] - 1000)
    band = (f >= fmin) & (f <= fmax)
    for ex in exclude:
        band &= np.abs(f - ex) > 1500
    if band.sum() < 10:
        return []
    floor = max(np.percentile(Ps[(f >= fmin) & (f <= fmax)], 20), 1e-9 * Ps.max()) + EPS
    above = band & (Ps > floor * 10 ** (min_snr_db / 10))
    v, l = runs_of(above.astype(np.int8))
    out, pos = [], 0
    tot = P[(f > 20)].sum() + EPS
    for vi, li in zip(v, l):
        if vi and li >= 2:
            idx = np.arange(pos, pos + li)
            share = P[idx].sum() / tot
            w = P[idx]
            fc = float(np.sum(f[idx] * w) / w.sum())
            if share >= min_share:
                out.append((fc, float(max(li * (f[1] - f[0]), 2000.0)),
                            float(10 * np.log10(Ps[idx].max() / floor))))
        pos += li
    # merge clusters closer than 3 kHz (one subcarrier's sidebands)
    merged = []
    for c in sorted(out):
        if merged and c[0] - merged[-1][0] < 3000 + 0.5 * (c[1] + merged[-1][1]):
            m = merged[-1]
            lo, hi = min(m[0] - m[1] / 2, c[0] - c[1] / 2), max(m[0] + m[1] / 2, c[0] + c[1] / 2)
            merged[-1] = ((lo + hi) / 2, hi - lo, max(m[2], c[2]))
        else:
            merged.append(c)
    return merged


def subcarrier_baseband(a, fs, fc, bw, fs_out=48000.0):
    """Shift a subcarrier at fc down to 0 Hz -> complex baseband at fs_out."""
    z = analytic(np.asarray(a, float))
    t = np.arange(len(z)) / fs
    y = _lp_complex(z * np.exp(-2j * np.pi * fc * t), fs, max(1500.0, 0.6 * bw + 500))
    return resample(y, fs, fs_out) if fs_out < fs else y


def invert_spectrum(a, fs, edge=None):
    """Voice-inversion descrambling: map f -> edge - f (edge = top of the band)."""
    a = np.asarray(a, float)
    if edge is None:
        n = 4096
        nseg = len(a) // n
        if nseg < 2:
            return a, 0.0
        P = np.mean(np.abs(np.fft.rfft(a[:nseg * n].reshape(nseg, n) * np.hanning(n), axis=1)) ** 2, axis=0)
        f = np.fft.rfftfreq(n, 1.0 / fs)
        c = np.cumsum(P) / (P.sum() + EPS)
        edge = float(f[np.searchsorted(c, 0.995)]) + 200
    z = analytic(a)
    t = np.arange(len(z)) / fs
    y = np.real(np.conj(z) * np.exp(2j * np.pi * edge * t))
    return fft_filter(y, fs, 80, edge), edge


def speech_band_share(a, fs):
    n = 2048
    nseg = len(a) // n
    if nseg < 2:
        return 0.0
    P = np.mean(np.abs(np.fft.rfft(a[:nseg * n].reshape(nseg, n) * np.hanning(n), axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return float(P[(f > 250) & (f < 3400)].sum() / (P[(f > 60)].sum() + EPS))


# =============================================================================
#  Text transforms (the CyberChef step)
# =============================================================================

_COMMON = set("the be to of and a in that have it for not on with he as you do at this but his by from they "
              "we say her she or an will my one all would there their what so up out if about who get which "
              "go me when make can like time no just him know take people into year your good some could them "
              "see other than then now look only come its over think also back after use two how our work first "
              "well way even new want because any these give day most us is are was flag key rot thirteen "
              "secret code message".split())


def english_score(text):
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return 0.0
    return sum(w in _COMMON for w in words) / len(words)


def rot13(s):
    return s.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                                     "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm"))


def morse_text_decode(s):
    """'.-.. --- ...' style text (from OCR / a screen / a transcript) -> letters."""
    toks = re.split(r"(\s+/\s+|\s{3,}|\s+\|\s+)", s.strip())
    out = []
    for tk in toks:
        if re.fullmatch(r"\s+/\s+|\s{3,}|\s+\|\s+", tk or ""):
            out.append(" ")
            continue
        for sym in tk.split():
            out.append(MORSE.get(sym.replace("_", "-").replace("—", "-"), "?"))
    return "".join(out)


def text_transforms(text):
    """Try the usual CTF encodings on decoded text. Returns [(name, result)] for
    transforms that make the text noticeably more readable or reveal a flag."""
    out = []
    if not text or len(text) < 4:
        return out
    base = english_score(text)
    r = rot13(text)
    if english_score(r) > base + 0.15 or find_flags(r):
        out.append(("ROT13", r))
    rv = text[::-1]
    if find_flags(rv) and not find_flags(text):
        out.append(("reversed", rv))
    if re.fullmatch(r"[\s.\-_/|—]{8,}", text) and text.count(".") + text.count("-") >= 6:
        m = morse_text_decode(text)
        out.append(("Morse", m))
        r2 = rot13(m)
        if english_score(r2) > english_score(m) + 0.15:
            out.append(("Morse+ROT13", r2))
    # "KEY ROT THIRTEEN ..." style hint inside the text: apply what it says
    if re.search(r"(?i)rot\s*(13|thirteen)", text):
        out.append(("ROT13 (hinted)", r))
    for name, src, dec in try_text_decodings(text):
        out.append((name, dec))
    return out
