#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ctf_test_signals.py - synthesise RF CTF challenge signals and check that
sdrflag.py identifies them (and recovers the flag).

  python3 ctf_test_signals.py              # generate all + run triage on each
  python3 ctf_test_signals.py --only fsk_ascii,sstv_wav
  python3 ctf_test_signals.py --generate-only --outdir challenges/
                                           # practice files for your team

Every generator returns (samples, fs, kind) where kind is "iq" or "audio".
"""

import argparse
import json
import os
import wave
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ctf_decoders as D  # noqa: E402

RNG = np.random.default_rng(7)


# -----------------------------------------------------------------------------
#  building blocks
# -----------------------------------------------------------------------------

def noise(n, p):
    return np.sqrt(p / 2) * (RNG.standard_normal(n) + 1j * RNG.standard_normal(n))


def add_rf(base_bb, fs, offset, snr_db=20.0, lead=0.05, tail=0.05, total=None):
    """Place a baseband signal at `offset` Hz in a noisy capture.
    SNR is measured in the signal's own bandwidth-ish (relative to 50 kHz)."""
    sig = np.concatenate((np.zeros(int(lead * fs)), base_bb, np.zeros(int(tail * fs))))
    if total:
        sig = np.concatenate((sig, np.zeros(max(0, int(total * fs) - len(sig)))))
    sig = sig * np.exp(2j * np.pi * offset * np.arange(len(sig)) / fs)
    p = np.mean(np.abs(base_bb) ** 2)
    npow = p / 10 ** (snr_db / 10) * (fs / 50e3)
    return (0.25 * (sig + noise(len(sig), npow))).astype(np.complex64)


def fm_mod(audio, fs, dev):
    return np.exp(2j * np.pi * dev * np.cumsum(audio) / fs)


def am_mod(audio, depth=0.8):
    a = audio / (np.max(np.abs(audio)) + 1e-12)
    return (1 + depth * a).astype(complex)


def tone_seq(freqs, durs, fs, amp=None):
    """Phase-continuous sequence of tones."""
    f = np.concatenate([np.full(int(round(d * fs)), fr, float) for fr, d in zip(freqs, durs)])
    a = np.ones_like(f) if amp is None else np.concatenate(
        [np.full(int(round(d * fs)), am, float) for am, d in zip(amp, durs)])
    return a * np.sin(2 * np.pi * np.cumsum(f) / fs)


def pseudo_speech(fs, dur):
    t = np.arange(int(fs * dur)) / fs
    f0 = 125 + 35 * np.sin(2 * np.pi * 0.7 * t) + 10 * np.sin(2 * np.pi * 2.3 * t)
    ph = 2 * np.pi * np.cumsum(f0) / fs
    F1 = 600 + 200 * np.sin(2 * np.pi * 3.1 * t)
    F2 = 1600 + 500 * np.sin(2 * np.pi * 1.9 * t + 1)
    y = np.zeros_like(t)
    for k in range(1, 30):
        fk = k * f0
        amp = np.exp(-((fk - F1) / 180) ** 2) + 0.6 * np.exp(-((fk - F2) / 250) ** 2) + 0.03
        y += amp * np.sin(k * ph)
    syl = np.clip(np.sin(2 * np.pi * 4.2 * t), 0, None) ** 1.5
    words = (np.sin(2 * np.pi * 0.45 * t) > -0.6).astype(float)
    y = y * syl * D.movavg(words, int(0.03 * fs))
    return y + 0.05 * RNG.standard_normal(len(y)) * syl


def text_bits(s, lsb=False):
    return "".join(format(c, "08b")[::-1] if lsb else format(c, "08b") for c in s.encode())


def uart_bits(s, nb=8):
    out = ""
    for c in s.encode():
        out += "0" + format(c, "0%db" % nb)[::-1] + "1" + "1"
    return out


def fsk_bb(bits, fs, baud, dev, bt=None):
    sps = fs / baud
    n = int(len(bits) * sps)
    idx = np.minimum((np.arange(n) / sps).astype(int), len(bits) - 1)
    f = (2 * (np.frombuffer(bits.encode(), np.uint8)[idx].astype(int) - 48) - 1) * dev
    if bt:
        g = D.movavg(f, int(sps * 0.5))
        f = g
    return np.exp(2j * np.pi * np.cumsum(f) / fs)


def ook_bb(bits, fs, baud):
    sps = fs / baud
    n = int(len(bits) * sps)
    idx = np.minimum((np.arange(n) / sps).astype(int), len(bits) - 1)
    return (np.frombuffer(bits.encode(), np.uint8)[idx] - 48).astype(complex)


# -----------------------------------------------------------------------------
#  protocol encoders
# -----------------------------------------------------------------------------

MORSE_INV = {v: k for k, v in D.MORSE.items()}


def morse_onoff(text, fs, wpm=20):
    dot = 1.2 / wpm
    seq = []
    for w in text.upper().split(" "):
        for ch in w:
            for s in MORSE_INV[ch]:
                seq += [(1, dot if s == "." else 3 * dot), (0, dot)]
            seq[-1] = (0, 3 * dot)
        seq[-1] = (0, 7 * dot)
    return np.concatenate([np.full(int(d * fs), v, float) for v, d in seq])


def dtmf_audio(digits, fs):
    out = []
    for d in digits:
        r = [i for i, row in enumerate(D.DTMF_KEYS) if d in row][0]
        c = D.DTMF_KEYS[r].index(d)
        t = np.arange(int(0.12 * fs)) / fs
        out += [np.sin(2 * np.pi * D.DTMF_LOW[r] * t) + np.sin(2 * np.pi * D.DTMF_HIGH[c] * t),
                np.zeros(int(0.08 * fs))]
    return np.concatenate(out)


def ax25_frame(src, dst, info):
    def addr(call, last):
        call = call.ljust(6)[:6]
        b = bytes(ord(c) << 1 for c in call) + bytes([0x60 | (1 if last else 0)])
        return b
    data = addr(dst, False) + addr(src, True) + b"\x03\xf0" + info.encode()
    fcs = D.crc16_x25(data)
    data += bytes([fcs & 0xFF, fcs >> 8])
    bits = "".join(format(b, "08b")[::-1] for b in data)
    stuffed, ones = "", 0
    for b in bits:
        stuffed += b
        ones = ones + 1 if b == "1" else 0
        if ones == 5:
            stuffed += "0"
            ones = 0
    raw = "01111110" * 30 + stuffed + "01111110" * 4
    # NRZI: 0 = transition
    lvl, out = 1, []
    for b in raw:
        if b == "0":
            lvl ^= 1
        out.append(lvl)
    return out


def afsk_audio(levels, fs, baud, f1, f0):
    sps = fs / baud
    n = int(len(levels) * sps)
    idx = np.minimum((np.arange(n) / sps).astype(int), len(levels) - 1)
    f = np.where(np.asarray(levels)[idx] == 1, f1, f0)
    return np.sin(2 * np.pi * np.cumsum(f) / fs)


ITA2_L = {c: i for i, c in enumerate(D.ITA2_LTRS) if c not in "\x00\x1b\x1f"}


def rtty_audio(text, fs, baud=45.45, mark=2125, space=2295):
    lv = [1] * 40
    for ch in text.upper():
        code = ITA2_L.get(ch, 4)
        lv += [0] + [(code >> k) & 1 for k in range(5)] + [1, 1]
    lv += [1] * 20
    sps = fs / baud
    n = int(len(lv) * sps)
    idx = np.minimum((np.arange(n) / sps).astype(int), len(lv) - 1)
    f = np.where(np.asarray(lv)[idx] == 1, mark, space)
    return np.sin(2 * np.pi * np.cumsum(f) / fs)


def bch_pocsag(data21):
    g = 0x769
    v = data21 << 10
    for i in range(30, 9, -1):
        if v & (1 << i):
            v ^= g << (i - 10)
    cw = (data21 << 10) | v
    return (cw << 1) | (bin(cw).count("1") & 1)


def pocsag_bits(address, text):
    chars = "".join(format(ord(c), "07b")[::-1] for c in text + "\x04")
    chars += "0" * (-len(chars) % 20)
    words = [bch_pocsag((1 << 20) | int(chars[i:i + 20], 2)) for i in range(0, len(chars), 20)]
    frame = address & 7
    addr_cw = bch_pocsag(((address >> 3) << 2) | 3)   # function 3 = alphanumeric
    cws = [D.POCSAG_IDLE] * (2 * frame) + [addr_cw] + words
    bits = "10" * 288
    while cws:
        batch = cws[:16]
        cws = cws[16:]
        batch += [D.POCSAG_IDLE] * (16 - len(batch))
        bits += format(D.POCSAG_SYNC, "032b") + "".join(format(c, "032b") for c in batch)
    return bits


def sstv_audio(img, fs, vis):
    m = D.SSTV_MODES[vis]
    W = m["width"]
    parts = [(1900, 300), (1200, 10), (1900, 300), (1200, 30)]
    bits = [(vis >> i) & 1 for i in range(7)]
    bits.append(sum(bits) % 2)
    parts += [(1100 if b else 1300, 30) for b in bits] + [(1200, 30)]
    freq = [np.full(int(round(d * fs / 1000)), f, float) for f, d in parts]
    if m["name"].startswith("Scottie"):
        freq.append(np.full(int(9 * fs / 1000), 1200.0))
    H = img.shape[0]
    rgb = img.astype(float) / 255
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    RY = np.clip(0.5 + 0.713 * (rgb[..., 0] - Y), 0, 1)
    BY = np.clip(0.5 + 0.564 * (rgb[..., 2] - Y), 0, 1)
    lpg = m["lpg"]
    for g in range(m["groups"]):
        rows = [min(H - 1, g * lpg + k) for k in range(lpg)]
        for name, d in m["segs"]:
            n = int(round(d * fs / 1000))
            if name == "sync":
                v = np.full(n, 1200.0)
            elif name in ("porch", "sep"):
                v = np.full(n, 1500.0)
            else:
                r = rows[1] if name == "Y2" else rows[0]
                src = {"R": rgb[r, :, 0], "G": rgb[r, :, 1], "B": rgb[r, :, 2], "Y": Y[r], "Y2": Y[r],
                       "RY": RY[rows[0]] if lpg == 1 else 0.5 * (RY[rows[0]] + RY[rows[-1]]),
                       "BY": BY[rows[0]] if lpg == 1 else 0.5 * (BY[rows[0]] + BY[rows[-1]])}[name]
                px = np.minimum((np.arange(n) * W / n).astype(int), W - 1)
                v = 1500 + 800 * src[px]
            freq.append(v)
    f = np.concatenate(freq)
    return np.sin(2 * np.pi * np.cumsum(f) / fs)


def test_image(h, w):
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = (x * 255 // w)
    img[..., 1] = (y * 255 // h)
    img[..., 2] = (((x // 32) + (y // 32)) % 2) * 255
    return img


FONT = {"C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
        "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
        "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
        "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
        "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
        " ": ["00000"] * 7}


def text_bitmap(s):
    rows = []
    for r in range(7):
        rows.append("".join(FONT[c][r] + "0" for c in s))
    return np.array([[int(b) for b in row] for row in rows])


def painting_bb(fs, text="FLAG CTF", bw=30e3, row_s=0.15, scale=3):
    """Spectrum painting that reads correctly in a waterfall (time flows down):
    each time slice is one bitmap row, each tone one bitmap column."""
    bm = np.kron(text_bitmap(text), np.ones((scale, scale), int))
    ncol = bm.shape[1]
    freqs = np.linspace(-bw / 2, bw / 2, ncol)
    t = np.arange(int(row_s / scale * fs)) / fs
    out = []
    ph = 2 * np.pi * RNG.random(ncol)
    for row in bm:
        s_ = np.zeros(len(t), complex)
        for k in np.flatnonzero(row):
            s_ += np.exp(2j * np.pi * freqs[k] * t + 1j * ph[k])
        out.append(s_ / max(1, row.sum()) ** 0.5)
    return np.concatenate(out)


def apt_audio(fs, img_lines=240):
    """NOAA-APT-like: 2400 Hz AM subcarrier, 2 lines/s, 2080 words/line."""
    words = 4160
    W = 2080
    yy, xx = np.mgrid[0:img_lines, 0:W]
    img = 0.5 + 0.4 * np.sin(xx / 60.0) * np.cos(yy / 25.0)
    img[:, :39] = np.tile((np.arange(39) // 2 % 2) * 1.0, (img_lines, 1))   # sync-ish
    lin = img.ravel()
    t_w = np.arange(len(lin)) / words
    t = np.arange(int(len(lin) / words * fs)) / fs
    amp = np.interp(t, t_w, lin)
    return amp * np.sin(2 * np.pi * 2400 * t)


def rds_mpx(fs, dur, ps="CTFRADIO", rt="flag{rds_radiotext_found}"):
    def block(info, offset):
        reg = info << 10
        for i in range(25, 9, -1):
            if reg & (1 << i):
                reg ^= 0x5B9 << (i - 10)
        return (info << 10) | ((reg & 0x3FF) ^ offset)
    pi = 0xC0DE
    groups = []
    rt = rt.ljust(64)
    for g in range(200):
        if g % 2 == 0:
            seg = (g // 2) % 4
            B = (0 << 12) | seg
            C = 0xE0CD
            D_ = (ord(ps[seg * 2]) << 8) | ord(ps[seg * 2 + 1])
            groups.append((pi, B, C, D_))
        else:
            seg = (g // 2) % 16
            B = (2 << 12) | seg
            C = (ord(rt[seg * 4]) << 8) | ord(rt[seg * 4 + 1])
            D_ = (ord(rt[seg * 4 + 2]) << 8) | ord(rt[seg * 4 + 3])
            groups.append((pi, B, C, D_))
    bits = []
    for A, B, C, D_ in groups:
        for info, off in ((A, 0x0FC), (B, 0x198), (C, 0x168), (D_, 0x1B4)):
            w = block(info, off)
            bits += [(w >> (25 - k)) & 1 for k in range(26)]
    diff, prev = [], 0
    for b in bits:
        prev ^= b
        diff.append(prev)
    br = 1187.5
    n = int(dur * fs)
    t = np.arange(n) / fs
    k = np.minimum((t * br).astype(int), len(diff) - 1)
    half = ((t * br) % 1) < 0.5
    sym = (2 * np.asarray(diff)[k] - 1) * np.where(half, 1, -1)
    sym = D._lp_complex(sym.astype(float), fs, 2400).real
    pilot = 0.09 * np.sin(2 * np.pi * 19000 * t)
    rds = 0.04 * sym * np.sin(2 * np.pi * 57000 * t)
    audio = 0.6 * np.sin(2 * np.pi * 440 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
    return audio + pilot + rds


def ofdm_bb(fs_is_fe=True, n_fft=2048, gi=1 / 4, nsym=80, active=1705):
    ng = int(n_fft * gi)
    out = []
    for _ in range(nsym):
        X = np.zeros(n_fft, complex)
        k = np.arange(-(active // 2), active // 2 + 1)
        X[k % n_fft] = (RNG.choice([-1, 1], len(k)) + 1j * RNG.choice([-1, 1], len(k))) / np.sqrt(2)
        s = np.fft.ifft(X) * np.sqrt(n_fft)
        out.append(np.concatenate((s[-ng:], s)))
    return np.concatenate(out)


# -----------------------------------------------------------------------------
#  scenarios
# -----------------------------------------------------------------------------

FLAG = "flag{%s}"


def music(fs, dur, seed=0):
    """Continuous synthetic music: chords that change on the beat, plus drums."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    beat = 0.5
    y = np.zeros_like(t)
    roots = rng.choice([220, 247, 262, 294, 330, 349, 392], int(dur / beat) + 1)
    k = (t / beat).astype(int)
    for mult, amp in ((1, 1.0), (1.26, 0.6), (1.5, 0.6), (2, 0.3)):
        y += amp * np.sin(2 * np.pi * np.cumsum(roots[k] * mult) / fs)
    kick = np.exp(-((t % beat) / 0.04)) * np.sin(2 * np.pi * 60 * t)
    hat = np.exp(-(((t + beat / 2) % beat) / 0.01)) * rng.standard_normal(len(t)) * 0.3
    return y + 1.5 * kick + hat


def sc_multi_fm_stations():
    """Five NBFM stations, four playing music and one speaking (the flag)."""
    fs = 500e3
    dur = 6
    parts = []
    for i, off in enumerate((-160e3, -60e3, 50e3, 140e3, 200e3)):
        a = pseudo_speech(fs, dur) if off == 50e3 else music(fs, dur, i)
        a = D._lp_complex(a, fs, 8000).real
        a /= np.max(np.abs(a))
        parts.append(add_rf(fm_mod(a, fs, 5000), fs, off, 30, lead=0.02, tail=0.02))
    x = np.sum(parts, axis=0)
    return x.astype(np.complex64), fs, "iq", ("FM: voice", None)


def sc_am_voice():
    fs = 250e3
    a = pseudo_speech(fs, 6)
    return add_rf(am_mod(D._lp_complex(a, fs, 3500).real), fs, 31e3, 25), fs, "iq", ("AM: voice", None)


def sc_nbfm_voice():
    fs = 250e3
    a = pseudo_speech(fs, 6)
    return add_rf(fm_mod(D._lp_complex(a, fs, 3500).real / np.max(np.abs(a)), fs, 2500), fs, -42e3, 25), \
        fs, "iq", ("FM: voice", None)


def sc_usb_voice():
    fs = 250e3
    a = D._lp_complex(pseudo_speech(fs, 6), fs, 2700).real
    a = D.fft_filter(a, fs, 300, 2700)
    usb = D.analytic(a)
    return add_rf(usb, fs, 15e3, 25), fs, "iq", ("USB: voice", None)


def _three_signal_band(fs, dur=1.0):
    """The layout of Marc Lichtman's SigMF sample: a strong constant-envelope
    2-FSK, a weaker pulsed wideband (RRC QPSK-like) burst train 300 kHz away,
    and a noise-modulated FM carrier. A strong FSK must not swallow the
    bursts when the discovery tests whether neighbours are one signal."""
    n = int(dur * fs)
    msg = "isolate me: " + FLAG % "three_signals_isolated" + " "
    bits = ("10" * 16 + text_bits(msg * 4))[: int(dur * 1000)]
    fsk = fsk_bb(bits, fs, 1000, 4000)[:n]
    fsk = np.pad(fsk, (0, n - len(fsk)))
    sym_rate = 125e3
    nsym = int(dur * sym_rate) + 8
    sym = (RNG.choice([-1, 1], nsym) + 1j * RNG.choice([-1, 1], nsym)) / np.sqrt(2)
    up = np.zeros(int(nsym * fs / sym_rate), complex)
    up[(np.arange(nsym) * fs / sym_rate).astype(int)] = sym
    qpsk = D._lp_complex(up, fs, 0.65 * sym_rate)[:n]
    gate = ((np.arange(n) / fs) % 0.08 < 0.04).astype(float)
    qpsk = qpsk / np.sqrt(np.mean(np.abs(qpsk) ** 2)) * gate * 10 ** (-4 / 20)   # ~7 dB below the FSK overall
    nm = D._lp_complex(RNG.standard_normal(n), fs, 60e3).real
    fmn = fm_mod(nm / np.std(nm), fs, 25e3)
    t = np.arange(n) / fs
    sig = (fsk * np.exp(2j * np.pi * 100e3 * t) + qpsk * np.exp(-2j * np.pi * 200e3 * t)
           + 0.5 * fmn * np.exp(2j * np.pi * 300e3 * t))
    return (0.2 * (sig + noise(n, 10 ** (-2.0)))).astype(np.complex64)


def sc_adjacent_signals():
    fs = 1e6
    return _three_signal_band(fs), fs, "iq", ("bits -> text", "three_signals_isolated")


sc_adjacent_signals.channels = 3


def sc_sigmf_meta():
    """SigMF recording whose metadata hides a flag in core:description and
    draws a picture with annotation boxes (time x frequency grid)."""
    fs = 1e6
    x = _three_signal_band(fs, 0.6)
    bm = text_bitmap("CTF")
    ann = []
    for r, row in enumerate(bm):
        for c, v in enumerate(row):
            if v:
                f = 915e6 - 100e3 + c * 10e3
                ann.append({"core:sample_start": 100000 + r * 16000, "core:sample_count": 8000,
                            "core:freq_lower_edge": f - 2500, "core:freq_upper_edge": f + 2500,
                            "core:label": " "})
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": fs, "core:version": "1.0.0",
                       "core:description": "metadata matters: " + FLAG % "sigmf_description"},
            "captures": [{"core:sample_start": 0, "core:frequency": 915e6}], "annotations": ann}
    return (x, meta), fs, "sigmf", ("SigMF metadata", "sigmf_description")


sc_sigmf_meta.channels = 3
sc_sigmf_meta.also = "image drawn by SigMF annotations"     # must be reported somewhere


def sc_fsk_ascii():
    fs = 250e3
    msg = "Hello hacker! " + FLAG % "fsk_bin2ascii_w1n" + " -- end of transmission. "
    bits = "10" * 32 + text_bits(msg * 2)
    return add_rf(fsk_bb(bits, fs, 2400, 4800), fs, -60e3, 22), fs, "iq", ("bits -> text", "fsk_bin2ascii_w1n")


def sc_ook_uart():
    fs = 250e3
    msg = "UART over OOK: " + FLAG % "ook_8n1_serial" + "\r\n"
    bits = "1" * 40 + uart_bits(msg * 3) + "1" * 20
    return add_rf(ook_bb(bits, fs, 1200), fs, 22e3, 22), fs, "iq", ("UART", "ook_8n1_serial")


def sc_ook_manchester_lsb():
    fs = 250e3
    msg = FLAG % "manchester_lsb_first" + " padding text for scoring "
    data = text_bits(msg * 2, lsb=True)
    chips = "".join("10" if b == "1" else "01" for b in "1" * 16 + data)
    return add_rf(ook_bb(chips, fs, 4000), fs, -15e3, 22), fs, "iq", ("Manchester", "manchester_lsb_first")


def sc_cw_morse():
    fs = 100e3
    m = morse_onoff("FLAG MORSE CODE IS FUN 73", fs, 18)
    return add_rf(m.astype(complex), fs, 7e3, 25), fs, "iq", ("Morse", None)


def sc_am_dtmf():
    fs = 100e3
    a = dtmf_audio("102108097103", fs)
    return add_rf(am_mod(a, 0.7), fs, -20e3, 25), fs, "iq", ("DTMF", None)


def sc_dsbsc_dtmf():
    """DTMF on double-sideband suppressed carrier (as in GRCon25 sigid-1)."""
    fs = 100e3
    a = np.tile(dtmf_audio("4253222600", fs), 3)
    return add_rf(a.astype(complex), fs, 30e3, 30), fs, "iq", ("DTMF", None)


def sc_fm_aprs():
    fs = 250e3
    lv = ax25_frame("VK2CTF", "APRS", "!3352.00S/15112.00E>" + FLAG % "aprs_ax25_packet")
    a = afsk_audio(lv, fs, 1200, 1200, 2200)
    a = np.concatenate((np.zeros(int(0.2 * fs)), a, np.zeros(int(0.2 * fs))))
    return add_rf(fm_mod(a, fs, 3000), fs, 50e3, 25), fs, "iq", ("AX.25", "aprs_ax25_packet")


def sc_pocsag():
    fs = 250e3
    bits = pocsag_bits(1234567, "PAGER MSG " + FLAG % "pocsag_pager")
    return add_rf(fsk_bb(bits, fs, 1200, 4500), fs, -35e3, 22), fs, "iq", ("POCSAG", "pocsag_pager")


def sc_painting():
    fs = 100e3
    return add_rf(painting_bb(fs), fs, 10e3, 25), fs, "iq", ("spectrum painting", None)


def sc_am_raster():
    fs = 200e3
    img = test_image(120, 200)[..., 0].astype(float) / 255
    line = 0.02
    n = int(line * fs)
    rows = []
    for r in img:
        px = np.minimum((np.arange(n) * 200 / n).astype(int), 199)
        lv = 0.2 + 0.8 * r[px]
        lv[: int(0.002 * fs)] = 0.0        # line sync
        rows.append(lv)
    a = np.concatenate(rows)
    audio_rate = 48000
    au = D.resample(a, fs, audio_rate)
    t = np.arange(len(au)) / audio_rate
    sub = au * np.sin(2 * np.pi * 2000 * t)     # image AM'd on an audio subcarrier
    up = D.resample(sub, audio_rate, fs)
    return add_rf(fm_mod(up, fs, 3000), fs, 30e3, 25), fs, "iq", ("line-scanned image", None)


def sc_wbfm_rds():
    fs = 1e6
    mpx = rds_mpx(fs, 4.0)
    return add_rf(fm_mod(mpx, fs, 75e3), fs, 180e3, 30), fs, "iq", ("RDS", "rds_radiotext_found")


def sc_dbpsk_ascii():
    fs = 250e3
    msg = "PSK31-ish? no: " + FLAG % "dbpsk_differential" + " more text here. "
    data = "0" * 32 + text_bits(msg * 2)
    sym, ph = [], 0
    for b in data:
        ph ^= int(b)
        sym.append(1 if ph == 0 else -1)
    sps = 50
    up = np.zeros(len(sym) * sps)
    up[::sps] = sym
    h = np.hanning(2 * sps)
    bb = np.convolve(up, h, mode="same").astype(complex)
    return add_rf(bb, fs, 40e3, 25), fs, "iq", ("bits -> text", "dbpsk_differential")


def sc_fsk_png():
    fs = 250e3
    tiny = D.write_png("/tmp/_tiny.png", (np.indices((16, 16)).sum(0) % 2 * 255).astype(np.uint8))
    data = open(tiny, "rb").read()
    bits = "10" * 32 + "".join(format(b, "08b") for b in data)
    return add_rf(fsk_bb(bits, fs, 9600, 12000), fs, 0.3e3 + 25e3, 25), fs, "iq", ("embedded PNG", None)


def sc_ook_bitmap():
    fs = 250e3
    bm = np.kron(text_bitmap("FLAG"), np.ones((3, 3), int))       # 21 x 72 ASCII-art bitmap
    bits = "".join(str(v) for v in bm.ravel())
    bits = "1010" * 8 + bits * 3
    return add_rf(ook_bb(bits, fs, 2000), fs, -50e3, 25), fs, "iq", ("bits form an image", None)


def sc_dvbt_like_ofdm():
    fs = 64e6 / 7
    bb = ofdm_bb(n_fft=2048, gi=1 / 4, nsym=200)
    return add_rf(bb, fs, 0.0, 45, lead=0.001, tail=0.001), fs, "iq", ("Digital TV", None)


def sc_dvbt_full():
    """Real DVB-T (gr-dtv TX: 2k, 64QAM, 2/3, GI 1/32) carrying a TS with a flag,
    recorded at 10 Msps, 1 MHz off-centre."""
    from gnuradio import gr, blocks, dtv, digital, filter
    pay = (b"flag{dvbt_transport_stream_decoded} " * 10)[:184]
    ts = b"".join(bytes([0x47, 0x01, 0x00, 0x10 | (i & 15)]) + pay for i in range(4000))
    tb = gr.top_block()
    src = blocks.vector_source_b(list(ts), True)
    chain = [src, dtv.dvbt_energy_dispersal(1), dtv.dvbt_reed_solomon_enc(2, 8, 0x11d, 255, 239, 8, 51, 8),
             dtv.dvbt_convolutional_interleaver(136, 12, 17),
             dtv.dvbt_inner_coder(1, 1512, dtv.MOD_64QAM, dtv.NH, dtv.C2_3),
             dtv.dvbt_bit_inner_interleaver(1512, dtv.MOD_64QAM, dtv.NH, dtv.T2k),
             dtv.dvbt_symbol_inner_interleaver(1512, dtv.T2k, 1),
             dtv.dvbt_map(1512, dtv.MOD_64QAM, dtv.NH, dtv.T2k, 1),
             dtv.dvbt_reference_signals(gr.sizeof_gr_complex, 1512, 2048, dtv.MOD_64QAM, dtv.NH,
                                        dtv.C2_3, dtv.C2_3, dtv.GI_1_32, dtv.T2k, 1, 0),
             digital.ofdm_cyclic_prefixer(2048, 2048 + 64, 0, ""),
             filter.mmse_resampler_cc(0, (64e6 / 7) / 10e6),
             blocks.head(gr.sizeof_gr_complex, int(0.45 * 10e6))]
    snk = blocks.vector_sink_c()
    tb.connect(*(chain + [snk]))
    tb.run()
    y = np.array(snk.data(), np.complex64)
    y /= np.sqrt(np.mean(np.abs(y) ** 2))
    fs = 10e6
    return add_rf(y, fs, 1e6, 45, lead=0.001, tail=0.001), fs, "iq", ("Digital TV: DVB-T 8 MHz 2k", None)


def sc_sstv_wav():
    fs = 48000
    img = test_image(256, 320)
    a = sstv_audio(img, fs, 44)
    a = a + 0.05 * RNG.standard_normal(len(a))
    return a, fs, "audio", ("SSTV image (Martin M1)", None)


def sc_fm_sstv_robot36():
    fs = 200e3
    img = test_image(240, 320)
    a48 = sstv_audio(img, 48000, 8)
    a = D.resample(a48, 48000, fs)
    return add_rf(fm_mod(a, fs, 3000), fs, -25e3, 25), fs, "iq", ("SSTV image (Robot 36)", None)


def sc_apt_wav():
    fs = 11025
    a = apt_audio(fs)
    return a + 0.02 * RNG.standard_normal(len(a)), fs, "audio", ("NOAA APT", None)


def sc_rtty_wav():
    fs = 48000
    a = rtty_audio("RYRYRY CQ CTF THE FLAG IS RTTY BAUDOT ROCKS", fs)
    return a + 0.05 * RNG.standard_normal(len(a)), fs, "audio", ("RTTY", None)


def sc_afsk_minimodem_wav():
    fs = 48000
    msg = "minimodem says: " + FLAG % "bell103_uart" + "\n"
    lv = [1] * 60
    for c in (msg * 2).encode():
        lv += [0] + [(c >> k) & 1 for k in range(8)] + [1]
    lv += [1] * 30
    a = afsk_audio(lv, fs, 300, 1270, 1070)
    return a + 0.05 * RNG.standard_normal(len(a)), fs, "audio", ("UART", "bell103_uart")


# -----------------------------------------------------------------------------
#  GRCon22 CTF "Signal identification" capture (13 flags)
# -----------------------------------------------------------------------------
#
# Re-creation of Clayton Smith's sigid transmitter (github.com/argilo/grcon22,
# sigid/multi_tx.grc) from its published signal plan, built here from stock
# GNU Radio blocks + gr-rds. The challenge's audio / POCSAG / M17 files are
# read as data only. 960 kHz complex float32, centre 915 MHz:
#   +100 kHz WBFM: mono (flag 2), stereo L-R (flag 3), RDS RadioText (flag 4)
#   -100 kHz M17 4-FSK 4800 Bd (flag 9)       -200 kHz NBFM APRS, 1 s in 5 (flag 10)
#   -300 kHz NBFM voice (flag 1)              +300 kHz POCSAG 1200, 1.5 s in 7.5 (flag 12)
#   -400 kHz NBFM SSTV with a QR code (flag 13)
#   +400 kHz 48 kHz-wide cluster: AM (flag 5) at +400, LSB (flag 7) at +420,
#            USB (flag 6) at +386, CW 8 WPM (flag 8) at +412, PSK31 (flag 11) at +380

GRCON22_FLAGS = {
    1: "nnsxekejjtllolnz", 2: "erbotarllkuxkgkf", 3: "pshcxvrwyuztgfbu", 4: "rad1O_d4ta_5yst3M",
    5: "ywkscicxidtxbmyv", 6: "dkjsutzyckiwrhni", 7: "xnsuvlucworitbdy", 8: "itelilelcsemzpcc",
    9: "kupfievkypgerlea", 10: "1200_b4uD_sh0ulD_b3_en0ugH_f0R_4ny0Ne", 11: "no_31_b4uD_i5_en0ugH",
    12: "b4cK_to_pag3_0n3", 13: "sl0w_en0uGh_f0r_U"}


def make_grcon22_sigid(asset_dir, out_path, seconds=135.0, noise_amp=0.1):
    """Write the capture to out_path (+ .sigmf-meta). Streams, so any length
    fits in memory. asset_dir = argilo/grcon22/sigid."""
    import json as _json
    import math
    import rds
    from gnuradio import analog, blocks, digital, filter, gr
    from gnuradio.filter import firdes
    from gnuradio.fft import window

    A = lambda f: os.path.join(asset_dir, f)
    ar = 48000
    fs = ar * 20
    tb = gr.top_block()
    add = blocks.add_vcc(1)
    k_in = [0]

    def to_sum(blk, offset, rate):
        rot = blocks.rotator_cc(offset * 2 * math.pi / rate, False)
        tb.connect(blk, rot, (add, k_in[0]))
        k_in[0] += 1

    def nbfm(src, gate=None):
        tx = analog.nbfm_tx(audio_rate=ar, quad_rate=2 * ar, tau=75e-6, max_dev=5e3, fh=-1.0)
        # as in the original: taps designed for 48 kHz, applied at 96 kHz
        lp = filter.fir_filter_ccf(1, firdes.low_pass(1, ar, 12500, 5000, window.WIN_HAMMING, 6.76))
        tb.connect(src, tx, lp)
        last = lp
        if gate:
            g = blocks.repeat(gr.sizeof_gr_complex, gate)
            m = blocks.multiply_vcc(1)
            tb.connect(blocks.vector_source_c((1, 0, 0, 0, 0), True), g, (m, 0))
            tb.connect(lp, (m, 1))
            last = m
        rs = filter.rational_resampler_ccc(interpolation=fs // ar // 2, decimation=1)
        tb.connect(last, rs)
        return rs

    # ---- WBFM broadcast with stereo + RDS (the rds_tx hier block) ----------
    ur = 380000
    st = blocks.wavfile_source(A("flag2-3-pad.wav"), True)
    lp_ = lambda: filter.interp_fir_filter_fff(1, firdes.low_pass(1, ur, 15e3, 2e3, window.WIN_HAMMING, 6.76))
    r0, r1 = filter.rational_resampler_fff(380, 48), filter.rational_resampler_fff(380, 48)
    l0, l1 = lp_(), lp_()
    mpx = blocks.add_ff(1)
    tb.connect((st, 0), r0, l0, (mpx, 3))
    mul38 = blocks.multiply_ff(1)
    tb.connect((st, 1), r1, l1, (mul38, 1))
    tb.connect(analog.sig_source_f(ur, analog.GR_SIN_WAVE, 38e3, 1, 0), (mul38, 0))
    tb.connect(mul38, (mpx, 2))
    tb.connect(analog.sig_source_f(ur, analog.GR_SIN_WAVE, 19e3, 0.1, 0), (mpx, 1))
    enc = rds.encoder(1, 1, False, "VE3IRR", 133.7e6, True, False, 13, 3, 147,
                      "Signal identification challenge 4: flag{rad1O_d4ta_5yst3M}")
    rrc = filter.interp_fir_filter_fff(160, firdes.root_raised_cosine(111, ur, 2375, 1, 160 * 11))
    mul57 = blocks.multiply_ff(1)
    tb.connect(enc, digital.diff_encoder_bb(2, digital.DIFF_DIFFERENTIAL), digital.map_bb([1, 2]),
               blocks.unpack_k_bits_bb(2), digital.chunks_to_symbols_bf([-1, 1]), rrc, (mul57, 1))
    tb.connect(analog.sig_source_f(ur, analog.GR_SIN_WAVE, 57e3, 5000 / 75e3, 0), (mul57, 0))
    tb.connect(mul57, blocks.multiply_const_ff(0.2), (mpx, 0))
    fm = analog.frequency_modulator_fc(2 * math.pi * 75e3 / ur)
    rsw = filter.rational_resampler_ccc(interpolation=96, decimation=38)
    tb.connect(mpx, fm, rsw)
    to_sum(rsw, 100e3, fs)
    # ---- NBFM: voice, APRS (gated), SSTV ----------------------------------
    to_sum(nbfm(blocks.wavfile_source(A("flag1-pad.wav"), True)), -300e3, fs)
    to_sum(nbfm(blocks.wavfile_source(A("aprs-pad.wav"), True), gate=2 * ar), -200e3, fs)
    to_sum(nbfm(blocks.wavfile_source(A("sstv-pad.wav"), True)), -400e3, fs)
    # ---- M17 4-FSK --------------------------------------------------------
    ir = fs // 4800
    tb.connect(blocks.file_source(gr.sizeof_char, A("flag9.bin"), True),
               m17 := blocks.repack_bits_bb(8, 2, "", False, gr.GR_MSB_FIRST))
    m17f = analog.frequency_modulator_fc(800 * 2 * math.pi / fs)
    tb.connect(m17, digital.chunks_to_symbols_bf([1.0, 3.0, -1.0, -3.0], 1),
               filter.interp_fir_filter_fff(ir, firdes.root_raised_cosine(ir, ir, 1, 0.5, ir * 11 + 1)), m17f)
    to_sum(m17f, -100e3, fs)
    # ---- POCSAG 2-FSK, bursts ----------------------------------------------
    pfm = analog.frequency_modulator_fc(2.0 * math.pi * 4500 / 38400)
    tb.connect(blocks.file_source(gr.sizeof_char, A("pocsag-pad.dat"), True), blocks.char_to_float(1, 1), pfm)
    pm = blocks.multiply_vcc(1)
    tb.connect(blocks.vector_source_c((1, 0, 0, 0, 0), True), blocks.repeat(gr.sizeof_gr_complex, 57600), (pm, 0))
    tb.connect(pfm, (pm, 1))
    prs = filter.rational_resampler_ccc(interpolation=fs // 38400, decimation=1)
    tb.connect(pm, prs)
    to_sum(prs, 300e3, fs)
    # ---- 48 kHz cluster: AM, LSB, USB, CW, PSK31 ----------------------------
    sub = blocks.add_vcc(1)
    ks = [0]

    def to_sub(blk, off):
        r = blocks.rotator_cc(off * 2 * math.pi / ar, False)
        tb.connect(blk, r, (sub, ks[0]))
        ks[0] += 1
    am_lp = filter.interp_fir_filter_ccf(1, firdes.low_pass(0.5, ar, 5000, 400, window.WIN_HAMMING, 6.76))
    am_c = blocks.add_const_cc(0.5)
    tb.connect(blocks.wavfile_source(A("flag5-pad.wav"), True), blocks.float_to_complex(1), am_lp, am_c)
    to_sub(am_c, 0)
    lsb = filter.interp_fir_filter_ccc(1, firdes.complex_band_pass(5, ar, -2800, -200, 200, window.WIN_HAMMING, 6.76))
    tb.connect(blocks.wavfile_source(A("flag7-pad.wav"), True), blocks.float_to_complex(1), lsb)
    to_sub(lsb, 20e3)
    usb = filter.interp_fir_filter_ccc(1, firdes.complex_band_pass(5, ar, 200, 2800, 200, window.WIN_HAMMING, 6.76))
    tb.connect(blocks.wavfile_source(A("flag6-pad.wav"), True), blocks.float_to_complex(1), usb)
    to_sub(usb, -14e3)
    units = []
    for word in "THIS IS VE3IRR - FOR SIGNAL IDENTIFICATION CHALLENGE 8 THE FLAG IS ITELILELCSEMZPCC".split(" "):
        for ch in word:
            for e in MORSE_INV[ch]:
                units += [1] * (1 if e == "." else 3) + [0]
            units += [0, 0]
        units += [0, 0, 0, 0]
    cw = blocks.vector_source_c(tuple([0] * 90 + units[:-3] + [0] * 91), True)
    rr = lambda: filter.fir_filter_ccf(1, firdes.root_raised_cosine(1, ar, 5, 0.35, 200))
    tb.connect(cw, blocks.repeat(gr.sizeof_gr_complex, int(1.2 * ar / 8)), rr(), c2 := rr())
    to_sub(c2, 12e3)
    vbits = []
    for c in "This is VE3IRR. Signal identification challenge #11: flag{no_31_b4uD_i5_en0ugH}\n":
        vbits += [int(b) for b in D.VARICODE[c] + "00"]
    vbits = [1 - b for b in vbits]                       # map_bb([1, 0])
    vbits = vbits * 8                                    # whole bytes for the packer
    psk = digital.psk.psk_mod(constellation_points=2, mod_code="none", differential=True,
                              samples_per_symbol=8, excess_bw=0.35, verbose=False, log=False)
    prs3 = filter.rational_resampler_ccc(interpolation=192, decimation=1)
    tb.connect(blocks.vector_source_b(vbits, True), blocks.unpacked_to_packed_bb(1, gr.GR_MSB_FIRST), psk, prs3)
    to_sub(prs3, -20e3)
    taps = firdes.low_pass(fs // ar, fs, ar / 2, ar / 20, window.WIN_HAMMING, 6.76)
    rs20 = filter.rational_resampler_ccc(interpolation=fs // ar, decimation=1, taps=taps)
    tb.connect(sub, rs20)
    to_sum(rs20, 400e3, fs)
    # ---- noise, scale, file -------------------------------------------------
    tb.connect(analog.noise_source_c(analog.GR_GAUSSIAN, noise_amp, 0), (add, k_in[0]))
    snk = blocks.file_sink(gr.sizeof_gr_complex, out_path, False)
    tb.connect(add, blocks.multiply_const_cc(0.11), blocks.head(gr.sizeof_gr_complex, int(seconds * fs)), snk)
    tb.run()
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": fs, "core:author": "Clayton Smith (re-created)",
                       "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": 915000000}], "annotations": []}
    _json.dump(meta, open(os.path.splitext(out_path)[0] + ".sigmf-meta", "w"), indent=4)
    return out_path


SCENARIOS = {k[3:]: v for k, v in globals().items() if k.startswith("sc_")}


def save(x, fs, kind, path_base):
    if kind == "audio":
        p = path_base + ".wav"
        D.write_wav(p, x, fs)
    else:
        p = path_base + "_%dsps.cfile" % int(fs)
        np.asarray(x, np.complex64).tofile(p)
    return p


def grcon22_check(asset_dir, data_path, outdir):
    """Run the triage on the GRCon22 sigid capture and score the 13 flags."""
    import sdrflag as T
    os.makedirs(outdir, exist_ok=True)
    if not data_path:
        data_path = os.path.join(outdir, "grcon22_sigid.sigmf-data")
        if not os.path.exists(data_path):
            print("generating %s from %s ..." % (data_path, asset_dir))
            make_grcon22_sigid(asset_dir, data_path)
    out = os.path.join(outdir, "out_grcon22")
    shutil.rmtree(out, ignore_errors=True)
    targs = argparse.Namespace(max_signals=16, min_snr=8.0, flag_regex=D.DEFAULT_FLAG_RE,
                               transcribe="auto", channels=None, channel_bw=None)
    la = argparse.Namespace(file=data_path, format="auto", samp_rate=None, freq=None, max_seconds=140.0)
    x, fs, cf, _, _ = T.load_input(la)
    targs.sigmf = getattr(la, "sigmf", None)
    per, flags = T.run_triage(x, fs, cf, out, targs, data_path)
    found = " ".join(f for f, _ in flags).lower()
    texts = " ".join((r.text or "") + " " + r.summary for _, rs in per for r in rs).lower()
    print("\n%-4s %-38s %-8s %s" % ("#", "flag", "result", "where"))
    ok = 0
    for n, body in GRCON22_FLAGS.items():
        hit = body.lower() in found
        src = next((src for f, src in flags if body.lower() in f.lower()), "")
        partial = (not hit) and body.lower() in texts
        ok += hit
        print("%-4d %-38s %-8s %s" % (n, body, "FOUND" if hit else ("in text" if partial else "missing"), src[:60]))
    print("\n%d/13 flags recovered" % ok)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--outdir", default="/tmp/ctf_tests")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--transcribe", default="off", choices=["off", "auto", "on"])
    ap.add_argument("--grcon22", metavar="ASSET_DIR",
                    help="re-create the GRCon22 'Signal identification' capture from the challenge "
                         "assets (git clone https://github.com/argilo/grcon22 -> grcon22/sigid) and "
                         "check that all 13 flags are recovered")
    ap.add_argument("--grcon22-file", metavar="SIGMF",
                    help="check an existing GRCon22 sigid recording (e.g. the original sigid.sigmf-data)")
    args = ap.parse_args()
    if args.grcon22 or args.grcon22_file:
        return grcon22_check(args.grcon22, args.grcon22_file, args.outdir)
    names = [n for n in SCENARIOS if not args.only or n in args.only.split(",")]
    os.makedirs(args.outdir, exist_ok=True)
    import sdrflag as T
    rows = []
    for n in names:
        x, fs, kind, (expect, flag) = SCENARIOS[n]()
        if kind == "media":
            path = x
        elif kind == "sigmf":
            iq, meta = x
            path = os.path.join(args.outdir, n + ".sigmf-data")
            np.asarray(iq, np.complex64).tofile(path)
            json.dump(meta, open(os.path.join(args.outdir, n + ".sigmf-meta"), "w"), indent=1)
        else:
            path = save(x, fs, kind, os.path.join(args.outdir, n))
        if args.generate_only:
            print("wrote", path)
            continue
        print("\n" + "#" * 100 + "\n# %s  (%s)\n" % (n, path) + "#" * 100)
        out = os.path.join(args.outdir, "out_" + n)
        shutil.rmtree(out, ignore_errors=True)
        targs = argparse.Namespace(max_signals=8, min_snr=8.0, flag_regex=D.DEFAULT_FLAG_RE,
                                   transcribe=args.transcribe, channels=None)
        if kind == "media":
            per, flags = T.run_media(path, out, targs)
        elif kind == "sigmf":
            la = argparse.Namespace(file=path, format="auto", samp_rate=None, freq=None, max_seconds=120.0)
            xi, fsi, cf, _, _ = T.load_input(la)
            targs.sigmf = la.sigmf
            per, flags = T.run_triage(xi, fsi, cf, out, targs, path)
        elif kind == "audio":
            xa = np.real(D.analytic(np.asarray(x, float)))
            per, flags = T.run_triage(xa.astype(np.complex64), fs, None, out, targs, path, audio=xa)
        else:
            per, flags = T.run_triage(np.asarray(x, np.complex64), fs, None, out, targs, path)
        allr = sorted([r for _, rs in per for r in rs], key=lambda r: -r.score)
        top = allr[0] if allr else None
        top3 = [r.name for r in allr[:3]]
        ok_mod = any(expect.lower() in r.name.lower() for r in allr[:2])
        ok_flag = (flag is None) or any(flag in f for f, _ in flags)
        also = getattr(SCENARIOS[n], "also", None)
        if also and not any(also.lower() in r.name.lower() for r in allr):
            ok_mod = False
            expect = "%s [+%s missing]" % (expect, also)
        want_ch = getattr(SCENARIOS[n], "channels", None)
        if want_ch is not None:
            got_ch = sum(lab not in ("whole capture", "SigMF metadata", "audio") for lab, _ in per)
            if got_ch != want_ch:
                ok_mod = False
                expect = "%s [%d ch, got %d]" % (expect, want_ch, got_ch)
        rows.append((n, expect, top.name if top else "-", "%.2f" % top.score if top else "-",
                     "yes" if flag is None else ("FOUND" if ok_flag else "missing"),
                     "PASS" if (ok_mod and ok_flag) else "FAIL", top3))
    if rows:
        print("\n\n%-22s %-26s %-6s %-8s %s" % ("scenario", "expected (in top 2)", "score", "flag", "result / top hit"))
        for n, e, t, s, fl, res, top3 in rows:
            print("%-22s %-26s %-6s %-8s %s  <- %s" % (n, e[:26], s, fl, res, t[:70]))
        print("\n%d/%d passed" % (sum(r[5] == "PASS" for r in rows), len(rows)))



# =============================================================================
#  GRCon25 CTF write-up replicas (N. Rogers, livethisdream.github.io)
# =============================================================================

def espeak(text, fs):
    """Real synthetic speech (espeak-ng) resampled to fs."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav") as fh:
        subprocess.run(["espeak-ng", "-s", "140", "-w", fh.name, text], check=True)
        w = wave.open(fh.name)
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768.0
        return D.resample(a, w.getframerate(), fs)


def fm_subcarrier(audio, fs, fc, dev):
    """Real-valued FM subcarrier (as hidden in a TV sound track / FM multiplex)."""
    a = np.asarray(audio, float)
    return np.cos(2 * np.pi * fc * np.arange(len(a)) / fs + 2 * np.pi * dev * np.cumsum(a) / fs)


def _pad(a, n):
    return np.concatenate((a, np.zeros(max(0, n - len(a)))))[:n]


def make_atsc_ts(path, seconds=14):
    """Transport stream like the ATSC challenge: 2 AC-3 tracks + video."""
    import subprocess
    import tempfile
    fs = 48000
    n = int(seconds * fs)
    cw = morse_onoff("FLAG TWO IS STORMLIGHT FLAG TWO IS STORMLIGHT", fs, 28)
    cw = _pad(cw * np.sin(2 * np.pi * 650 * np.arange(len(cw)) / fs), n) * 0.35
    sp = espeak("the flag is g r c o n open curly brace backwards underscore talk close curly brace", fs)[::-1]
    sp = sp / np.max(np.abs(sp))
    sub1 = fm_subcarrier(_pad(np.concatenate((np.zeros(int(0.5 * fs)), sp)), n), fs, 17500, 2500) * 0.12
    track1 = cw + sub1
    msg = "ASKEY: flag{subcarrier_fsk_ascii} " * 6
    bits = "10" * 40 + text_bits(msg)
    sps = 40                                   # ~40 samples/symbol, as in the write-up
    lv = np.frombuffer(bits.encode(), np.uint8).astype(int) - 48
    f = np.repeat(2 * lv - 1, sps) * 600.0
    sub2 = _pad(np.cos(2 * np.pi * np.cumsum(17500 + f) / fs), n) * 0.12
    mus = D._lp_complex(music(fs, seconds, 3), fs, 8000).real
    track2 = 0.25 * mus / np.max(np.abs(mus)) + sub2
    with tempfile.TemporaryDirectory() as td:
        w1, w2 = os.path.join(td, "t1.wav"), os.path.join(td, "t2.wav")
        D.write_wav_raw(w1, track1, fs)
        D.write_wav_raw(w2, track2, fs)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "color=c=black:s=640x360:d=%d,drawtext=text='flag{atsc_video_track}':fontcolor=white:"
                        "fontsize=40:x=40:y=150" % seconds, "-i", w1, "-i", w2,
                        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "mpeg2video", "-b:v", "1M",
                        "-c:a", "ac3", "-b:a", "448k", "-ar", "48000", "-ac", "1", "-f", "mpegts", path], check=True)
    return path


def sc_atsc_tracks_ts():
    p = make_atsc_ts("/tmp/ctf_tests/atsc_tracks.ts")
    return p, 0, "media", ("", "subcarrier_fsk_ascii")


def make_atsc_iq(ts_path, seconds=3.0, snr_db=30):
    """gr-dtv ATSC 8VSB transmitter (file_atsc_tx.grc) at 10.762 Msym/s."""
    from gnuradio import gr, blocks, dtv, filter as grfilter
    import math
    sym = 4.5e6 / 286 * 684
    pilot = (6e6 - sym / 2) / 2
    tb = gr.top_block()
    src = blocks.file_source(gr.sizeof_char, ts_path, True)
    chain = [src, dtv.atsc_pad(), dtv.atsc_randomizer(), dtv.atsc_rs_encoder(), dtv.atsc_interleaver(),
             dtv.atsc_trellis_encoder(), dtv.atsc_field_sync_mux(), blocks.vector_to_stream(1, 1024),
             blocks.keep_m_in_n(1, 832, 1024, 4),
             dtv.dvbs2_modulator_bc(dtv.FECFRAME_NORMAL, dtv.C1_4, dtv.MOD_8VSB, dtv.INTERPOLATION_OFF),
             blocks.rotator_cc(((-3e6 + pilot) / sym) * 2 * math.pi),
             grfilter.fft_filter_ccc(1, grfilter.firdes.root_raised_cosine(0.11, sym, sym / 2, 0.1152, 200)),
             blocks.head(gr.sizeof_gr_complex, int(seconds * sym))]
    snk = blocks.vector_sink_c()
    tb.connect(*(chain + [snk]))
    tb.run()
    y = np.array(snk.data(), np.complex64)
    y /= np.sqrt(np.mean(np.abs(y) ** 2))
    y = y + np.sqrt(0.5 * 10 ** (-snr_db / 10)) * (RNG.standard_normal(len(y)) + 1j * RNG.standard_normal(len(y)))
    return (0.2 * y).astype(np.complex64), sym


def sc_atsc_rf():
    ts = "/tmp/ctf_tests/atsc_tracks.ts"
    if not os.path.exists(ts):
        make_atsc_ts(ts)
    x, fs = make_atsc_iq(ts)
    return x, fs, "iq", ("Digital TV: ATSC", None)


def make_radiant_jpeg(path):
    """QR code image (qrencode) with a plain-text flag in a JPEG comment and a
    steghide payload (blank passphrase) - the 'Radiant' challenge layout."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        png, jpg, sec = (os.path.join(td, n) for n in ("qr.png", "qr.jpg", "secret.txt"))
        subprocess.run(["qrencode", "-s", "4", "-m", "2", "-o", png, "flag{radiant_qr_code}"], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", png, "-vf", "scale=140:140,format=gray",
                        "-q:v", "6", jpg], check=True)
        open(sec, "w").write("flag{steghide_hidden_payload}\n")
        subprocess.run(["steghide", "embed", "-cf", jpg, "-ef", sec, "-p", "", "-f", "-q"], check=True)
        d = open(jpg, "rb").read()
        com = b"flag{plain_text_in_image_data}"
        d = d[:2] + b"\xff\xfe" + (len(com) + 2).to_bytes(2, "big") + com + d[2:]
        open(path, "wb").write(d)
    return path


def sc_radiant_wav():
    """2FSK 1800/2400 Hz, 5 ms bits (200 Bd), 48 kHz: a file sent bit by bit."""
    fs = 48000
    data = open(make_radiant_jpeg("/tmp/ctf_tests/radiant_src.jpg"), "rb").read()
    bits = "10" * 50 + "".join(format(b, "08b") for b in data) + "0" * 40
    lv = np.frombuffer(bits.encode(), np.uint8).astype(int) - 48
    f = np.where(np.repeat(lv, 240) == 1, 2400.0, 1800.0)
    a = 0.5 * np.sin(2 * np.pi * np.cumsum(f) / fs)
    return a + 0.01 * RNG.standard_normal(len(a)), fs, "audio", ("QR/barcode", "radiant_qr_code")


def sc_wbfm_sca():
    """WBFM with RDS (flag in RadioText) and a 67 kHz SCA NBFM subcarrier."""
    fs = 1e6
    mpx = rds_mpx(fs, 6.0, rt="flag{rds_flag_seven}")
    tones = dtmf_audio("8675309", fs)
    sca_audio = _pad(np.tile(tones, 3), len(mpx))
    mpx = mpx + 0.1 * fm_subcarrier(sca_audio / np.max(np.abs(sca_audio)), fs, 67000, 4000)
    return add_rf(fm_mod(mpx, fs, 75e3), fs, -163e3, 35), fs, "iq", ("MPX subcarrier", "rds_flag_seven")


def sc_pal_inverted_wav():
    """Speech spectrally inverted so its energy sits near 11 kHz (PAL challenge)."""
    fs = 48000
    sp = espeak("the flag is c t f open curly brace inverted underscore audio close curly brace", fs)
    sp = D.fft_filter(sp, fs, 100, 4500)
    inv, _ = D.invert_spectrum(sp, fs, edge=12000)
    return inv + 0.002 * RNG.standard_normal(len(inv)), fs, "audio", ("voice", None)


SCENARIOS = {k[3:]: v for k, v in globals().items() if k.startswith("sc_")}


if __name__ == "__main__":
    main()
