#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sdrflag.py - "what is this signal and where is the flag?" for RF CTFs.

Give it an I/Q recording (or WAV, or a live SDR scan) containing an unknown
transmission. It finds every signal in the capture, then runs each one
through a library of likely CTF scenarios, scores how well each fits, saves
the decoded output (audio, images, text, carved files), and searches
everything for flag{...}-style strings.

SCENARIOS TESTED (per signal)
  RF level
    R1  Digital TV  - DVB-T 2k/4k/8k (6/7/8 MHz), DAB, other OFDM: detected from
                      the cyclic prefix; writes a ready-to-run gr-dtv receiver
                      that outputs a .ts (then: ffplay/ffmpeg -> frames/image)
    R2  Analog TV / raster video (PAL/NTSC line rate) -> image
    R3  AM voice / audio (DSB-SC too)         -> WAV (+ audio scenarios)
    R4  FM voice (NBFM/WBFM), stereo L-R (pilot-locked 38 kHz), RDS
        PS/RadioText, SCA/SAP subcarriers
    R5  SSB voice: sideband and suppressed-carrier frequency from the spectrum
    R6  CW Morse (keyed carrier)              -> text
    R7  Digital data: OOK/ASK, 2/4-FSK, GFSK, PSK (via modulation_id.py)
                      -> bit stream -> bit-level scenarios
    R8  Spectrum painting (image drawn in the waterfall) -> PNG
    R9  M17 digital voice: LSF callsigns, Codec2 voice (c2dec), SMS packets
    R10 PSK31 (BPSK 31.25 Bd varicode) -> text
  Audio level (run on every demodulated audio and on WAV input)
    A1 voice/speech  A2 DTMF  A3 Morse tone  A4 SSTV (Martin/Scottie/Robot/PD)
    A5 NOAA APT  A6 WEFAX  A7 custom line-raster image  A8 AFSK 1200 / APRS AX.25
    A9 RTTY Baudot  A10 generic AFSK -> UART/ASCII  A11 audio-spectrogram image
    A12 PSK31 tones  A13 audio subcarriers  A14 reversed / spectrum-inverted speech
    A15 speech-to-text with NATO phonetic-alphabet flag decoding
  Bit level (every recovered bit stream)
    B1 ASCII 8/7-bit, MSB/LSB, all offsets, inverted   B2 UART 8N1/7E1/7N1/8N2
    B3 Manchester / NRZI   B4 base64/base32/hex/binary text   B5 HDLC/AX.25
    B6 POCSAG pager   B7 embedded files (PNG/JPEG/ZIP/PDF...)   B8 bits-as-image/QR

MULTIPLE CHANNELS
  Every signal in the capture is analysed separately (up to --max-signals,
  default 12). A channel table shows frequency, modulation and content
  (speech / music / data / tones / noise); the channel that differs from the
  rest (e.g. one voice among music stations) is marked ODD ONE OUT and
  promoted. Clear speech is transcribed (Whisper if installed, otherwise
  offline pocketsphinx: pip install pocketsphinx) and spoken flags such as
  "d u c t f opening curly brace ..." are rebuilt into DUCTF{...}.
  Use --channels to analyse only given frequencies.

GRCON25 CTF WRITE-UP (N. Rogers) - how each published solution maps onto the tool
  Signal ID 1 (CW, APRS, DTMF, M17)
    CW via USB -> sox -> multimon-ng MORSE_CW   USB tone audio -> sox -> multimon-ng MORSE_CW
    APRS AFSK1200 (direwolf / multimon-ng)      NBFM audio -> direwolf AND multimon-ng AFSK1200
    DTMF via USB/LSB -> multimon-ng DTMF        DSB-SC detected (squaring line) -> USB audio ->
                                                multimon-ng DTMF, repeating sequence reported
    M17 voice + SMS (SDRAngel / GNU Radio)      M17 identified (4-FSK 4800 Bd, exact sync words on
                                                the 40 ms grid, frame types) -> m17-demod (voice
                                                WAV + packet/SMS text) when installed
  Signal ID 2 (AM-LSB, WBFM+RDS+SCA, AM, DSB-SC, NBFM)
    LSB/USB, AM envelope, NBFM                  SSB / AM / FM demods + audio scenarios
    DSB-SC (Costas loop)                        squaring-line detection + sideband reception
    WBFM: L+R audio, RDS 57 kHz, SCA 67 kHz     WBFM audio, RDS decoder, FM-multiplex subcarrier
                                                scan (SCA, TV SAP) -> NBFM -> audio scenarios
  ATSC                                          8VSB pilot detection -> generated gr-dtv atsc_rx.py
                                                -> .ts (start-up garbage trimmed) ->
                                                `--file x.ts`: ffmpeg extracts every audio track
                                                uncompressed + video frames ->
    track 1: sped-up CW, 17.5 kHz NBFM reversed   Morse (any speed), audio-subcarrier scan ->
             speech                                squelched NBFM -> reversed/inverted variants
                                                   -> transcription picks the one that reads
    track 2: 17.5 kHz 2FSK ~40 sps -> ASCII        subcarrier -> FSK bits -> ASCII decoders
    video: text on screen                          tesseract OCR on frames
  NTSC / PAL                                    analog-TV raster, FM-multiplex SAP scan,
                                                spectrum-inverted speech variant, OCR +
                                                text transforms (ROT13 / Morse / reversed)
  Radiant (2FSK 1800/2400 Hz, 200 Bd file)      generic AFSK -> bits -> carved file ->
                                                zbarimg (QR), strings, steghide

DEPENDENCIES
  python3, numpy, GNU Radio 3.10 (gr-dtv, osmosdr optional)
  sudo apt install sox multimon-ng direwolf ffmpeg zbar-tools steghide tesseract-ocr
  pip install pocketsphinx          (offline speech-to-text; Whisper used if installed)
  m17-demod: build github.com/mobilinkd/m17-cxx-demod (needs libcodec2-dev,
             libboost-program-options-dev) and put it on PATH
  Missing tools are reported; everything else still runs.

USAGE
  python3 sdrflag.py --file capture.cfile --samp-rate 2e6 [--freq 433.92e6]
  python3 sdrflag.py --file sigid-1.sigmf-data --format fc32 --samp-rate 960e3
  python3 sdrflag.py --file atsc.ts                       # transport stream / media
  python3 sdrflag.py --file dump.iq --format fc32 --samp-rate 882e3 --channels -160e3,180e3
  python3 sdrflag.py --file recording.wav            # rate from header
  python3 sdrflag.py --scan 420e6 450e6 --samp-rate 2.4e6 --gain 30 --dwell 15
  python3 sdrflag.py --live --freq 145.8e6 --samp-rate 1e6 --dwell 120

Output goes to ./ctf_out/<timestamp>/ : report.md, report.json, and one
folder per signal with waterfall PNGs, WAVs, images, decoded text and bits.

Needs modulation_id.py and ctf_decoders.py in the same folder. GNU Radio
is used for SDR access, file reading and DVB-T decoding; analysis is numpy.
"""

import argparse
import datetime
import re
import json
import os

import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ctf_decoders as D                    # noqa: E402
import ctf_external as X                    # noqa: E402
import modulation_id as MID                 # noqa: E402
from ctf_decoders import Result             # noqa: E402

EPS = 1e-20
AUDIO_FS = 48000.0


# =============================================================================
#  Signal discovery and channelisation
# =============================================================================

def psd_stack(x, fs, nfft, max_seg=400):
    nfft = int(min(nfft, len(x)))
    nfft = 1 << int(np.floor(np.log2(max(nfft, 64))))
    win = np.hanning(nfft)
    nseg = max(1, min(max_seg, (len(x) - nfft) // (nfft // 2) + 1))
    starts = np.linspace(0, len(x) - nfft, nseg).astype(int)
    P = np.empty((nseg, nfft))
    for i, s in enumerate(starts):
        P[i] = np.abs(np.fft.fft(x[s:s + nfft] * win)) ** 2
    P = np.fft.fftshift(P, axes=1) / np.sum(win ** 2)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs))
    return f, P


def _split_valleys(snr, a, b, out, depth_db=20.0, floor=4.0):
    """Recursively split [a, b) wherever the spectrum drops to (near) the noise
    floor AND at least `depth_db` below the peaks on both sides: two stations
    side by side become two regions."""
    if b - a >= 8:
        seg = snr[a + 2:b - 2]
        i = a + 2 + int(np.argmin(seg))
        lm, rm = snr[a:i].max(), snr[i:b].max()
        if snr[i] < floor and snr[i] < min(lm, rm) * 10 ** (-depth_db / 10):
            _split_valleys(snr, a, i, out, depth_db, floor)
            _split_valleys(snr, i, b, out, depth_db, floor)
            return out
    out.append([a, b])
    return out


def _same_signal(x, fs, r1, r2):
    """Are two neighbouring spectral regions one signal (the two tones of an
    FSK transmitter) or two independent stations?

    FSK lobes take turns: each lobe on its own switches on and off at the
    symbol rate, the two are strongly anti-correlated in time, and their sum
    is steady. Independent stations are uncorrelated, and a lobe that is
    steady by itself (a complete signal) is not half of anything. Testing only
    the combined envelope is not enough: a strong constant-envelope signal
    hides a weaker bursty neighbour."""
    bw1, bw2 = r1["bw"], r2["bw"]
    if max(bw1, bw2) > 3 * min(bw1, bw2):
        return False                               # FSK lobes have similar widths
    lo = min(r1["fc"] - bw1 / 2, r2["fc"] - bw2 / 2)
    hi = max(r1["fc"] + bw1 / 2, r2["fc"] + bw2 / 2)
    span = hi - lo
    n = int(min(len(x), max(0.5 * fs, 1 << 17), 1 << 21))
    fso = min(fs, max(4 * span, 8000.0))
    x0 = x[:n]
    k = int(n * fso / fs) // 20
    pw = []
    for r in (r1, r2):
        c = channelize(x0, fs, r["fc"], 0.5 * r["bw"], fso)
        c = c[k:len(c) - k]
        if len(c) < 256:
            return False
        # smooth over ~ one symbol at most: a lobe of width B carries <= B symbols/s
        pw.append(D.movavg(np.abs(c) ** 2, max(1, int(fso / (2 * min(bw1, bw2))))))
    p1, p2 = pw
    tot = p1 + p2
    on = tot > 0.3 * np.percentile(tot, 95)        # active periods only (bursts)
    if on.sum() < 128:
        return False
    p1, p2, tot = p1[on], p2[on], tot[on]
    cv = lambda v: float(np.std(v) / (np.mean(v) + EPS))
    if min(cv(p1), cv(p2)) < 0.3:
        return False                               # a lobe is steady on its own
    corr = float(np.corrcoef(p1, p2)[0, 1])
    return corr < -0.5 and cv(tot) < 0.35


def discover_signals(x, fs, max_signals=12, min_snr_db=8.0):
    """Find every signal (channel) in the capture.

    Uses the mean spectrum (continuous signals) and the max-hold spectrum
    (bursts), splits regions at empty valleys so neighbouring stations stay
    separate, and only re-joins neighbours that are provably one signal
    (FSK lobes, by envelope anti-correlation)."""
    nfft = int(np.clip(1 << int(round(np.log2(fs / 250.0))), 1024, 32768))
    nfft = min(nfft, 1 << int(np.floor(np.log2(max(len(x) // 8, 1024)))))
    f, P = psd_stack(x, fs, nfft)
    df = f[1] - f[0]
    mean = P.mean(axis=0)
    mx = P.max(axis=0)
    ms, xs = D.movavg(mean, 5), D.movavg(mx, 5)
    nm, nx = np.percentile(ms, 3), np.percentile(xs, 3)
    # SNR spectrum: max-hold needs 10 dB more to count (noise peaks are higher)
    snr = np.maximum(ms / (nm + EPS), xs / (nx * 10 + EPS))
    v, l = D.runs_of((snr > 10 ** (min_snr_db / 10)).astype(np.int8))
    regions, pos = [], 0
    for vi, li in zip(v, l):
        if vi:
            _split_valleys(snr, pos, pos + li, regions)
        pos += li
    if not regions:
        return [], (f, mean)
    regions.sort()
    # glue fragments separated by a couple of bins
    glued = [regions[0]]
    for a, b in regions[1:]:
        if a - glued[-1][1] <= 3 and snr[glued[-1][1]:a].min(initial=np.inf) >= 2:
            glued[-1][1] = b
        else:
            glued.append([a, b])

    def describe(a, b):
        idx = np.arange(a, b)
        w = np.clip(mx[idx] - nx, 0, None) + np.clip(mean[idx] - nm, 0, None)
        if w.sum() <= 0:
            return None
        return dict(fc=float(np.sum(f[idx] * w) / w.sum()), bw=float(max((b - a) * df, 2 * df)),
                    power=float(np.sum(mean[idx] - nm)),
                    snr_db=float(10 * np.log10(mx[idx].max() / (nm + EPS))),
                    duty=float(np.mean(P[:, idx].sum(axis=1) > 3 * nm * len(idx))), a=a, b=b)

    sigs = [d for d in (describe(a, b) for a, b in glued) if d]
    # re-join neighbours that are one signal: sidelobes/spurs (much weaker and
    # close) and FSK lobes (similar power, constant envelope together)
    merged = sigs
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i in range(len(merged) - 1):
            p_, s_ = merged[i], merged[i + 1]
            gap = (s_["a"] - p_["b"]) * df
            if gap > 1.5 * max(s_["bw"], p_["bw"]):
                continue
            ratio = 10 * np.log10((max(p_["power"], s_["power"]) + EPS) / (min(p_["power"], s_["power"]) + EPS))
            strong = p_ if p_["power"] >= s_["power"] else s_
            weak = s_ if strong is p_ else p_
            sidelobe = 15 <= ratio < 30 and abs(weak["fc"] - strong["fc"]) <= 2.5 * strong["bw"]
            if sidelobe or (ratio < 10 and _same_signal(x, fs, p_, s_)):
                d = describe(p_["a"], s_["b"])
                if d:
                    if sidelobe:       # keep the main lobe's centre and power profile
                        d["fc"] = strong["fc"]
                    merged = merged[:i] + [d] + merged[i + 2:]
                    changed = True
                    break
    out = []
    for s_ in merged:
        if abs(s_["fc"]) < 2 * df and s_["bw"] <= 4 * df:
            continue                                   # SDR DC spike
        # drop spurs/sidelobes: >30 dB below a strong neighbour within 3 widths
        spur = any(o is not s_ and abs(o["fc"] - s_["fc"]) < 3 * max(o["bw"], s_["bw"]) and
                   o["power"] > 1000 * s_["power"] for o in merged)
        if not spur:
            out.append({k: v_ for k, v_ in s_.items() if k not in ("a", "b")})
    out.sort(key=lambda s_: -s_["power"])
    return out[:max_signals], (f, mean)


def channelize(x, fs, fc, cutoff, fs_out, chunk=1 << 20, ov=16384):
    """Mix down by fc, low-pass to `cutoff`, resample to fs_out (chunked)."""
    fs_out = min(fs_out, fs)
    ratio = fs / fs_out
    n_out = int(len(x) / ratio)
    out = np.empty(n_out, np.complex64)
    pos = 0
    while pos < len(x):
        a = max(0, pos - ov)
        b = min(len(x), pos + chunk + ov)
        t = np.arange(a, b) / fs
        y = x[a:b].astype(np.complex128) * np.exp(-2j * np.pi * fc * t)
        y = D._lp_complex(y, fs, min(cutoff, 0.45 * fs_out if ratio > 1 else fs / 2))
        e = min(len(x), pos + chunk)
        k0, k1 = int(np.ceil(pos / ratio)), min(n_out, int(np.ceil(e / ratio)))
        if k1 > k0:
            tt = np.arange(k0, k1) * ratio - a
            out[k0:k1] = np.interp(tt, np.arange(len(y)), y.real) + 1j * np.interp(tt, np.arange(len(y)), y.imag)
        pos = e
    return out


# =============================================================================
#  RF-level scenario testers
# =============================================================================

OFDM_TABLE = [
    # (name, Tu seconds)
    ("DVB-T 8 MHz 2k", 224e-6), ("DVB-T 8 MHz 4k", 448e-6), ("DVB-T 8 MHz 8k", 896e-6),
    ("DVB-T 7 MHz 2k", 256e-6), ("DVB-T 7 MHz 4k", 512e-6), ("DVB-T 7 MHz 8k", 1024e-6),
    ("DVB-T 6 MHz 2k", 2048 * 7 / 48e6), ("DVB-T 6 MHz 8k", 8192 * 7 / 48e6),
    ("DVB-T2 8 MHz 1k", 112e-6), ("DVB-T2 8 MHz 16k", 1792e-6), ("DVB-T2 8 MHz 32k", 3584e-6),
    ("DAB mode I", 1e-3), ("DAB mode II", 250e-6), ("DAB mode III", 125e-6), ("DAB mode IV", 500e-6),
    ("ISDB-T mode 1", 252e-6), ("ISDB-T mode 3", 1008e-6),
    ("LTE", 1 / 15e3), ("Wi-Fi 802.11a/g/n", 3.2e-6),
]


def ofdm_detect(x, fs, bw):
    """Detect OFDM and identify the standard.

    Each known standard is tested as a hypothesis: the cyclic prefix gives an
    autocorrelation peak at the useful-symbol lag Tu, and pilots (DVB-T
    continual/scattered pilots) give peaks at the symbol period Ts and 4*Ts,
    which also reveal the guard interval. Returns a dict or None.
    """
    n = min(len(x), 1 << 21)
    s = x[:n].astype(np.complex128)
    s -= s.mean()
    R = np.fft.ifft(np.abs(np.fft.fft(s, 2 * n)) ** 2)[:n]
    R = np.abs(R) / (np.abs(R[0]) + EPS)
    lo = int(max(16, 8 * fs / max(bw, 1.0), 2e-6 * fs))

    def peak(L):
        k = int(round(L))
        if k - 3 < lo or k + 3 >= n:
            return 0.0, 0.0
        v = R[k - 2:k + 3].max()
        nb = R[int(0.9 * L):int(1.1 * L)]
        return float(v), float(v / (np.median(nb) + EPS))

    best = None
    for name, tu in OFDM_TABLE:
        v, c = peak(tu * fs)
        if c < 4 or v < 0.01:
            continue
        g_best = (0.0, None)
        for g in (1 / 4, 1 / 8, 1 / 16, 1 / 32):
            ts = tu * (1 + g) * fs
            gc = max(peak(ts)[1], peak(4 * ts)[1])
            if gc > g_best[0]:
                g_best = (gc, g)
        if best is None or c > best["contrast"]:
            best = dict(Tu=tu, Nu_capture=tu * fs, corr=v, contrast=c, standard=name,
                        g=g_best[1] if g_best[0] > 4 else None, guard_contrast=g_best[0])
    if best is None:
        # unknown OFDM: strongest autocorrelation peak
        hi = int(min(n // 6, 5e-3 * fs))
        if hi <= lo + 8:
            return None
        k = lo + int(np.argmax(R[lo:hi]))
        v, c = peak(k)
        if c < 8 or v < 0.01:
            return None
        best = dict(Tu=k / fs, Nu_capture=float(k), corr=v, contrast=c, standard=None, g=None,
                    guard_contrast=0.0)
    if best["g"] is None:
        # no pilots: fold the CP correlation over candidate symbol periods
        Nu = int(round(best["Nu_capture"]))
        c = s[:-Nu] * np.conj(s[Nu:])
        fb = (0.0, None)
        for g in (1 / 4, 1 / 8, 1 / 16, 1 / 32):
            Ng = max(1, int(round(Nu * g)))
            m = np.abs(D.movavg(c, Ng))
            Ts = Nu * (1 + g)
            nsym = int(len(m) / Ts) - 1
            if nsym < 8:
                continue
            nb = int(round(Ts))
            prof = np.zeros(nb)
            for q in range(nsym):
                st = int(round(q * Ts))
                if st + nb <= len(m):
                    prof += m[st:st + nb]
            cst = prof.max() / (np.median(prof) + EPS)
            if cst > fb[0]:
                fb = (cst, g)
        best["g"], best["guard_contrast"] = fb[1], fb[0]
    g = best["g"]
    best["guard"] = ("1/%d" % round(1 / g)) if g else None
    return best


DVBT_RX_TEMPLATE = r'''#!/usr/bin/env python3
"""DVB-T receiver generated by sdrflag.py (gr-dtv, GNU Radio 3.10).

Input : {iq_name}  (complex64 I/Q, {fs:.0f} sps, signal centred at {offset:+.0f} Hz)
Output: dvbt_<constellation>_<rate>.ts  (MPEG transport stream)
Detected: {mode} mode, guard {guard}, {chan_mhz} MHz channel

Constellation and code rate are carried in the TPS and are not auto-detected
here, so by default every combination is tried; a combination is accepted
when the output TS has valid 0x47 sync bytes every 188 bytes.
Watch the result with:  ffplay dvbt_*.ts   or extract frames:
  ffmpeg -i dvbt_64qam_C2_3.ts -vf fps=1 frame_%03d.png
"""
import itertools, os, sys
from gnuradio import gr, blocks, dtv, fft, filter
from gnuradio.fft import window

IQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "{iq_name}")
FS = {fs!r}
OFFSET = {offset!r}
FE = {fe!r}                 # DVB-T elementary sample rate for this channel width
MODE = dtv.{tmode}
FFT_LEN, PAYLOAD, OCCUPIED = {fft_len}, {payload}, {occupied}
GI = dtv.{gi_enum}
CP = FFT_LEN // {gi_div}


class rx(gr.top_block):
    def __init__(self, const, rate, out):
        gr.top_block.__init__(self)
        src = blocks.file_source(gr.sizeof_gr_complex, IQ, False)
        rot = blocks.rotator_cc(-2 * 3.141592653589793 * OFFSET / FS)
        chain = [src, rot]
        if abs(FS - FE) > 1:
            chain.append(filter.mmse_resampler_cc(0, FS / FE))
        acq = dtv.dvbt_ofdm_sym_acquisition(1, FFT_LEN, OCCUPIED, CP, 30)
        f = fft.fft_vcc(FFT_LEN, True, window.rectangular(FFT_LEN), True, 1)
        ref = dtv.dvbt_demod_reference_signals(gr.sizeof_gr_complex, FFT_LEN, PAYLOAD, const, dtv.NH,
                                               rate, rate, GI, MODE, 1, 0)
        demap = dtv.dvbt_demap(PAYLOAD, const, dtv.NH, MODE, 1)
        sdi = dtv.dvbt_symbol_inner_interleaver(PAYLOAD, MODE, 0)
        bdi = dtv.dvbt_bit_inner_deinterleaver(PAYLOAD, const, dtv.NH, MODE)
        v2s = blocks.vector_to_stream(gr.sizeof_char, PAYLOAD)
        vit = dtv.dvbt_viterbi_decoder(const, dtv.NH, rate, 768)
        cdi = dtv.dvbt_convolutional_deinterleaver(136, 12, 17)
        rs = dtv.dvbt_reed_solomon_dec(2, 8, 0x11d, 255, 239, 8, 51, 8)
        des = dtv.dvbt_energy_descramble(8)
        snk = blocks.file_sink(gr.sizeof_char, out, False)
        snk.set_unbuffered(False)
        self.connect(*(chain + [acq, f, ref, demap, sdi, bdi, v2s, vit, cdi, rs, des, snk]))


def ts_ok(path):
    """Fraction of packets whose PID is common and whose continuity counter
    follows the previous packet of that PID. Garbage scores ~0."""
    try:
        d = open(path, "rb").read()
    except OSError:
        return 0.0
    n = len(d) // 188
    if n < 50:
        return 0.0
    last, good, pids = {{}}, 0, {{}}
    for i in range(n):
        p = d[i * 188:(i + 1) * 188]
        if p[0] != 0x47:
            continue
        pid = ((p[1] & 0x1F) << 8) | p[2]
        cc = p[3] & 0x0F
        pids[pid] = pids.get(pid, 0) + 1
        if pid in last and (last[pid] + 1) % 16 == cc:
            good += 1
        last[pid] = cc
    top = sum(sorted(pids.values())[-8:]) / n
    return min(1.0, good / n) * top


def ts_strings(path, flag_re=r"(?i)[a-z0-9_]{{2,12}}\{{[^{{}}\s]{{3,100}}\}}"):
    import re
    d = open(path, "rb").read()
    payload = b"".join(d[i + 4:i + 188] for i in range(0, len(d) - 187, 188))
    flags = sorted(set(re.findall(flag_re, payload.decode("latin-1"))))
    for magic, ext, end in ((b"\\xff\\xd8\\xff", "jpg", b"\\xff\\xd9"), (b"\\x89PNG", "png", b"IEND")):
        o = payload.find(magic)
        if o >= 0:
            e = payload.find(end, o)
            fn = os.path.splitext(path)[0] + "_carved." + ext
            open(fn, "wb").write(payload[o:(e + len(end) + (4 if ext == "png" else 0)) if e > 0 else None])
            print("   carved", ext.upper(), "->", fn)
    strs = re.findall(rb"[ -~]{{8,}}", payload)
    return flags, sorted(set(strs), key=lambda z: -strs.count(z))[:10]


consts = {{"qpsk": dtv.MOD_QPSK, "16qam": dtv.MOD_16QAM, "64qam": dtv.MOD_64QAM}}
rates = {{"C1_2": dtv.C1_2, "C2_3": dtv.C2_3, "C3_4": dtv.C3_4, "C5_6": dtv.C5_6, "C7_8": dtv.C7_8}}
want_c = sys.argv[1] if len(sys.argv) > 1 else None
want_r = sys.argv[2] if len(sys.argv) > 2 else None
for (cn, c), (rn, r) in itertools.product(consts.items(), rates.items()):
    if (want_c and cn != want_c) or (want_r and rn != want_r):
        continue
    out = "dvbt_%s_%s.ts" % (cn, rn)
    print("trying", cn, rn, "...", flush=True)
    tb = rx(c, r, out)
    tb.run()
    q = ts_ok(out)
    print("   TS sync quality %.0f%%" % (100 * q), flush=True)
    if q > 0.5:
        print("SUCCESS ->", out)
        flags, strs = ts_strings(out)
        for f_ in flags:
            print("   FLAG in transport stream:", f_)
        for s_ in strs[:5]:
            print("   text:", s_[:100])
        print("   video/images: ffplay %s   |   ffmpeg -i %s -vf fps=1 frame_%%03d.png" % (out, out))
        break
    os.remove(out)
else:
    print("No combination gave a valid transport stream.")
'''

DVBT_PARAMS = {
    "2k": dict(fft_len=2048, payload=1512, occupied=1705, tmode="T2k"),
    "8k": dict(fft_len=8192, payload=6048, occupied=6817, tmode="T8k"),
}


def scenario_ofdm(x, fs, sig, outdir):
    res = []
    if sig["bw"] < 0.3e6:
        return res
    xs = channelize(x[: int(min(len(x), 4 * 2 ** 20))], fs, sig["fc"], fs / 2, fs)
    det = ofdm_detect(xs, fs, sig["bw"])
    if not det:
        return res
    std = det["standard"]
    summ = "OFDM: useful symbol %.1f us, CP corr %.3f (x%.0f above floor), guard %s" % (
        det["Tu"] * 1e6, det["corr"], det["contrast"], det["guard"])
    if std and std.startswith("DVB-T ") and det["guard"]:
        mhz = int(std.split()[1])
        mode = std.split()[-1]
        fe = mhz * 1e6 * 8 / 7
        files = []
        if mode in DVBT_PARAMS:
            iq_name = "dvbt_capture.cfile"
            # store the signal (offset preserved) for the generated receiver
            x[: int(min(len(x), 30 * fs))].astype(np.complex64).tofile(os.path.join(outdir, iq_name))
            p = dict(DVBT_PARAMS[mode])
            gi_div = int(det["guard"].split("/")[1])
            code = DVBT_RX_TEMPLATE.format(iq_name=iq_name, fs=float(fs), offset=float(sig["fc"]),
                                           mode=mode, guard=det["guard"], chan_mhz=mhz, fe=fe,
                                           gi_enum="GI_1_%d" % gi_div, gi_div=gi_div, **p)
            rxp = os.path.join(outdir, "dvbt_rx.py")
            open(rxp, "w").write(code)
            files = [rxp, os.path.join(outdir, iq_name)]
        res.append(Result("Digital TV: %s, guard %s" % (std, det["guard"]), 0.95,
                          summ + ". Run dvbt_rx.py in the signal folder (python3 dvbt_rx.py) to get "
                          "a .ts, then ffplay / ffmpeg it for the picture.", files=files, details=det))
    elif std:
        res.append(Result("OFDM: %s" % std, 0.85, summ + ". Use a dedicated decoder "
                          "(welle.io for DAB, gr-dtv / gr-dvbt2 / srsRAN for others).", details=det))
    else:
        res.append(Result("OFDM (unknown standard)", 0.6, summ, details=det))
    return res


ATSC_SYM = 4.5e6 / 286 * 684           # 10.762 Msym/s
ATSC_RX_TEMPLATE = r'''#!/usr/bin/env python3
"""ATSC (8VSB) receiver generated by sdrflag.py (gr-dtv atsc_rx).

Input : {iq_name}  (complex64, {fs:.0f} sps, channel centre at {offset:+.0f} Hz)
Output: atsc.ts  (MPEG transport stream). Then, as in the GRCon25 write-up:
  ffprobe atsc.ts ; ffmpeg -i atsc.ts -map 0:1 track1audio.wav  (uncompressed!)
  or simply:  python3 sdrflag.py --file atsc.ts
"""
import os
from gnuradio import gr, blocks, dtv

HERE = os.path.dirname(os.path.abspath(__file__))
FS, OFFSET = {fs!r}, {offset!r}

tb = gr.top_block()
src = blocks.file_source(gr.sizeof_gr_complex, os.path.join(HERE, "{iq_name}"), False)
rot = blocks.rotator_cc(-2 * 3.141592653589793 * OFFSET / FS)
rx = dtv.atsc_rx(FS, 1.5)
snk = blocks.file_sink(gr.sizeof_char, os.path.join(HERE, "atsc.ts"), False)
tb.connect(src, rot, rx, snk)
tb.run()
# The receiver needs ~0.5 s to lock; packets before that are garbage (sync
# bytes are rewritten, so they look fine). Keep the stream from the point
# where continuity counters run consistently for 200 packets.
d = open(os.path.join(HERE, "atsc.ts"), "rb").read()
n = len(d) // 188
last, good = {{}}, []
for i in range(n):
    p = d[i * 188:(i + 1) * 188]
    pid = ((p[1] & 0x1F) << 8) | p[2]
    cc = p[3] & 15
    good.append(pid == 0x1FFF or (pid in last and (last[pid] + 1) % 16 == cc))
    last[pid] = cc
start = next((i for i in range(n - 200) if sum(good[i:i + 200]) > 180), None)
if start is None:
    print("no consistent transport stream found (no lock?)")
else:
    open(os.path.join(HERE, "atsc_clean.ts"), "wb").write(d[start * 188:])
    print("wrote atsc_clean.ts: %d packets after lock (dropped %d during acquisition)" % (n - start, start))
    print("next: python3 sdrflag.py --file", os.path.join(HERE, "atsc_clean.ts"))
'''


def scenario_atsc(x, fs, sig, outdir):
    """ATSC 8VSB: ~5.4 MHz flat spectrum with a pilot line 309.44 kHz above the
    lower channel edge (i.e. ~2.69 MHz below the channel centre)."""
    res = []
    if sig["bw"] < 4e6 or fs < 6e6:
        return res
    n = 1 << 16
    seg = x[: n * 16]
    P = np.fft.fftshift(np.mean(np.abs(np.fft.fft(seg[:len(seg) // n * n].reshape(-1, n) *
                                                    np.hanning(n), axis=1)) ** 2, axis=0))
    f = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs))
    lo_edge = sig["fc"] - sig["bw"] / 2
    pil_exp = sig["fc"] - 2.690559e6     # 3 MHz - 309.44 kHz below centre
    win = np.abs(f - pil_exp) < 150e3
    if not win.any():
        return res
    i = np.flatnonzero(win)[np.argmax(P[win])]
    plateau = np.median(P[(f > lo_edge + 1e6) & (f < sig["fc"] + 2e6)]) + EPS
    pdb = 10 * np.log10(P[i] / plateau)
    if pdb < 8:
        return res
    centre = f[i] + 2.690559e6            # channel centre implied by the pilot
    iq_name = "atsc_capture.cfile"
    x[: int(min(len(x), 20 * fs))].astype(np.complex64).tofile(os.path.join(outdir, iq_name))
    rxp = os.path.join(outdir, "atsc_rx.py")
    open(rxp, "w").write(ATSC_RX_TEMPLATE.format(iq_name=iq_name, fs=float(fs), offset=float(centre)))
    res.append(Result("Digital TV: ATSC 8VSB", 0.95,
                      "pilot %.1f dB above the 8VSB plateau at %+.3f MHz -> channel centre %+.3f MHz. Run "
                      "atsc_rx.py in the signal folder to get atsc.ts, then sdrflag.py --file atsc.ts "
                      "(ffmpeg extracts every audio track and frames)" % (pdb, f[i] / 1e6, centre / 1e6),
                      files=[rxp]))
    return res


def scenario_analog_tv(x, fs, sig, outdir):
    """Line-rate raster of the AM envelope (PAL 15625 Hz / NTSC 15734 Hz / custom)."""
    res = []
    if sig["bw"] < 1e6 or fs < 2e6:
        return res
    xs = channelize(x[: int(min(len(x), 0.25 * fs))], fs, sig["fc"], sig["bw"] * 0.6, fs)
    env = np.abs(xs)
    P, st = D.line_period(env, fs, 40e-6, 2e-3)
    if P is None or st < 0.3:
        return res
    per = P / fs
    name = "raster video"
    if abs(per - 64e-6) / 64e-6 < 0.01:
        name = "analog TV (PAL/SECAM, 625 lines)"
    elif abs(per - 63.556e-6) / 63.556e-6 < 0.01:
        name = "analog TV (NTSC, 525 lines)"
    img, Pr = D.raster(-env, fs, P, width=720, max_rows=1250)
    if img is None:
        return res
    p = D.write_png(os.path.join(outdir, "tv_raster.png"), D.to_u8(img))
    res.append(Result("Video: %s" % name, min(0.95, 0.4 + st),
                      "line period %.2f us, %d lines rendered (negative-modulation shown as white)" %
                      (Pr / fs * 1e6, len(img)), files=[p]))
    return res


def envelope_gate(ch, fs, span):
    """Multi-tone paintings have a strongly beating envelope; FM/FSK do not."""
    env = np.abs(D.movavg(ch, max(1, int(fs / (2 * max(span, 1.0))))))
    slow = D.movavg(env ** 2, max(1, int(0.02 * fs)))
    on = slow > 0.3 * np.percentile(slow, 95)        # active periods, all samples
    if on.sum() < 100:
        return 0.0
    cv = float(np.std(env[on]) / (np.mean(env[on]) + EPS))
    return float(np.clip((cv - 0.2) / 0.2, 0, 1))


def scenario_painting(ch, fs_ch, outdir, label, bw=None):
    S, f = D.save_spectrogram(os.path.join(outdir, "waterfall.png"), ch, fs_ch)
    ps = D.painting_score(S) * envelope_gate(ch, fs_ch, bw or fs_ch / 4)
    sc = float(np.clip(ps, 0, 1)) * 0.95
    return [Result("%s: spectrum painting (image in waterfall)" % label, sc,
                   "painting score %.2f (multi-tone pixels, 0 = ordinary modulation). "
                   "Always eyeball waterfall.png" % ps,
                   files=[os.path.join(outdir, "waterfall.png")])], ps


def _repeated_phrase(text, minlen=8):
    """Length of the longest substring that occurs at least twice (beacons repeat)."""
    t = re.sub(r"\s+", " ", text)
    best = 0
    for L in range(minlen, min(60, len(t) // 2) + 1, 2):
        seen = set()
        hit = False
        for i in range(0, len(t) - L):
            w = t[i:i + L]
            if w in seen:
                hit = True
                break
            seen.add(w)
        if not hit:
            break
        best = L
    return best


def morse_text_quality(text):
    """0..1: does multimon-ng's MORSE_CW output look like a real message?
    It prints letters for any audio; noise and periodic signals give junk
    like 'EEEEEE EEEEEE' or '5555<ERR_8>'."""
    if len(re.findall(r"\[0x[0-9A-F]{2}\]|<ERR_\d+>", text)) > 2:
        return 0.0                  # raw bytes / decode errors: not Morse
    t = re.sub(r"\s+", " ", text).strip()
    chars = [c for c in t if c.isalnum()]
    if len(chars) < 8 or len(chars) < 0.7 * len(t.replace(" ", "")):
        return 0.0
    if len(set(chars)) < 6 or max(chars.count(c) for c in set(chars)) / len(chars) > 0.35:
        return 0.0
    words = bool(re.search(r"(?:^| )(CQ|DE|THIS IS|FLAG|KEY|TEST|QRZ|[A-Z]{1,2}[0-9][A-Z]{1,3})(?= |$)", t))
    if D.find_flags(t) or words:
        return 0.92
    return 0.5 if _repeated_phrase(t) >= 10 else 0.3   # repetition alone: DTMF bursts repeat too


def scenario_cw(ch, fs_ch, label, outdir=None, bw=None):
    res = []
    env = D.movavg(np.abs(ch), int(0.004 * fs_ch))
    if env.max() <= 0 or np.std(env) / (np.mean(env) + EPS) < 0.3:
        return res
    text, sc, wpm = D.morse_decode_mask(env > D.otsu(env), fs_ch)
    if sc > 0.2:
        res.append(Result("%s: CW Morse (keyed carrier)" % label, sc, "%.0f WPM: %s" % (wpm, text[:80]), text=text))
    # GQRX-style: USB receiver tuned 700 Hz below the carrier -> audio tone,
    # then sox -> multimon-ng -a MORSE_CW (the reference decoder)
    if X.have("multimon") and (bw is None or bw < 5000):
        t = np.arange(len(ch)) / fs_ch
        tone = np.real(D._lp_complex(ch, fs_ch, 1500) * np.exp(2j * np.pi * 700 * t))
        a = D.resample(tone, fs_ch, AUDIO_FS)
        mm = X.multimon(a, AUDIO_FS, ["MORSE_CW"]) or {}
        mt = " ".join(" ".join(v) for v in mm.values()).strip()
        q = morse_text_quality(mt) if mt else 0.0
        if q > 0:
            files = []
            if outdir:
                files = [D.write_wav(os.path.join(outdir, "%s_CW_usb_700Hz.wav" % label.replace(" ", "_")), a, AUDIO_FS)]
            res.append(Result("%s: CW Morse (multimon-ng MORSE_CW)" % label, q,
                              "USB audio (700 Hz tone): %s" % re.sub(r"\s+", " ", mt)[:120],
                              text=re.sub(r"\s+", " ", mt), files=files))
    return res


def burst_bits(ch, fs, b, reestimate=False):
    """Recover the symbol stream of one burst reported by modulation_id."""
    T = b.get("samples_per_symbol")
    if not T or T < 2:
        return None
    a = int(b["start_s"] * fs)
    e = a + int(b["duration_ms"] / 1000 * fs)
    seg = ch[max(0, a):e].astype(np.complex128)
    if len(seg) < 8 * T:
        return None
    t = np.arange(len(seg)) / fs
    seg = seg * np.exp(-2j * np.pi * (b.get("carrier_offset_hz") or 0) * t)
    bw = b.get("occupied_bw_hz") or fs / 4
    rs = fs / T
    dev = max([abs(v) for v in (b.get("fsk_levels_hz") or [0])])
    seg = D._lp_complex(seg, fs, min(fs / 2, max(0.65 * bw, 1.5 * rs, dev + rs)))
    w = max(1, int(T / 4))
    fam = b["family"]
    if fam == "ASK":
        env = np.abs(D.movavg(seg, w))
        lev = (env > 0.5 * (np.percentile(env, 95) + np.percentile(env, 5))).astype(np.int8)
        bps = 1
    elif fam == "FSK":
        fi = D.inst_freq(seg, fs, w)
        lv = np.asarray(b.get("fsk_levels_hz") or [-1, 1], float)
        mids = 0.5 * (lv[1:] + lv[:-1])
        lev = np.searchsorted(mids, fi).astype(np.int8)
        bps = max(1, int(round(np.log2(len(lv)))))
    elif fam == "PSK":
        nsym = int(len(seg) / T) - 1
        best, off = -1, 0
        for o in np.linspace(0, T, 8, endpoint=False):
            idx = (o + np.arange(nsym) * T).astype(int)
            e_ = np.mean(np.abs(seg[idx]))
            if e_ > best:
                best, off = e_, o
        s = seg[(off + np.arange(nsym) * T).astype(int)]
        d = np.angle(s[1:] * np.conj(s[:-1]))
        M = 2 ** int(b.get("bits_per_symbol", 1))
        q = (np.round(d / (2 * np.pi / M)) % M).astype(int)
        return "".join(format(v, "0%db" % int(np.log2(M))) for v in q)
    else:
        return None
    v, l = D.runs_of(lev)
    if reestimate:
        T2, err2, v2, l2 = D.robust_unit(v, l, max(2, 0.3 * T))
        if T2 and err2 < 0.15 and 0.5 < T2 / T < 2:
            T = T2
    v, l = D.merge_short(v, l, max(1, int(0.35 * T)))
    u = np.clip(np.round(l / T).astype(int), 1, 100000)
    if bps == 1:
        return "".join(str(int(x)) * int(k) for x, k in zip(v, u))
    return "".join(format(int(x), "0%db" % bps) * int(k) for x, k in zip(v, u))


def scenario_digital(ch, fs_ch, outdir, label, flag_re):
    res = []
    rep = MID.analyze_capture(ch, fs_ch, None, max_bursts=4, max_gap_s=0.005)
    bursts = [b for b in rep.get("bursts", []) if b.get("family") in ("ASK", "FSK", "PSK")]
    if not bursts:
        return res, rep
    top = bursts[0]
    conf = {"high": 0.55, "medium": 0.4, "low": 0.2}.get(top.get("confidence"), 0.2)
    sr = top.get("symbol_rate")
    res.append(Result("%s: digital %s" % (label, top["modulation"]), conf,
                      "%s, %s, %d burst(s). URH: Modulation %s, Samples/Symbol %s (at %g sps)" %
                      (MID.fmt_baud(sr), (top.get("line_coding") or {}).get("coding", "?"),
                       rep.get("n_bursts_found", 0), top["urh"].get("Modulation"),
                       top["urh"].get("Samples/Symbol"), fs_ch), details=dict(modulation_id=MID.to_jsonable(top))))
    all_bits = []
    for i, b in enumerate(bursts):
        bits = burst_bits(ch, fs_ch, b)
        if bits and len(bits) >= 16:
            all_bits.append(bits)
            open(os.path.join(outdir, "burst%02d_bits.txt" % (i + 1)), "w").write(bits)
    ask = [b for b in bursts if b["family"] == "ASK" and b.get("samples_per_symbol")]
    if ask and rep.get("n_bursts_found", 0) > 1:
        # OOK zeros longer than the burst gap split one message into many
        # bursts: rebuild the whole span as one stream (gaps = zeros)
        T = float(np.median([b["samples_per_symbol"] for b in ask]))
        span = dict(ask[0])
        allb = MID.analyze_capture(ch, fs_ch, None, max_bursts=10 ** 6, max_gap_s=0.005).get("bursts", [])
        st = min(b["start_s"] for b in allb)
        en = max(b["start_s"] + b["duration_ms"] / 1000 for b in allb)
        span.update(start_s=st, duration_ms=(en - st) * 1000, samples_per_symbol=T)
        if span["family"] == "ASK":
            bits = burst_bits(ch, fs_ch, span, reestimate=True)
            if bits and len(bits) >= 64:
                all_bits.insert(0, bits)
                open(os.path.join(outdir, "joined_bits.txt"), "w").write(bits)
    if not all_bits:
        return res, rep
    seen = set()
    for i, bits in enumerate(all_bits):
        for r in D.analyze_bits(bits, os.path.join(outdir, "burst%02d" % (i + 1)),
                                "%s burst %d" % (label, i + 1), flag_re):
            key = (r.name.split(":", 1)[-1], (r.text or "")[:60])
            if key in seen:
                continue
            seen.add(key)
            res.append(r)
    return res, rep


def scenario_m17(ch, fs_ch, outdir, label, flag_re):
    det = D.m17_detect(ch, fs_ch)
    if not det:
        return []
    c = det["counts"]
    summ = ("M17 4-FSK 4800 Bd: %d transmission(s), %d voice/stream frames (~%.0f s), %d packet frames "
            "(SMS/data), symbol levels %s" % (det["transmissions"], det["stream_frames"],
                                                det["stream_frames"] * 0.04, det["packet_frames"],
                                                det["symbol_levels"]))
    res = [Result("%s: M17 digital radio" % label, 0.93, summ, details=dict(m17=det, frame_counts=c))]
    disc = D.inst_freq(ch, fs_ch)
    env_ = np.abs(ch)
    p5_, p95_ = np.percentile(env_, [5, 95])
    on_ = env_ > 6 * p5_ if p95_ > 6 * p5_ else np.ones(len(env_), bool)   # continuous: all on
    disc = disc - np.median(disc[on_])
    raw_path = os.path.join(outdir, "m17_discriminator_48k_s16.raw")
    d48 = D.resample(disc, fs_ch, 48000.0)
    np.clip(d48 * 32768.0 / 48000.0, -32767, 32767).astype("<i2").tofile(raw_path)
    res[0].files.append(raw_path)
    out = X.m17_demod(disc, fs_ch, os.path.join(outdir, "m17_voice_8k.wav"))
    wav = None
    if out is not None:
        txt = out["text"]
        res.append(Result("%s: M17 decoded (m17-demod)" % label, 0.96,
                          "LSF/packet output: %s" % re.sub(r"\s+", " ", txt)[:150], text=txt,
                          files=[out["wav"]] if out["wav"] else []))
        wav = out["wav"]
    else:
        # built-in decoder: frame sync, de-scramble, de-interleave, Viterbi,
        # Codec2 3200 voice through c2dec (apt install codec2)
        bi = D.m17_decode(ch, fs_ch, os.path.join(outdir, "m17"))
        if bi and (bi["stream_frames"] or bi["lsf"] or bi["packets"]):
            calls = sorted(set("%s -> %s (type 0x%04x)" % (l_["src"], l_["dst"], l_["type"]) for l_ in bi["lsf"]))
            txt = "LSF: " + "; ".join(calls) if calls else "no LSF decoded"
            seen = []
            for kind, body in bi["packets"]:
                body = body.strip()
                printable = sum(32 <= ord(c_) < 127 for c_ in body) / max(1, len(body))
                if body and printable > 0.9 and (kind, body) not in seen:
                    seen.append((kind, body))
                    txt += "\nM17 %s: %s" % (kind, body)
            files = [f_ for f_ in (bi["voice_wav"], bi["c2_path"]) if f_]
            note = "" if bi["voice_wav"] else " Voice not rendered: %s." % X.missing_note("c2dec")
            res.append(Result("%s: M17 decoded (built-in decoder)" % label, 0.96,
                              "%s; %d stream frames, %.0f%% frame numbers in sequence.%s" % (
                                  txt, bi["stream_frames"], 100 * bi["frame_numbers_in_sequence"], note),
                              text=txt, files=files, details=dict(m17=bi)))
            wav = bi["voice_wav"]
        else:
            res[0].summary += (". Contents not decoded: %s. Then: m17-demod -l -d < %s | sox -t raw -r 8000 "
                               "-e signed -b 16 -c 1 - m17_voice.wav" % (X.missing_note("m17"),
                                                                        os.path.basename(raw_path)))
    if wav:
        a, fs_a = X.read_wav(wav)
        r_, c_ = audio_suite(D.resample(a, fs_a, AUDIO_FS), AUDIO_FS, outdir, "%s M17 voice" % label, flag_re, 1.0)
        res += r_
    return res


def demod_am(ch, fs_ch):
    env = np.abs(ch).astype(np.float64)
    a = env - D.movavg(env, int(0.05 * fs_ch))
    return D.resample(a, fs_ch, AUDIO_FS)


def demod_fm(ch, fs_ch, deemph=None):
    fi = D.inst_freq(ch, fs_ch)
    if deemph:
        n = len(fi)
        f = np.fft.rfftfreq(n, 1 / fs_ch)
        fi = np.fft.irfft(np.fft.rfft(fi) / (1 + 2j * np.pi * f * deemph), n)
    return fi, D.resample(fi, fs_ch, AUDIO_FS)


def carrier_and_symmetry(ch, fs_ch, bw):
    """(fraction of power in a carrier at 0 Hz, mirror symmetry of the spectrum)."""
    n = 1 << 14
    m = len(ch) // n
    if m < 2:
        return 1.0, 0.0
    P = np.fft.fftshift(np.mean(np.abs(np.fft.fft(ch[:m * n].reshape(m, n) * np.hanning(n), axis=1)) ** 2, axis=0))
    f = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs_ch))
    car = P[np.abs(f) < 30].sum() / (P[np.abs(f) < max(bw, 3000)].sum() + EPS)
    k = np.flatnonzero((f > 50) & (f < max(bw / 2, 3000)))
    pos = np.log10(P[k] + EPS)
    neg = np.log10(P[n - k] + EPS)
    sym = float(np.corrcoef(pos, neg)[0, 1]) if len(k) > 8 else 0.0
    return float(car), sym


def demod_dsb(ch, fs_ch):
    """DSB-SC: both sidebands carry the same audio, so receive just the upper
    one (what GQRX's USB mode does) - no carrier phase tracking needed, unlike
    a Costas loop, and the result is clean. The carrier offset comes from the
    squared signal (line at twice the offset)."""
    sq = ch[: int(min(len(ch), 20 * fs_ch))] ** 2
    t2, f2 = MID.tone_score(sq, fs_ch)
    fo = f2 / 2 if t2 > 6 else 0.0
    t = np.arange(len(ch)) / fs_ch
    y = ch * np.exp(-2j * np.pi * fo * t)
    usb = np.real(D.fft_filter(y, fs_ch, 80, 4000))       # positive frequencies only
    return D.resample(usb, fs_ch, AUDIO_FS)


def ssb_analyse(ch, fs_ch, bw):
    """Which sideband, and where is the suppressed carrier?

    An SSB transmitter's filter leaves a steep edge ~200-300 Hz from the
    carrier, and speech energy is strongest at low audio frequencies, i.e.
    next to the carrier. So: the side of the occupied band with more energy
    is the carrier side (lower -> USB, upper -> LSB), and the carrier sits just
    outside that edge. Returns (side, carrier_offset_hz, confidence)."""
    n = 1 << int(np.clip(np.log2(fs_ch / 10), 8, 16))          # ~10 Hz bins
    x = ch[: int(min(len(ch), 60 * fs_ch))]
    nseg = len(x) // n
    if nseg < 4:
        return None, 0.0, 0.0
    seg = x[: nseg * n].reshape(nseg, n)
    P = np.mean(np.abs(np.fft.fftshift(np.fft.fft(seg * np.hanning(n), axis=1), axes=1)) ** 2, axis=0)
    f = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs_ch))
    Ps = D.movavg(P, 5)
    win = np.abs(f) < 0.75 * bw + 500
    passband = win & (Ps > 1e-5 * Ps.max())              # ignore the channel filter's stopband
    if passband.sum() < 10:
        return None, 0.0, 0.0
    floor = np.percentile(Ps[passband], 15)
    occ = np.flatnonzero(win & (Ps > 30 * floor))
    if len(occ) < 5:
        return None, 0.0, 0.0
    lo, hi = f[occ[0]], f[occ[-1]]
    width = hi - lo
    if not 1500 < width < 4500:
        return None, 0.0, 0.0
    third = width / 3
    p_lo = P[(f >= lo) & (f < lo + third)].sum()
    p_hi = P[(f > hi - third) & (f <= hi)].sum()
    ratio = 10 * np.log10((p_lo + EPS) / (p_hi + EPS))
    side = "USB" if ratio > 0 else "LSB"
    carrier = lo - 100 if side == "USB" else hi + 100     # measured edge ~100 Hz from the carrier
    return side, float(carrier), float(np.clip(abs(ratio) / 6, 0, 1))


def demod_ssb(ch, fs_ch, bw, side, carrier=None):
    """SSB product detector. With the carrier offset known (ssb_analyse) the
    audio has the right pitch; otherwise the band edge is used."""
    t = np.arange(len(ch)) / fs_ch
    if carrier is None:
        carrier = -bw / 2 if side == "USB" else bw / 2
    y = ch * np.exp(-2j * np.pi * carrier * t)
    y = D.fft_filter(y, fs_ch, 100, 3400) if side == "USB" else D.fft_filter(y, fs_ch, -3400, -100)
    return D.resample(np.real(y), fs_ch, AUDIO_FS)


# =============================================================================
#  Audio suite
# =============================================================================

def external_audio(a, fs, label):
    """Reference decoders on demodulated audio: multimon-ng and direwolf."""
    res = []
    mm = X.multimon(a, fs, X.MULTIMON_STRONG + ["DTMF", "MORSE_CW"])
    for k, lines in (mm or {}).items():
        if k == "DTMF":
            continue
        if k == "MORSE_CW":
            # multimon prints letters for any audio: keep only repeating beacons / flag text
            mt = re.sub(r"\s+", " ", " ".join(lines)).strip()
            q = morse_text_quality(mt)
            if q >= 0.7:
                res.append(Result("%s: Morse CW (multimon-ng)" % label, q, mt[:140], text=mt))
            continue
        uniq = list(dict.fromkeys(l.strip() for l in lines if l.strip()))
        res.append(Result("%s: %s (multimon-ng)" % (label, k), 0.96,
                          "%d decode(s), e.g. %s" % (len(lines), uniq[0][:120] if uniq else ""),
                          text="\n".join(uniq)))
    if mm and "DTMF" in mm:
        digits = X.dtmf_digits(mm["DTMF"])
        if len(digits) >= 3:
            groups = D.dtmf_groups(a, fs)
            unit, n = D.repeating_unit(groups)
            summ = "digits: %s" % digits[:60]
            r = Result("%s: DTMF (multimon-ng)" % label, 0.9, summ, text=digits)
            if unit and n >= 2 and unit in digits:
                per = np.median(np.diff([g[0] for g in groups if g[1] == unit])) if n > 1 else 0
                r.summary += "; the sequence %s repeats %d times (every %.2f s)" % (unit, n, per)
                r.details["flag_candidate"] = "DTMF %s" % unit
            elif len(groups) == 1:
                r.details["flag_candidate"] = "DTMF %s" % digits
            res.append(r)
    dw = X.direwolf(a, fs)
    if dw:
        uniq = list(dict.fromkeys(dw))
        res.append(Result("%s: APRS/AX.25 (direwolf)" % label, 0.97,
                          "%d packet(s), e.g. %s" % (len(dw), uniq[0][:120]), text="\n".join(uniq)))
    return res


def stereo_difference(mpx, fs):
    """L-R audio of an FM stereo multiplex: the 38 kHz DSB-SC subcarrier,
    demodulated with a carrier rebuilt by doubling the 19 kHz pilot phase."""
    if fs < 100e3:
        return None
    pil = D.analytic(D.fft_filter(mpx, fs, 18800, 19200))
    c38 = (pil / (np.abs(pil) + EPS)) ** 2
    if np.median(np.abs(pil)) <= 0:
        return None
    # pilot sin(wt) -> analytic -j e^{jwt}; squared -> -e^{j2wt}. The subcarrier
    # is sin(2wt), which lands in the imaginary part after mixing.
    lr = 2 * np.imag(D.fft_filter(mpx * np.conj(c38), fs, -15000, 15000))
    lr = D.fft_filter(lr, fs, 30, 15000)
    return D.resample(lr, fs, AUDIO_FS)


def squelched_fm(bb, fs, audio_bw=6000.0):
    """NBFM demod with a squelch: where the (sub)carrier is absent the
    discriminator only outputs loud noise, which would bury the audio."""
    fm = D.inst_freq(bb, fs)
    env = D.movavg(np.abs(bb), int(0.005 * fs))      # magnitude first: FM must not cancel itself
    on = env > 0.3 * np.percentile(env, 95)
    gate = D.movavg(on.astype(float), int(0.01 * fs))
    fm = fm - (np.median(fm[on]) if on.any() else 0.0)
    return D._lp_complex(fm * gate, fs, audio_bw).real


def audio_subcarriers(a, fs, outdir, label, flag_re, depth):
    """Hidden subcarriers inside an audio track (e.g. NBFM or 2-FSK at 17.5 kHz
    inside a TV sound track): shift each to baseband, then try NBFM (voice,
    possibly reversed) and digital (FSK -> bits -> ASCII)."""
    res = []
    if fs < 16000:
        return res
    for fc, bw, snr in D.subcarrier_scan(a, fs, 8000, fs / 2 - 300)[:3]:
        lab = "%s subcarrier %.1f kHz" % (label, fc / 1e3)
        bb = D.subcarrier_baseband(a, fs, fc, max(bw, 6000), 48000.0)
        mag = D.movavg(np.abs(bb), 48)
        act = mag > 0.3 * np.percentile(mag, 95)
        if act.sum() < 4800 or np.std(mag[act]) / (np.mean(mag[act]) + EPS) > 0.35:
            continue        # not a constant-envelope (FM/FSK) subcarrier: e.g. inverted speech
        fm = squelched_fm(bb, 48000.0)
        r_, c_ = audio_suite(fm, 48000.0, outdir, lab + " NBFM", flag_re, 0.8, light=False, depth=depth + 1)
        res += r_
        dres, _ = scenario_digital(bb.astype(np.complex64), 48000.0, outdir, lab, flag_re)
        res += dres
        res.append(Result("%s: hidden subcarrier" % lab, 0.5, "narrowband energy %.0f dB above the track at "
                          "%.1f kHz (bw ~%.1f kHz) - demodulated as NBFM and as data" % (snr, fc / 1e3, bw / 1e3)))
    return res


def speech_variants(a, fs, outdir, tag, content):
    """Reversed and spectrum-inverted versions of speech (CTF favourites).
    Returns [(name, wav_path)] and stores them in content['variants']."""
    out = []
    rev = a[::-1]
    clean, _ = D.enhance_voice(rev, fs)
    out.append(("reversed", D.write_wav_raw(os.path.join(outdir, "%s_reversed.wav" % tag), clean, fs)))
    if D.speech_band_share(a, fs) < 0.35:            # energy mostly above the voice band
        inv, edge = D.invert_spectrum(a, fs)
        if D.speech_band_share(inv, fs) > D.speech_band_share(a, fs) + 0.15:
            clean, _ = D.enhance_voice(inv, fs)
            out.append(("spectrum-inverted (about %.1f kHz)" % (edge / 1e3),
                        D.write_wav_raw(os.path.join(outdir, "%s_inverted.wav" % tag), clean, fs)))
    content["variants"] = out
    return out


def audio_suite(a, fs, outdir, label, flag_re, plaus=1.0, light=False, depth=0):
    """Run every audio-level scenario on audio `a`. `plaus` scales scores by
    how plausible this demodulation is for the RF signal.
    Returns (results, content) where content describes the audio."""
    res = []
    a_full = np.asarray(a, np.float32)
    a_full = a_full - np.mean(a_full)
    # analyses that only need a window (speech, tones, images, Morse...) run on
    # at most the first 4 minutes; file/data recovery below sees everything
    a = a_full[: int(240 * fs)].astype(np.float64)
    if len(a) < fs * 0.3 or np.std(a) < 1e-12:
        return res, dict(label="silence", speech=0.0, music=0.0, plaus=plaus, wav=None)
    tag = label.replace(" ", "_").replace("/", "")
    # demodulations that don't fit this signal (e.g. AM of an FM station) are
    # kept, but out of the way, so they are not mistaken for the real audio
    wdir = outdir if plaus >= 0.3 else os.path.join(outdir, "other_demods")
    os.makedirs(wdir, exist_ok=True)
    wav = D.write_wav(os.path.join(wdir, "%s.wav" % tag), a, fs)
    content = D.audio_content(a, fs)
    content.update(plaus=plaus, wav=wav)
    vs, vdesc = D.voice_score(a, fs)
    # music has dynamics and rhythm too: weight the voice score by how
    # speech-like (pauses, gliding pitch) rather than music-like it is
    vs = vs * (0.35 + 0.65 * content["speech"]) * (1 - 0.6 * content["music"])
    files = [wav]
    extra = ""
    if plaus >= 0.3 and (content["label"].startswith("speech") or vs >= 0.3):
        clean, notes = D.enhance_voice(a, fs)
        cw = D.write_wav_raw(os.path.join(wdir, "%s_voice_clean.wav" % tag), clean, fs)
        files = [cw, wav]
        content["wav"] = cw
        content["wav_raw"] = wav
        extra = " Listen to %s (voice band, levelled)%s." % (
            os.path.basename(cw), (": " + "; ".join(notes)) if notes else "")
        var = speech_variants(a, fs, wdir, tag, content)
        extra += " Also written: %s." % ", ".join("%s (%s)" % (os.path.basename(p_), n_) for n_, p_ in var)
        inv = [p_ for n_, p_ in var if n_.startswith("spectrum-inverted")]
        if inv:   # the voice band is nearly empty but inverting fills it: scrambled voice
            extra = " SPEECH APPEARS SPECTRUM-INVERTED (voice-inversion scrambling): listen to %s.%s" % (
                os.path.basename(inv[0]), extra)
            files = [inv[0]] + files
        files += [p_ for _, p_ in var]
    r = Result("%s: voice / speech" % label, vs * plaus,
               "content: %s (speech %.2f, music %.2f); %s.%s" %
               (content["label"], content["speech"], content["music"], vdesc, extra), files=files,
               details=dict(content=content))
    res.append(r)
    S, f = D.save_spectrogram(os.path.join(outdir, "%s_spectrogram.png" % tag), a, fs)
    ps = D.painting_score(S[:, f < min(fs / 2, 20000)])
    res.append(Result("%s: image in audio spectrogram" % label,
                      float(np.clip((ps - 0.4) / 0.4, 0, 1)) * 0.8 * plaus,
                      "non-separable energy %.2f" % ps,
                      files=[os.path.join(outdir, "%s_spectrogram.png" % tag)]))
    digits = D.dtmf_decode(a, fs)
    if len(digits) >= 2:
        r = Result("%s: DTMF tones" % label, min(0.98, 0.6 + 0.04 * len(digits)) * max(plaus, 0.7),
                   "digits: %s" % digits, text=digits)
        r.details["hint"] = "Try digits as ASCII decimal, phone keypad multi-tap, or T9."
        res.append(r)
    if plaus >= 0.3:
        res += external_audio(a, fs, label)
    mt, msc, wpm, f0 = D.morse_from_audio(a, fs)
    if msc > 0.2:
        res.append(Result("%s: Morse code tone" % label, msc * max(plaus, 0.7),
                          "%.0f Hz tone, %.0f WPM: %s" % (f0, wpm, mt[:80]), text=mt))
    if plaus >= 0.3:
        for f0, txt, q in D.psk31_scan_audio(a[: int(min(len(a), 120 * fs))], fs):
            res.append(Result("%s: PSK31 at %.0f Hz audio" % (label, f0), 0.95 * max(plaus, 0.7),
                              "%d characters (quality %.2f)" % (len(txt), q), text=txt))
    if light:
        return res, content
    for r in D.sstv_scan(a, fs, os.path.join(outdir, tag)):
        r.name = "%s: %s" % (label, r.name)
        if "VIS" not in r.summary:        # a valid VIS header is evidence enough
            r.score *= max(plaus, 0.7)
        res.append(r)
    prog = max(content.get("speech", 0), content.get("music", 0))   # programme audio has rhythm too
    for r in D.raster_scan(a, fs, os.path.join(outdir, tag), label):
        r.score *= max(plaus, 0.6)
        if "APT" not in r.name and "WEFAX" not in r.name:
            r.score *= (1 - 0.8 * prog)
        res.append(r)
    res += D.ax25_scan(a, fs, label)
    res += D.rtty_scan(a, fs, label)
    for r in D.afsk_generic(a_full, fs, os.path.join(outdir, tag), label, flag_re):
        r.score *= max(plaus, 0.7) * (1 - 0.8 * prog)
        res.append(r)
    if depth == 0 and plaus >= 0.3:
        res += audio_subcarriers(a, fs, outdir, label, flag_re, depth)
    return res, content


# =============================================================================
#  Per-signal triage
# =============================================================================

def fsk_levels_fit(ch, fs_ch, dres):
    """Does the instantaneous frequency sit on the FSK levels that
    modulation_id reported? Demodulated FSK is a square wave of sustained
    tones, which the audio classifier can mistake for music."""
    top = [r for r in dres if ": digital " in r.name and "FSK" in r.name]
    if not top:
        return False
    m = top[0].details.get("modulation_id", {})
    lv = np.asarray(m.get("fsk_levels_hz") or [], float)
    if len(lv) < 2:
        return False
    sp = float(np.min(np.diff(np.sort(lv))))
    sr = m.get("symbol_rate") or sp
    fi = D.inst_freq(ch[: int(min(len(ch), 10 * fs_ch))], fs_ch, max(1, int(fs_ch / (4 * sr))))
    fi = fi - (m.get("carrier_offset_hz") or 0.0)
    env = np.abs(ch[: len(fi)])
    act = env > 0.3 * np.percentile(env, 95)
    if act.sum() < 100:
        return False
    near = np.min(np.abs(fi[act][:, None] - lv[None, :]), axis=1) < 0.25 * sp
    return float(np.mean(near)) > 0.6


def triage_signal(x, fs, sig, outdir, flag_re, center_freq=None, log=print):
    os.makedirs(outdir, exist_ok=True)
    res = []
    label = "%s" % (MID.fmt_hz(center_freq + sig["fc"]) if center_freq else
                    "%+.1f kHz" % (sig["fc"] / 1e3))
    bw = sig["bw"]
    cutoff = max(0.6 * bw, 1500.0)
    fs_ch = min(fs, max(AUDIO_FS, 2.6 * cutoff))
    log("  channelising %s, bw %s -> %g sps" % (label, MID.fmt_hz(bw), fs_ch))
    ch = channelize(x, fs, sig["fc"], cutoff, fs_ch)
    ch_n = ch / (np.sqrt(np.mean(np.abs(ch) ** 2)) + EPS)

    log("  [R1/R2] OFDM / TV")
    res += scenario_ofdm(x, fs, sig, outdir)
    if not res:
        res += scenario_atsc(x, fs, sig, outdir)
    res += scenario_analog_tv(x, fs, sig, outdir)
    if any(r.score > 0.8 for r in res):
        best = max(res, key=lambda r: r.score)   # wideband TV: narrowband demods are meaningless
        return res, label, dict(label=label, fc=sig["fc"], bw=bw, snr_db=sig["snr_db"],
                                modulation=best.name.split(":")[0], content="video/TV", speech=0, music=0,
                                wav=None, outdir=outdir)

    log("  [R8] waterfall / spectrum painting")
    r, ps = scenario_painting(ch, fs_ch, outdir, label, bw)
    res += r

    env = np.abs(D.movavg(ch_n, max(1, int(fs_ch / bw))))
    # judge the envelope only while the transmitter is on: bursty FM (APRS,
    # M17, pagers) is constant-envelope within each burst
    p5, p95 = np.percentile(env, [5, 95])
    if p95 > 4 * p5:
        lvl = np.median(env[env > np.sqrt(p5 * p95)])     # typical level while on
        active = env > 0.5 * lvl                           # skip burst edges
    else:
        active = np.ones(len(env), bool)
    env_cv = float(np.std(env[active]) / (np.mean(env[active]) + EPS))
    t1, _ = MID.tone_score(ch_n, fs_ch)
    log("  [R6] CW / Morse")
    for r in scenario_cw(ch_n, fs_ch, label, outdir, bw):
        if ps > 0.45:
            r.score *= 0.5
        res.append(r)

    log("  [R7] digital modulation + bit decoders")
    dres, rep = scenario_digital(ch, fs_ch, outdir, label, flag_re)
    res += dres
    digital_conf = max([r.score for r in dres if ": digital " in r.name] or [0])

    # plausibility of each analog demod
    # FM index: how far the instantaneous frequency swings, relative to the
    # bandwidth. AM (and CW) barely move (< 0.01); FM voice/data >= 0.05.
    fi = D.inst_freq(ch_n[: int(min(len(ch_n), 30 * fs_ch))], fs_ch, max(1, int(fs_ch / bw)))
    act_ = active[: len(fi)]
    fi = fi[act_] - np.median(fi[act_]) if act_.sum() > 100 else fi - np.median(fi)
    fm_index = float(np.std(fi) / (bw / 2 + EPS))
    p_am = float(np.clip((env_cv - 0.05) / 0.25, 0, 1)) * (1.0 if t1 > 6 else 0.6)
    p_fm = float(np.clip((0.5 - env_cv) / 0.35, 0, 1)) * float(np.clip((fm_index - 0.01) / 0.03, 0, 1))
    if fm_index < 0.015 and env_cv > 0.03 and t1 > 6:
        p_am = max(p_am, 0.8)          # strong carrier, varying envelope, frequency still: AM
    analog_ok = digital_conf < 0.5 or ps > 0.5

    contents = []
    log("  [R3] AM demod + audio scenarios")
    ch_am = ch
    room = sig.get("room")
    if p_am >= 0.5 and room and cutoff < 5000 and room > cutoff + 1000:
        # AM audio reaches ~5 kHz but the measured occupancy (speech energy)
        # is narrower: widen the channel as far as the neighbours allow
        ch_am = channelize(x, fs, sig["fc"], min(5000.0, room - 500), max(fs_ch, 16000.0))
        ch_am = D.resample(ch_am, max(fs_ch, 16000.0), fs_ch) if fs_ch < 16000 else ch_am
    a_am = demod_am(ch_am, fs_ch if len(ch_am) == len(ch) else max(fs_ch, 16000.0))
    r_, c_ = audio_suite(a_am, AUDIO_FS, outdir, "%s AM" % label, flag_re, p_am * (1 if analog_ok else 0.5),
                         light=p_am < 0.3)
    res += r_
    contents.append(("AM", p_am, c_))
    log("  [R4] FM demod + audio scenarios")
    wb = bw > 80e3
    mpx, a_fm = demod_fm(ch, fs_ch, 50e-6 if wb else None)
    if wb:
        a_fm = D._lp_complex(a_fm, AUDIO_FS, 15000).real
    r_, c_ = audio_suite(a_fm, AUDIO_FS, outdir, "%s FM" % label, flag_re, p_fm * (1 if analog_ok else 0.5),
                         light=p_fm < 0.2)
    res += r_
    contents.append(("WBFM" if wb else "FM", p_fm, c_))
    if wb and min(fs, 250e3) >= 120e3:
        # the multiplex (pilot, stereo, RDS at 57 kHz, SCA) needs the whole
        # +-100 kHz broadcast channel: the discovered width clips the sidebands
        fs_m = min(fs, 250e3)
        # 60 s is plenty for pilot / RDS / SCA / stereo and keeps memory bounded
        xm = x[: int(min(len(x), 60 * fs))]
        ch_m = ch[: int(min(len(ch), 60 * fs_ch))] if (cutoff >= 100e3 and fs_ch >= fs_m) else \
            channelize(xm, fs, sig["fc"], max(cutoff, 100e3), fs_m)
        if fs_ch >= fs_m and cutoff >= 100e3:
            fs_m = fs_ch
        mpx_raw = D.inst_freq(ch_m, fs_m).astype(np.float32)
        del ch_m
        pil = D.tone_energy(mpx_raw[: int(fs_m)], fs_m, 19000, int(fs_m * 0.05)).mean()
        tot = np.std(mpx_raw[: int(fs_m)]) + EPS
        if pil / tot > 0.02:
            res.append(Result("%s: WBFM broadcast with stereo pilot" % label, 0.5,
                              "19 kHz pilot present"))
            lr = stereo_difference(mpx_raw[: int(min(len(mpx_raw), 45 * fs_m))], fs_m)
            if lr is not None and np.std(lr) > 0:
                r_, c_ = audio_suite(lr, AUDIO_FS, outdir, "%s stereo L-R" % label, flag_re, 0.9, depth=1)
                for r in r_:
                    if r.name.endswith("voice / speech"):
                        r.summary = ("L-R (38 kHz DSB-SC, carrier rebuilt from the pilot): a second "
                                     "programme can hide here, inaudible on a mono receiver. ") + r.summary
                res += r_
        for fc_s, bw_s, snr_s in D.subcarrier_scan(mpx_raw, fs_m, 20e3, min(fs_m / 2 - 2000, 110e3),
                                                   exclude=(19e3, 38e3, 57e3), min_share=0.001)[:3]:
            lab = "%s MPX subcarrier %.1f kHz" % (label, fc_s / 1e3)
            bb = D.subcarrier_baseband(mpx_raw, fs_m, fc_s, max(bw_s, 10e3), 48000.0)
            sub = squelched_fm(bb, 48000.0)
            res.append(Result("%s: SCA/SAP subcarrier in the FM multiplex" % lab, 0.6,
                              "%.0f dB above the multiplex floor; demodulated as NBFM" % snr_s))
            r_, c_ = audio_suite(sub, 48000.0, outdir, lab + " NBFM", flag_re, 0.9, depth=1)
            res += r_
        rds = D.rds_decode(mpx_raw, fs_m)
        if rds:
            res.append(Result("%s: RDS data" % label, 0.97,
                              "PI %s, PS '%s', %d groups" % (rds["pi"], rds["ps"], rds["groups"]),
                              text="PS: %s\nRadioText: %s" % (rds["ps"], rds["radiotext"])))
    car, sym = carrier_and_symmetry(ch, fs_ch, bw)
    # DSB-SC squared gives a line at twice the suppressed carrier (Costas
    # principle); SSB - whose band also looks symmetric about its middle - does not
    t_sq = MID.tone_score(ch[: int(min(len(ch), 20 * fs_ch))] ** 2, fs_ch)[0] if car < 0.05 else 0
    if car < 0.05 and sym > 0.8 and env_cv > 0.15 and t_sq > 10:
        log("  [R5b] DSB-SC (suppressed carrier) coherent demod")
        a_dsb = demod_dsb(ch, fs_ch)
        r_, c_ = audio_suite(a_dsb, AUDIO_FS, outdir, "%s DSB-SC" % label, flag_re, 0.85)
        res += r_
        contents.append(("DSB-SC", 0.85, c_))
    if p_fm >= 0.4 and 4e3 < bw < 60e3:
        log("  [R9] M17 digital voice")
        res += scenario_m17(ch, fs_ch, outdir, label, flag_re)
    if bw < 4000:
        log("  [R9] PSK31")
        txt, q = D.psk31_decode(ch[: int(min(len(ch), 120 * fs_ch))], fs_ch)
        if len(txt) >= 8 and q > 0.95 and D.text_score(txt.encode("latin-1", "replace")) > 0.4:
            res.append(Result("%s: PSK31 (BPSK 31.25 Bd, varicode)" % label, 0.97,
                              "%d characters, differential detection quality %.2f" % (len(txt), q), text=txt))
    if bw < 6000 and t1 < 6:
        log("  [R5] SSB demod")
        s_side, s_car, s_conf = ssb_analyse(ch, fs_ch, bw)
        for side in ("USB", "LSB"):
            if s_side:
                pl_ = (0.6 + 0.3 * s_conf) if side == s_side else 0.25
                a_ssb = demod_ssb(ch, fs_ch, bw, side, s_car if side == s_side else None)
            else:
                pl_ = 0.7
                a_ssb = demod_ssb(ch, fs_ch, bw, side)
            pl_ *= (1 if analog_ok else 0.5)
            r_, c_ = audio_suite(a_ssb, AUDIO_FS, outdir, "%s %s" % (label, side), flag_re, pl_, light=True)
            if s_side == side:
                for r in r_:
                    if r.name.endswith("voice / speech"):
                        r.summary = ("%s: speech energy sits next to the %s edge, suppressed carrier at "
                                     "%+.0f Hz. " % (side, "lower" if side == "USB" else "upper", s_car)) + r.summary
            res += r_
            contents.append((side, pl_, c_))
    np.save(os.path.join(outdir, "channel_iq.npy"), ch[: int(min(len(ch), 60 * fs_ch))])
    # one-line description of this channel for the overview table
    mod, pl, cont = max(contents, key=lambda t: t[1])
    if digital_conf >= 0.5 and not (cont["label"] in ("speech", "music") and pl > 0.5
                                    and not fsk_levels_fit(ch, fs_ch, dres)):
        top = [r for r in dres if ": digital " in r.name][0]
        mod, what = top.name.split(": digital ", 1)[1], "data"
        wav = None
    else:
        what, wav = cont["label"], cont.get("wav")
    # a positively decoded protocol explains the channel: demote speculative
    # interpretations of the same signal (voice-from-noise, bitmaps, garbage text)
    decoded = [r for r in res if r.score >= 0.9 and any(k in r.name for k in (
        "multimon-ng", "direwolf", "AX.25", "M17", "PSK31", "POCSAG", "RDS", "SSTV", "DTMF", "CW Morse", "Digital TV",
        "RTTY", "APT", "WEFAX"))]
    if decoded:
        for r in res:
            if r not in decoded and any(k in r.name for k in (
                    "voice / speech", "image in audio", "bits form an image", "bits -> text",
                    "line-scanned", ": digital ", "spectrum painting")):
                if not r.flags and "ODD ONE OUT" not in r.summary:
                    r.score *= 0.5
    PROTOCOLS = (("M17 decoded", "M17 4-FSK", "voice+data"), ("M17 digital radio", "M17 4-FSK", "voice+data"), ("PSK31", "BPSK31", "PSK31 text"),
                 ("CW Morse", "CW", "Morse"),
                 ("AFSK1200 (multimon", "NBFM AFSK1200", "APRS/AX.25"), ("APRS/AX.25", "NBFM AFSK1200", "APRS/AX.25"),
                 ("AX.25 packet", "FM AFSK", "AX.25"), ("POCSAG", "FSK", "pager"), ("FLEX", "FSK", "pager"),
                 ("EAS", "AFSK", "EAS/SAME"), ("DTMF", None, "DTMF"), ("RDS data", "WBFM", "RDS"),
                 ("SSTV", None, "SSTV image"), ("Digital TV", "OFDM", "TV"))
    for key, m_, c_ in PROTOCOLS:
        hits = [r for r in res if key in r.name and r.score >= 0.85]
        if hits:
            h = max(hits, key=lambda r: r.score)
            if m_:
                mod = m_
            elif ": " in h.name and " " in h.name.split(": ")[0]:
                mod = h.name.split(": ")[0].split(" ", 2)[-1]      # demod used, e.g. 'DSB-SC'
            what = c_
            if h.files and h.files[0].endswith(".wav"):
                wav = h.files[0]
            break
    overview = dict(label=label, fc=sig["fc"], bw=bw, snr_db=sig["snr_db"], modulation=mod,
                    content=what, speech=cont.get("speech", 0), music=cont.get("music", 0), wav=wav,
                    outdir=outdir)
    return res, label, overview


# =============================================================================
#  Reporting
# =============================================================================

def collect_flags(results, flag_re):
    flags = []
    for r in results:
        if (r.text and len(r.text) < 20000 and not D.find_flags(r.text, flag_re)
                and "[0x" not in r.text and D.text_score(r.text.encode("latin-1", "replace")) > 0.3):
            # only look for encoded flags when the plain text holds none
            for name, out in D.text_transforms(r.text):
                hits = D.find_flags(out, flag_re)
                if hits:
                    for f in hits:
                        flags.append((f, "%s [%s]" % (r.name, name)))
                    r.text += "\n[%s] %s" % (name, out[:500])
                    r.score = max(r.score, 0.99)
        cand = r.details.get("flag_candidate") if isinstance(r.details, dict) else None
        if cand:
            flags.append((cand, r.name))
        blob = "\n".join(filter(None, [r.summary, r.text]))
        f = D.find_flags(blob, flag_re)
        if f:
            r.flags = f
            r.score = max(r.score, 0.99)
            flags += [(x, r.name) for x in f]
    return flags


def write_report(outdir, meta, per_signal, flags, overview=None):
    allr = [(lab, r) for lab, rs in per_signal for r in rs]
    allr.sort(key=lambda t: -t[1].score)
    lines = ["# RF CTF triage report", "", "Generated %s" % meta["time"], "",
             "Input: %s, %g sps, %.2f s" % (meta["input"], meta["fs"], meta["duration_s"]), ""]
    if flags:
        lines += ["## FLAGS FOUND", ""] + ["- `%s`  (from: %s)" % f for f in flags] + [""]
    if overview:
        lines += ["## Channels", "", "```"] + overview_lines(overview) + ["```", ""]
    lines += ["## Most likely scenarios", "", "| score | scenario | evidence |", "|---|---|---|"]
    for lab, r in allr[:25]:
        if r.score < 0.15:
            break
        lines.append("| %.2f | %s | %s |" % (r.score, r.name, r.summary.replace("|", "/")[:160]))
    lines.append("")
    for lab, rs in per_signal:
        lines += ["## Signal %s" % lab, ""]
        for r in sorted(rs, key=lambda r: -r.score):
            if r.score < 0.1 and not r.files:
                continue
            lines.append("- **%.2f %s** - %s" % (r.score, r.name, r.summary))
            for fpath in r.files:
                lines.append("  - file: `%s`" % os.path.relpath(fpath, outdir))
            if r.text and r.score >= 0.3:
                lines.append("  ```\n  %s\n  ```" % r.text[:1500].replace("\n", "\n  "))
        lines.append("")
    open(os.path.join(outdir, "report.md"), "w").write("\n".join(lines))
    json.dump(dict(meta=meta, flags=flags, channels=overview,
                   signals=[dict(label=lab, results=[r.to_dict() for r in rs]) for lab, rs in per_signal]),
              open(os.path.join(outdir, "report.json"), "w"), indent=1, default=str)


def dedupe_flags(flags):
    seen = {}
    for f, src in flags:
        if f in seen:
            seen[f][1] += 1
        else:
            seen[f] = [src, 1]
    return [(f, src if n == 1 else "%s (+%d more)" % (src, n - 1)) for f, (src, n) in seen.items()]


def print_summary(per_signal, flags, outdir, top=15, overview=None):
    allr = sorted([r for _, rs in per_signal for r in rs], key=lambda r: -r.score)
    print("=" * 100)
    if overview:
        print("Channels:")
        for ln in overview_lines(overview):
            print("  " + ln)
        print("-" * 100)
    if flags:
        print("FLAGS FOUND:")
        for f, src in flags:
            print("   %s    <- %s" % (f, src))
        print("-" * 100)
    print("Most likely scenarios:")
    print(" score  scenario")
    for r in allr[:top]:
        if r.score < 0.15:
            break
        print(" %.2f   %s" % (r.score, r.name))
        print("        %s" % r.summary[:150])
        if r.text and r.score >= 0.4:
            t = r.text.strip().replace("\n", " | ")
            print("        text: %s" % t[:150])
        for fpath in r.files[:3]:
            print("        file: %s" % os.path.relpath(fpath, outdir))
    print("-" * 100)
    print("Full report: %s" % os.path.join(outdir, "report.md"))
    print("=" * 100)


# =============================================================================
#  Inputs: file / WAV / live / scan
# =============================================================================

# ---- SigMF (.sigmf-meta / .sigmf-data) -------------------------------------

SIGMF_TYPES = {"cf32_le": "fc32", "ci16_le": "cs16", "ci8": "cs8", "cu8": "cu8", "ci8_le": "cs8", "cu8_le": "cu8"}


def sigmf_pair(path):
    """(data_path, meta_path) for a SigMF recording, or (path, None)."""
    base, ext = os.path.splitext(path)
    if ext.lower() == ".sigmf-meta":
        return base + ".sigmf-data", path
    if ext.lower() == ".sigmf-data" and os.path.exists(base + ".sigmf-meta"):
        return path, base + ".sigmf-meta"
    return path, None


def _json_strings(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _json_strings(v, "%s.%s" % (path, k) if path else k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _json_strings(v, "%s[%d]" % (path, i))
    elif isinstance(o, str) and o.strip():
        yield path, o


def sigmf_results(meta, outdir, center_freq=None):
    """CTF checks on SigMF metadata: every text field (description, author,
    annotation labels/comments...) and the annotation boxes themselves, which
    can draw a picture or QR code on a time x frequency grid."""
    res = []
    skip = ("core:datatype", "core:version", "core:sha512", "core:recorder", "type", "name", "version")
    texts = ["%s: %s" % (k, v) for k, v in _json_strings(meta)
             if k.rsplit(".", 1)[-1].split("]")[-1] not in skip]
    an = [a for a in meta.get("annotations", []) if "core:sample_start" in a]
    labels = [a.get("core:label", "") for a in an]
    if any(l.strip() for l in labels):
        texts.append("annotation labels in order: " + "".join(l if len(l) == 1 else l + " " for l in labels))
    if texts:
        res.append(Result("SigMF metadata text", 0.3, "%d text field(s); flags are often hidden in "
                          "core:description or annotation labels" % len(texts), text="\n".join(texts)))
    boxes = [a for a in an if "core:freq_lower_edge" in a and "core:freq_upper_edge" in a]
    if len(boxes) >= 9:
        t = np.array([a["core:sample_start"] for a in boxes], float)
        f = np.array([(a["core:freq_lower_edge"] + a["core:freq_upper_edge"]) / 2 for a in boxes])

        def grid(v):
            u = np.unique(v)
            if len(u) < 2:
                return u[0], 1.0, 1
            step = np.diff(u).min()
            n = int(round((u[-1] - u[0]) / step)) + 1
            return u[0], step, n
        t0, dt, R = grid(t)
        f0, df, C = grid(f)
        if 3 <= R <= 400 and 3 <= C <= 400 and len(boxes) >= 0.15 * R * C:
            img = np.zeros((R, C), np.uint8)
            for ti, fi in zip(t, f):
                img[int(round((ti - t0) / dt)), int(round((fi - f0) / df))] = 1
            sc = max(1, 400 // max(R, C))
            big = np.pad(np.kron(1 - img, np.ones((sc, sc), np.uint8)) * 255, 4 * sc, constant_values=255)
            png = D.write_png(os.path.join(outdir, "sigmf_annotations.png"), big.astype(np.uint8))
            ascii_ = "\n".join("".join("#" if v else "." for v in row) for row in img)
            qr = X.zbar(png)
            fc_txt = (" (%s - %s)" % (MID.fmt_hz(f0), MID.fmt_hz(f0 + (C - 1) * df)))
            if qr:
                res.append(Result("QR/barcode drawn by SigMF annotations", 0.99,
                                  "%d annotation boxes on a %dx%d time x frequency grid%s decode as: %s" %
                                  (len(boxes), R, C, fc_txt, "; ".join(qr)), files=[png],
                                  text="\n".join(qr) + "\n\n" + ascii_))
            else:
                qr_size = R == C and R in range(21, 178, 4)
                res.append(Result("image drawn by SigMF annotations", 0.85 if qr_size else 0.6,
                                  "%d annotation boxes form a %dx%d bitmap%s%s%s" % (
                                      len(boxes), R, C, fc_txt, " (QR-code sized)" if qr_size else "",
                                      "" if X.have("zbarimg") else "; " + X.missing_note("zbarimg")),
                                  files=[png], text=ascii_))
    return res


def load_input(args):
    """Returns (x complex64, fs, center_freq, is_audio_wav, audio_real_or_None)."""
    ext = os.path.splitext(args.file)[1].lower()
    if ext in (".wav", ".wave", ".rf64"):
        ns = argparse.Namespace(file=args.file, samp_rate=args.samp_rate, freq=args.freq,
                                max_seconds=args.max_seconds, skip_seconds=0.0, swap_iq=False)
        x, info = MID.load_wav(ns)
        if info["is_audio"]:
            return x, ns.samp_rate, ns.freq, True, np.real(x)
        return x, ns.samp_rate, ns.freq, False, None
    data_path, meta_path = sigmf_pair(args.file)
    if meta_path:
        try:
            meta = json.load(open(meta_path))
        except (OSError, ValueError) as e:
            sys.exit("Cannot read SigMF metadata %s: %s" % (meta_path, e))
        g_ = meta.get("global", {})
        dt = g_.get("core:datatype", "")
        if args.format == "auto":
            if dt not in SIGMF_TYPES:
                sys.exit("SigMF datatype %r not supported (supported: %s)" % (dt, ", ".join(SIGMF_TYPES)))
            args.format = SIGMF_TYPES[dt]
        if args.samp_rate is None and g_.get("core:sample_rate"):
            args.samp_rate = float(g_["core:sample_rate"])
        caps = meta.get("captures") or [{}]
        if args.freq is None and caps[0].get("core:frequency") is not None:
            args.freq = float(caps[0]["core:frequency"])
        args.sigmf = meta
        args.file = data_path
        print("SigMF: %s, %g sps, centre %s" % (dt, args.samp_rate or 0,
                                                MID.fmt_hz(args.freq) if args.freq else "?"))
    if args.samp_rate is None:
        sys.exit("Raw I/Q files have no header: give --samp-rate")
    ns = argparse.Namespace(file=args.file, format=args.format, samp_rate=args.samp_rate,
                            max_seconds=args.max_seconds, skip_seconds=0.0, dc_block=False)
    x, fmt = MID.load_file(ns)
    return x, args.samp_rate, args.freq, False, None


def sdr_args(args, freq):
    return argparse.Namespace(source=args.source, device_args=args.device_args, samp_rate=args.samp_rate,
                              freq=freq, lo_offset=0.0, ppm=args.ppm, gain=args.gain, if_gain=None,
                              bb_gain=None, antenna=None, capture=args.dwell, dc_block=False)


def live_capture(args, freq, seconds):
    if not MID.HAVE_GR:
        sys.exit("GNU Radio is required for live capture")
    from gnuradio import gr
    tb = gr.top_block()
    src = MID.make_sdr_source(sdr_args(args, freq))
    n = int(seconds * args.samp_rate)
    sink = MID.SampleCollector(n, ring=False)
    tb.connect(src, sink)
    tb.start()
    t0 = time.time()
    while sink.total() < n and time.time() - t0 < seconds * 3 + 5:
        time.sleep(0.1)
    tb.stop()
    tb.wait()
    return sink.snapshot()


def scan_band(args):
    """Sweep [start, stop], return list of (abs_freq, bw, snr) strongest signals."""
    if not MID.HAVE_GR:
        sys.exit("GNU Radio is required for scanning")
    from gnuradio import gr
    fs = args.samp_rate
    step = 0.75 * fs
    freqs = np.arange(args.scan[0] + step / 2, args.scan[1] + step / 2, step)
    tb = gr.top_block()
    src = MID.make_sdr_source(sdr_args(args, freqs[0]))
    sink = MID.SampleCollector(int(0.25 * fs), ring=True)
    tb.connect(src, sink)
    tb.start()
    found, spec_f, spec_p = [], [], []
    try:
        for fc in freqs:
            if hasattr(src, "set_center_freq"):
                src.set_center_freq(fc, 0)
            elif hasattr(src, "set_frequency"):
                src.set_frequency(0, fc)
            time.sleep(0.05)
            n0 = sink.total()
            while sink.total() < n0 + int(0.3 * fs):
                time.sleep(0.02)
            x = sink.snapshot()
            sigs, (f, p) = discover_signals(x, fs, 6, 10)
            keep = np.abs(f) < step / 2
            spec_f.append(f[keep] + fc)
            spec_p.append(p[keep])
            for s in sigs:
                if abs(s["fc"]) < step / 2:
                    found.append(dict(freq=fc + s["fc"], bw=s["bw"], snr=s["snr_db"]))
            print("  %s: %d signal(s)" % (MID.fmt_hz(fc), sum(abs(s["fc"]) < step / 2 for s in sigs)))
    finally:
        tb.stop()
        tb.wait()
    return sorted(found, key=lambda s: -s["snr"]), (np.concatenate(spec_f), np.concatenate(spec_p))


def image_postprocess(per_signal, flag_re):
    """Every image and carved file the triage produced: QR codes (zbarimg),
    visible text (tesseract OCR), steganography (steghide, blank passphrase
    and every flag/word found so far) and plain text hidden in file data."""
    res = []
    seen = set()
    words = set([""])
    for _, rs in per_signal:
        for r in rs:
            for f in D.find_flags("\n".join(filter(None, [r.summary, r.text])), flag_re):
                words.add(f)
                words.add(f.split(": ")[-1])
    for _, rs in per_signal:
        for r in list(rs):
            for path in r.files:
                if path in seen or not os.path.exists(path):
                    continue
                seen.add(path)
                ext = os.path.splitext(path)[1].lower()
                base = os.path.basename(path)
                visual = "waterfall" not in base and "spectrogram" not in base   # those look like barcodes
                if ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp") and visual:
                    for q in X.zbar(path):
                        res.append(Result("QR/barcode in %s" % base, 0.97, "zbarimg: %s" % q[:120], text=q,
                                          files=[path]))
                        words.add(q)
                    if visual:
                        t = X.ocr(path)
                        if len(re.findall(r"[A-Za-z0-9]", t)) >= 6:
                            sc = 0.6 if (D.english_score(t) > 0.2 or D.text_transforms(t) or D.find_flags(t)) else 0.3
                            res.append(Result("text visible in %s (OCR)" % base, sc,
                                              "tesseract: %s" % re.sub(r"\s+", " ", t)[:120], text=t, files=[path]))
                carved = re.search(r"_off\d+_\d+\.\w+$", base) is not None or "/tracks/" in path
                if carved and ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".zip", ".pdf", ".gz"):
                    data = open(path, "rb").read()
                    strs = [x for x in D.strings_of(data, 6) if D.text_score(x.encode()) > 0.5 or D.find_flags(x, flag_re)]
                    if strs:
                        res.append(Result("text hidden in %s data" % base, 0.8 if any(D.find_flags(x, flag_re) for x in strs) else 0.4,
                                          "strings: %s" % " | ".join(strs)[:150], text="\n".join(strs), files=[path]))
                if ext in (".jpg", ".jpeg", ".bmp", ".wav") and "voice" not in base and "track" not in base:
                    hit = X.steghide(path, sorted(words, key=len)[:30])
                    if hit:
                        pw, data = hit
                        txt = data.decode("utf-8", "replace")
                        res.append(Result("steghide payload in %s" % base, 0.97,
                                          "passphrase %r: %s" % (pw, txt[:120]), text=txt, files=[path]))
    return res


def manual_channels(spec, bw, center_freq, fs, f, p):
    """--channels 433.92e6,434.1e6 (absolute when --freq is known) or offsets
    like -160e3,180e3. Bandwidth from --channel-bw or measured around each."""
    out = []
    ps = D.movavg(p, 5)
    noise = np.percentile(ps, 3)
    for tok in spec.split(","):
        v = float(tok)
        fc = v - center_freq if (center_freq and abs(v) > fs) else v
        if bw:
            w = bw
        else:   # walk outwards until the spectrum reaches the noise floor
            i = int(np.argmin(np.abs(f - fc)))
            lo = hi = i
            while lo > 0 and ps[lo] > 2 * noise:
                lo -= 1
            while hi < len(ps) - 1 and ps[hi] > 2 * noise:
                hi += 1
            w = max((hi - lo) * (f[1] - f[0]), 5e3)
        out.append(dict(fc=fc, bw=w, power=0.0, snr_db=float(10 * np.log10(ps[np.argmin(np.abs(f - fc))] / noise)),
                        duty=1.0))
    return out


def odd_one_out(overview, per_signal):
    """CTF pattern: many channels of the same kind and one that differs
    (e.g. all music except one voice). Promote the odd channel."""
    if len(overview) < 3:
        return
    sp = np.array([o.get("speech", 0) for o in overview])
    talk = sp >= 0.5
    if 0 < talk.sum() <= max(1, len(sp) // 3) and np.all(sp[~talk] < 0.3):
        for o in np.array(overview, dtype=object)[talk]:
            o["content"] = "speech"
    kinds = [o["content"].rstrip("?") for o in overview]
    if talk.sum() and talk.sum() <= max(1, len(sp) // 3) and np.all(sp[~talk] < 0.3):
        common = "non-speech"
        kinds = ["speech" if t else "non-speech" for t in talk]
    else:
        common = max(set(kinds), key=kinds.count)
        if kinds.count(common) < 0.6 * len(kinds) or common not in ("music", "speech", "noise"):
            return
    for o, k in zip(overview, kinds):
        if k != common and k not in ("noise", "silence", "unclear"):
            o["odd"] = True
            others = sorted(set(o2["content"] for o2, k2 in zip(overview, kinds) if k2 == common))
            note = "ODD ONE OUT: %s among %d other channels (%s)" % (k, kinds.count(common), "/".join(others))
            for lab, rs in per_signal:
                if lab != o["label"]:
                    continue
                best = None
                for r in rs:
                    if (k == "speech" and "voice" in r.name) or (k != "speech" and r.score > 0.2):
                        if best is None or r.score > best.score:
                            best = r
                if best:
                    best.score = max(best.score, 0.9)
                    best.summary = note + ". " + best.summary
            print("  -> %s %s" % (o["label"], note))


def overview_lines(overview):
    if not overview:
        return []
    out = ["%-4s %-16s %-11s %-9s %-26s %-10s %s" % ("#", "frequency", "bandwidth", "SNR", "modulation",
                                                     "content", "audio")]
    for i, o in enumerate(overview):
        out.append("%-4s %-16s %-11s %-9s %-26s %-10s %s%s" % (
            i + 1, o["label"], MID.fmt_hz(o["bw"]), "%.0f dB" % o["snr_db"], o["modulation"][:26],
            o["content"], os.path.relpath(o["wav"], os.path.dirname(o["outdir"])) if o.get("wav") else "-",
            "   <== ODD ONE OUT" if o.get("odd") else ""))
    return out


# =============================================================================
#  Main
# =============================================================================

def run_triage(x, fs, center_freq, outdir, args, input_name, audio=None):
    os.makedirs(outdir, exist_ok=True)
    meta = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), input=input_name,
                fs=fs, duration_s=len(x) / fs, center_freq=center_freq)
    per_signal = []
    overview = []
    if audio is not None:
        print("Mono audio input: running the audio scenarios directly")
        res, _c = audio_suite(audio, fs, outdir, "audio", args.flag_regex, 1.0)
        per_signal.append(("audio", res))
    else:
        sigs, (f, p) = discover_signals(x, fs, args.max_signals, args.min_snr)
        if getattr(args, "channels", None):
            sigs = manual_channels(args.channels, args.channel_bw, center_freq, fs, f, p)
        S, _ = D.save_spectrogram(os.path.join(outdir, "capture_waterfall.png"),
                                  x[: int(min(len(x), 20 * fs))], fs, 1024)
        ps_all = D.painting_score(S)
        if sigs and ps_all > 0:
            ps_ = D.movavg(p, 5)
            occ = np.flatnonzero(ps_ > np.percentile(ps_, 3) * 10 ** 0.6)
            lo, hi = f[occ[0]], f[occ[-1]]
            span = max(hi - lo, 1.0)
            sub = channelize(x[: int(min(len(x), 10 * fs))], fs, 0.5 * (lo + hi), 0.6 * span,
                             min(fs, max(4 * span, 8000)))
            ps_all *= envelope_gate(sub, min(fs, max(4 * span, 8000)), span)
        if len(sigs) >= 3:
            bws = np.array([s_["bw"] for s_ in sigs])
            if bws.max() > 4 * bws.min():
                # several transmitters of very different widths: a band full of
                # stations, not one painted image (whose pixels are similar tones)
                ps_all *= 0.2
        glob = [Result("whole capture: spectrum painting (image in waterfall)",
                       float(np.clip(ps_all, 0, 1)) * 0.95,
                       "painting score %.2f across the capture - see capture_waterfall.png" % ps_all,
                       files=[os.path.join(outdir, "capture_waterfall.png")])]
        if not sigs:
            print("No signals above %.0f dB found. Try more gain, another frequency, or --min-snr 5." %
                  args.min_snr)
        print("Found %d signal(s):" % len(sigs))
        for i, s in enumerate(sigs):
            print("  #%d  offset %s  bw %s  SNR %.0f dB  duty %.0f%%" % (
                i + 1, MID.fmt_hz(s["fc"]), MID.fmt_hz(s["bw"]), s["snr_db"], 100 * s["duty"]))
        per_signal.append(("whole capture", glob))
        if getattr(args, "sigmf", None):
            per_signal.append(("SigMF metadata", sigmf_results(args.sigmf, outdir, center_freq)))
        for s in sigs:          # free spectrum around each signal, for wider audio channels
            s["room"] = min([abs(o["fc"] - s["fc"]) - o["bw"] / 2 for o in sigs if o is not s] or [fs / 2])
        for i, s in enumerate(sorted(sigs, key=lambda s_: s_["fc"])):
            print("Channel #%d of %d" % (i + 1, len(sigs)))
            res, label, ov = triage_signal(x, fs, s, os.path.join(outdir, "signal%02d" % (i + 1)),
                                           args.flag_regex, center_freq)
            per_signal.append((label, res))
            overview.append(ov)
        odd_one_out(overview, per_signal)
    # a clear waterfall painting makes the per-signal demod results artefacts
    ps_all = max([r.score for lab, rs in per_signal if lab == "whole capture" for r in rs] or [0])
    if ps_all > 0.45:
        for lab, rs in per_signal:
            if lab == "whole capture":
                continue
            for r in rs:
                if not any(k in r.name for k in ("AX.25", "POCSAG", "RDS", "SSTV", "HDLC", "embedded")):
                    r.score *= (1 - 0.5 * ps_all)
    if getattr(args, "transcribe", "auto") not in ("off", False):
        transcribe_best(per_signal, "on" if args.transcribe in ("on", True) else "auto")
    img = image_postprocess(per_signal, args.flag_regex)
    if img:
        per_signal.append(("images & files", img))
    flags = []
    for _, rs in per_signal:
        flags += collect_flags(rs, args.flag_regex)
    flags = dedupe_flags(flags)
    write_report(outdir, meta, per_signal, flags, overview)
    print_summary(per_signal, flags, outdir, overview=overview)
    return per_signal, flags


MEDIA_EXT = (".ts", ".m2ts", ".mts", ".mpg", ".mpeg", ".mp4", ".mkv", ".avi", ".mov", ".ac3", ".mp3",
             ".flac", ".ogg", ".m4a")


def run_media(path, outdir, args):
    """A transport stream / media file (e.g. from a DVB-T or ATSC receiver):
    ffmpeg pulls out every audio track as uncompressed WAV (as in
    `ffmpeg -i x.ts -map 0:1 track1.wav`) and frames from every video track;
    each track then goes through the audio scenarios, frames through OCR/QR."""
    os.makedirs(outdir, exist_ok=True)
    meta = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), input=path, fs=0,
                duration_s=0, center_freq=None)
    ex = X.ffmpeg_extract(path, os.path.join(outdir, "tracks"))
    if ex is None:
        sys.exit(X.missing_note("ffmpeg"))
    streams = ex["info"].get("streams", [])
    print("Media file with %d stream(s):" % len(streams))
    for st in streams:
        print("  0:%s %s %s %s" % (st.get("index"), st.get("codec_type"), st.get("codec_name"),
                                   ("%s Hz" % st.get("sample_rate")) if st.get("sample_rate") else
                                   ("%sx%s" % (st.get("width"), st.get("height")))))
    per_signal = []
    for idx, wav, rate in ex["audio"]:
        a, fs = X.read_wav(wav)
        meta["duration_s"] = max(meta["duration_s"], len(a) / fs)
        print("Audio track 0:%d (%g Hz, %.1f s)" % (idx, fs, len(a) / fs))
        res, _c = audio_suite(a, fs, os.path.join(outdir, "track%d" % idx), "track 0:%d" % idx, args.flag_regex, 1.0)
        res.append(Result("track 0:%d: audio extracted" % idx, 0.2, "uncompressed copy %s" % os.path.basename(wav),
                          files=[wav]))
        per_signal.append(("audio 0:%d" % idx, res))
    for idx, pngs in ex["video"]:
        per_signal.append(("video 0:%d" % idx, [Result("video track 0:%d: frames" % idx, 0.3,
                                                         "%d frame(s) extracted - look at them" % len(pngs),
                                                         files=pngs)]))
    if getattr(args, "transcribe", "auto") not in ("off", False):
        transcribe_best(per_signal, "on" if args.transcribe in ("on", True) else "auto")
    img = image_postprocess(per_signal, args.flag_regex)
    if img:
        per_signal.append(("images & files", img))
    flags = []
    for _, rs in per_signal:
        flags += collect_flags(rs, args.flag_regex)
    flags = dedupe_flags(flags)
    write_report(outdir, meta, per_signal, flags, [])
    print_summary(per_signal, flags, outdir)
    return per_signal, flags


def transcribe_best(per_signal, mode="auto", max_channels=12):
    """Transcribe every channel that carries speech (plausible demodulation,
    or a strong voice score), pick the variant that reads best (as received,
    cleaned, reversed, spectrum-inverted), rebuild spoken flags, and decode
    flags read out in the phonetic alphabet ("the flag is: november ...")."""
    def ctf_words(text):
        t = text.lower()
        return (sum(t.count(w_) for w_ in ("flag", "challenge", "number", "identification", "brace",
                                           "underscore", "curly")) + 0.5 * sum(w_ in D.NATO for w_ in t.split()))

    cands = []
    for _, rs in per_signal:
        for r in rs:
            if not (r.name.endswith("voice / speech") and r.files):
                continue
            content = r.details.get("content", {})
            # every plausible demodulation that is not noise or a pure tone: music
            # beds, stereo L-R and narrowband speech are often misjudged, and a
            # quick transcription is cheap compared with a missed flag
            plausible = content.get("plaus", 0) >= 0.5 and content.get("label") not in ("noise", "silence",
                                                                                        "tone(s)")
            if mode == "on" or plausible or r.score >= 0.5:
                cands.append(r)
    cands = sorted(cands, key=lambda r: -r.score)[:max_channels]
    chosen = []
    for r in cands:                     # pass 1: which version of the audio reads best
        content = r.details.get("content", {})
        tries = [("as received", content.get("wav_raw") or r.files[0])]
        if len(r.files) > 1 and r.files[0] != tries[0][1]:
            tries.append(("cleaned", r.files[0]))
        tries += list(content.get("variants", []))
        best = None
        for k, (name, path) in enumerate(tries):
            tr = D.transcribe(path)
            if tr is None:
                print("[!] no speech recogniser: pip install pocketsphinx (offline) or openai-whisper")
                return
            flag = D.spoken_to_flag(tr)
            # CTF keywords decide; general "Englishness" only breaks ties (reversed
            # gibberish is full of short common words)
            score = (3 if flag else 0) + ctf_words(tr.get("text", "")) + 0.1 * D.english_score(tr.get("text", ""))
            if k > 0 and name not in ("cleaned",):
                score -= 0.5                     # a transformed variant must clearly read better
            if best is None or score > best[0]:
                best = (score, name, tr, flag, path)
            if k == 0 and ctf_words(tr.get("text", "")) >= 2:
                break                            # as received already reads as a CTF message
        chosen.append((r,) + best[1:])
    # pass 2: phonetic-alphabet flags, one process per CPU (each is ~a minute)
    jobs = [c[4] for c in chosen if ctf_words(c[2]["text"]) >= 2]
    phon = {}
    if jobs:
        import concurrent.futures as cf
        workers = max(1, min(len(jobs), os.cpu_count() or 1))
        try:
            with cf.ProcessPoolExecutor(workers) as ex:
                for path, ph in zip(jobs, ex.map(D.phonetic_flag_robust, jobs)):
                    phon[path] = ph
        except Exception:
            phon = {path: D.phonetic_flag_robust(path) for path in jobs}
    for r, name, tr, flag, path in chosen:
        txt = "TRANSCRIPT (%s, %s): %s" % (tr["engine"], name, tr["text"])
        if tr.get("prefix_guess"):
            txt += "\nPrefix re-scored against known CTF prefixes: %s" % tr["prefix_guess"]
        if flag:
            txt += "\nRECONSTRUCTED FLAG: %s   (speech recognition - confirm by listening)" % flag
        ph = phon.get(path)
        if ph and len(ph["letters"]) >= 6:
            num = re.search(r"challenge number (\w+)", tr["text"])
            txt += ("\nPHONETIC ALPHABET (%s, %s): %s\nRECONSTRUCTED FLAG: %s   (spelled with the NATO "
                    "alphabet%s - confirm by listening)" % (
                        ph["engine"], name, " ".join(D.NATO_INV.get(c, c) for c in ph["letters"]),
                        ph["flag"], ", challenge %s" % num.group(1) if num else ""))
            if ph.get("uncertain", ph["letters"]) != ph["letters"]:
                txt += ("\n  letters the recogniser was unsure of: %s  (listen to %s; Whisper "
                        "is more accurate: pip install openai-whisper)" % (ph["uncertain"], os.path.basename(path)))
            r.score = max(r.score, 0.9)
        if name != "as received":
            r.summary = "SPEECH IS %s. " % name.upper() + r.summary
        r.text = (r.text + "\n" if r.text else "") + txt
        print("Transcript of %s:\n  %s" % (r.name, txt.replace("\n", "\n  ")))


def main():
    ap = argparse.ArgumentParser(description="RF CTF signal triage",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    g = ap.add_argument_group("input")
    g.add_argument("--file", help="I/Q recording (.cfile/.complex/.cu8/.cs8/.complex16s/..., .wav, "
                                  ".sigmf-data/.sigmf-meta (rate, type and frequency read from the "
                                  "metadata), or .ts/.mp4 media)")
    g.add_argument("--format", default="auto", choices=["auto", "fc32", "cs8", "cu8", "cs16"])
    g.add_argument("--samp-rate", type=float, default=None)
    g.add_argument("--freq", type=float, default=None, help="centre frequency (for absolute labels)")
    g.add_argument("--max-seconds", type=float, default=180.0,
                   help="seconds of the recording to analyse (default 180; long SSTV needs ~120)")
    g.add_argument("--live", action="store_true", help="record --dwell seconds at --freq, then triage")
    g.add_argument("--scan", nargs=2, type=float, metavar=("START", "STOP"),
                   help="sweep a band, then record and triage the strongest signals")
    g.add_argument("--dwell", type=float, default=20.0, help="seconds to record per signal (live/scan)")
    g.add_argument("--scan-top", type=int, default=2, help="how many scan hits to record")
    g.add_argument("--source", choices=["osmosdr", "uhd", "soapy"], default="osmosdr")
    g.add_argument("--device-args", default="")
    g.add_argument("--gain", type=float, default=30.0)
    g.add_argument("--ppm", type=float, default=0.0)
    a = ap.add_argument_group("analysis")
    a.add_argument("--max-signals", type=int, default=12, help="max channels to analyse")
    a.add_argument("--min-snr", type=float, default=8.0)
    a.add_argument("--channels", help="analyse these frequencies only: comma list, absolute (with --freq) "
                                      "or offsets from centre, e.g. -160e3,180e3")
    a.add_argument("--channel-bw", type=float, default=None, help="bandwidth for --channels (default: measured)")
    a.add_argument("--flag-regex", default=D.DEFAULT_FLAG_RE)
    a.add_argument("--out", default="ctf_out")
    a.add_argument("--transcribe", choices=["auto", "on", "off"], default="auto",
                   help="speech-to-text of voice channels (Whisper if installed, else offline "
                        "pocketsphinx: pip install pocketsphinx). auto = only clear speech")
    a.add_argument("--deps", action="store_true", help="show which external tools are installed, then exit")
    args = ap.parse_args()
    if args.deps:
        print("Dependencies (ok = found):\n" + X.report())
        return

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(args.out, stamp)

    if args.file and os.path.splitext(args.file)[1].lower() in MEDIA_EXT:
        run_media(args.file, outdir, args)
    elif args.file:
        x, fs, cf, is_audio, audio = load_input(args)
        print("Loaded %s: %d samples @ %g sps (%.2f s)" % (args.file, len(x), fs, len(x) / fs))
        run_triage(x, fs, cf, outdir, args, args.file, audio)
    elif args.live:
        if args.freq is None or args.samp_rate is None:
            sys.exit("--live needs --freq and --samp-rate")
        x = live_capture(args, args.freq, args.dwell)
        os.makedirs(outdir, exist_ok=True)
        x.tofile(os.path.join(outdir, "capture.cfile"))
        run_triage(x, args.samp_rate, args.freq, outdir, args, "live %s" % MID.fmt_hz(args.freq))
    elif args.scan:
        if args.samp_rate is None:
            args.samp_rate = 2.4e6
        print("Scanning %s - %s" % (MID.fmt_hz(args.scan[0]), MID.fmt_hz(args.scan[1])))
        hits, (sf, sp) = scan_band(args)
        os.makedirs(outdir, exist_ok=True)
        np.savetxt(os.path.join(outdir, "scan_spectrum.csv"), np.c_[sf, 10 * np.log10(sp + EPS)],
                   delimiter=",", header="freq_hz,power_db")
        if not hits:
            sys.exit("No signals found in the scan.")
        for h in hits[: args.scan_top]:
            print("Recording %s (bw %s, SNR %.0f dB) for %.0f s" % (MID.fmt_hz(h["freq"]), MID.fmt_hz(h["bw"]),
                                                                   h["snr"], args.dwell))
            tune = h["freq"] + 0.25 * args.samp_rate   # keep the signal off the DC spike
            x = live_capture(args, tune, args.dwell)
            sub = os.path.join(outdir, "%d" % int(h["freq"]))
            os.makedirs(sub, exist_ok=True)
            x.tofile(os.path.join(sub, "capture.cfile"))
            run_triage(x, args.samp_rate, tune, sub, args, "scan hit %s" % MID.fmt_hz(h["freq"]))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
