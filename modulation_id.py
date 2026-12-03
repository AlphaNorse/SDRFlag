#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
modulation_id.py - Blind modulation identifier for GNU Radio, with URH hints.

Takes I/Q from a live SDR (osmosdr / UHD / SoapySDR) or a recording, finds
transmissions (bursts), and for each one estimates:

  * modulation family and order: OOK/ASK, 2-FSK / 4-FSK (incl. GFSK/MSK),
    BPSK / QPSK / 8PSK, QAM, plain carrier
  * carrier offset, occupied bandwidth, SNR
  * symbol rate and samples per symbol
  * FSK deviation and modulation index
  * line coding: NRZ, Manchester, PWM, pulse-distance (PPM), plus preamble
  * the settings to type into Universal Radio Hacker (URH): Modulation,
    Bits/Symbol, Samples/Symbol, Noise, Tolerance, Decoding / Substitution

It can also write each detected burst, shifted to 0 Hz and filtered, as a
.complex file that URH opens directly (`--save-bursts DIR`).

How it classifies (all blind, no training data needed):
  1. Burst detection on a long-averaged power envelope (noise floor vs. signal).
  2. On/off structure inside a burst  -> OOK when the gaps reach the noise floor
     and the pulse/gap lengths fit integer multiples of one symbol time.
  3. Instantaneous-frequency histogram -> 2 or 4 separated clusters = FSK.
  4. M-th power spectral lines: a tone in x^2 = BPSK, x^4 = QPSK, x^8 = 8PSK
     (a tone in x^1 alone = unmodulated carrier). Multi-level amplitude with
     an x^4 line = QAM.
  5. Symbol rate from run lengths of the sliced signal (ASK/FSK) or from the
     cyclostationary line of the envelope (PSK).

Requirements: GNU Radio 3.9/3.10 (gr, blocks, filter) and numpy.
Optional:     gr-osmosdr (RTL-SDR, HackRF, Airspy...), gr-uhd, gr-soapy.

Examples
--------
  # Analyse a URH / HackRF recording
  python3 modulation_id.py --file remote.complex16s --samp-rate 2e6 --freq 433.92e6

  # WAV recording (SDR#, SDR++, HDSDR, SDRuno...): sample rate is read from the header
  python3 modulation_id.py --file baseband_48k.wav

  # Live RTL-SDR, 2 s windows, keep analysing until Ctrl-C, save bursts for URH
  python3 modulation_id.py --source osmosdr --device-args "rtl=0" \
      --freq 433.92e6 --samp-rate 1e6 --gain 30 --capture 2 --loop \
      --lo-offset 200e3 --save-bursts ./bursts

  # HackRF via SoapySDR
  python3 modulation_id.py --source soapy --device-args "driver=hackrf" \
      --freq 868.3e6 --samp-rate 2e6 --gain 30

  # Check the classifier on synthetic signals (no SDR needed)
  python3 modulation_id.py --selftest

Tips
----
  * Use manual gain. AGC pumps on bursty signals and makes OOK look like ASK.
  * RTL-SDR has a DC spike at the tuned frequency: use --lo-offset so the
    signal is not sitting on it (the report gives the absolute frequency).
  * Capture at least 4-10x the expected signal bandwidth.
  * PSK in URH only demodulates cleanly when the carrier is at 0 Hz, which is
    why the burst files saved by --save-bursts are already frequency-shifted.
"""

import argparse
import json
import math
import os
import sys
import threading
import time
from collections import Counter

import numpy as np

try:
    from gnuradio import gr, blocks
    HAVE_GR = True
except ImportError:  # analysis core and --selftest still work without GR
    HAVE_GR = False
    gr = None
    blocks = None

EPS = 1e-20


# =============================================================================
#  Small DSP helpers (numpy only)
# =============================================================================

def moving_average(x, n):
    """Centered moving average via cumulative sum; output has len(x)."""
    x = np.asarray(x)
    n = int(max(1, min(int(n), len(x))))
    if n <= 1:
        return x.astype(np.complex128 if np.iscomplexobj(x) else np.float64)
    dt = np.complex128 if np.iscomplexobj(x) else np.float64
    c = np.cumsum(np.concatenate(([0], x.astype(dt))))
    y = (c[n:] - c[:-n]) / n
    left = (n - 1) // 2
    right = n - 1 - left
    return np.concatenate((np.full(left, y[0]), y, np.full(right, y[-1])))


def fft_lowpass(x, fs, cutoff, trans_frac=0.2):
    """Zero-phase low pass with a raised-cosine transition band
    (width trans_frac*cutoff, centred on cutoff)."""
    n = len(x)
    if cutoff >= fs / 2:
        return x.copy()
    f = np.abs(np.fft.fftfreq(n, 1.0 / fs))
    trans = max(trans_frac * cutoff, 4.0 * fs / n)
    r = np.clip((f - (cutoff - trans / 2)) / trans, 0.0, 1.0)
    h = 0.5 * (1 + np.cos(np.pi * r))
    return np.fft.ifft(np.fft.fft(x) * h)


def shift_and_filter_long(x, fs, fc, cutoff, chunk=1 << 20, ov=8192, trans_frac=1.0):
    """Mix x down by fc and low-pass it, in overlapping chunks (long captures)."""
    out = np.empty(len(x), np.complex64)
    pos = 0
    while pos < len(x):
        a = max(0, pos - ov)
        b = min(len(x), pos + chunk + ov)
        t = np.arange(a, b) / fs
        y = fft_lowpass(x[a:b].astype(np.complex128) * np.exp(-2j * np.pi * fc * t), fs, cutoff, trans_frac)
        e = min(len(x), pos + chunk)
        out[pos:e] = y[pos - a:pos - a + (e - pos)]
        pos = e
    return out


def welch_psd(x, fs, nfft):
    """Averaged periodogram. White noise of power P gives a flat level P."""
    x = np.asarray(x)
    nfft = int(min(nfft, len(x)))
    nfft = max(16, 1 << int(np.floor(np.log2(max(nfft, 16)))))
    if len(x) < nfft:
        x = np.concatenate((x, np.zeros(nfft - len(x), x.dtype)))
    win = np.hanning(nfft)
    step = nfft // 2
    nseg = max(1, (len(x) - nfft) // step + 1)
    nseg = min(nseg, 512, max(1, (1 << 22) // nfft))
    starts = np.linspace(0, len(x) - nfft, nseg).astype(int)
    segs = np.stack([x[s:s + nfft] for s in starts]) * win
    p = np.mean(np.abs(np.fft.fft(segs, axis=1)) ** 2, axis=0) / np.sum(win ** 2)
    f = np.fft.fftfreq(nfft, 1.0 / fs)
    return np.fft.fftshift(f), np.fft.fftshift(p)


def runs_of(seq):
    """Run-length encode an integer sequence -> (values, lengths, starts)."""
    seq = np.asarray(seq)
    if len(seq) == 0:
        return np.array([], int), np.array([], int), np.array([], int)
    idx = np.flatnonzero(np.diff(seq)) + 1
    starts = np.concatenate(([0], idx))
    ends = np.concatenate((idx, [len(seq)]))
    return seq[starts], ends - starts, starts


def merge_short_runs(vals, lens, min_len, passes=3):
    """Absorb runs shorter than min_len (noise glitches) into a neighbour."""
    vals = list(map(int, vals))
    lens = list(map(int, lens))
    for _ in range(passes):
        if len(lens) < 3:
            break
        nv, nl = [], []
        for v, l in zip(vals, lens):
            if l < min_len and nl:
                nl[-1] += l                    # give glitch to previous run
            elif nl and nv[-1] == v:
                nl[-1] += l
            else:
                nv.append(v)
                nl.append(l)
        # merge equal neighbours created by absorption
        mv, ml = [nv[0]], [nl[0]]
        for v, l in zip(nv[1:], nl[1:]):
            if v == mv[-1]:
                ml[-1] += l
            else:
                mv.append(v)
                ml.append(l)
        if len(ml) == len(lens):
            vals, lens = mv, ml
            break
        vals, lens = mv, ml
    return np.array(vals, int), np.array(lens, int)


def morph_clean(mask, min_gap, min_on):
    """Fill off-gaps < min_gap, then drop on-runs < min_on (boolean mask)."""
    v, l, s = runs_of(mask.astype(np.int8))
    m = mask.copy()
    for vi, li, si in zip(v, l, s):
        if vi == 0 and li < min_gap and si > 0 and si + li < len(mask):
            m[si:si + li] = True
    v, l, s = runs_of(m.astype(np.int8))
    for vi, li, si in zip(v, l, s):
        if vi == 1 and li < min_on:
            m[si:si + li] = False
    return m


def hist_peaks(v, bins=128, smooth=2.0, min_height=0.12, valley=0.6, min_weight=0.06):
    """Find well-separated modes of a 1-D distribution.

    Returns a list of dicts {center, height, weight} sorted by center.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 50:
        return []
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi <= lo:
        return [dict(center=float(lo), height=1.0, weight=1.0)]
    span = hi - lo
    lo, hi = lo - 0.1 * span, hi + 0.1 * span
    h, edges = np.histogram(v, bins=bins, range=(lo, hi))
    centers = 0.5 * (edges[1:] + edges[:-1])
    k = np.arange(-int(3 * smooth), int(3 * smooth) + 1)
    g = np.exp(-0.5 * (k / smooth) ** 2)
    hs = np.convolve(h.astype(float), g / g.sum(), mode="same")
    hmax = hs.max()
    if hmax <= 0:
        return []
    cand = [i for i in range(len(hs))
            if hs[i] >= min_height * hmax
            and (i == 0 or hs[i] >= hs[i - 1])
            and (i == len(hs) - 1 or hs[i] > hs[i + 1])]
    # merge peaks without a deep enough valley between them
    merged = True
    while merged and len(cand) > 1:
        merged = False
        for j in range(len(cand) - 1):
            a, b = cand[j], cand[j + 1]
            vmin = hs[a:b + 1].min()
            if vmin > valley * min(hs[a], hs[b]):
                cand.pop(j + 1 if hs[a] >= hs[b] else j)
                merged = True
                break
    if not cand:
        return []
    pc = centers[cand]
    # weights: fraction of samples closest to each peak
    mids = 0.5 * (pc[1:] + pc[:-1])
    assign = np.searchsorted(mids, v)
    w = np.bincount(assign, minlength=len(pc)) / len(v)
    out = [dict(center=float(c), height=float(hs[i] / hmax), weight=float(wi))
           for c, i, wi in zip(pc, cand, w)]
    return [p for p in out if p["weight"] >= min_weight]


def tone_score(z, fs, nmax=1 << 16):
    """How strongly z contains a single spectral line.

    Returns (score_dB, freq_Hz). ~0 dB for noise, >10 dB means a clear line.
    """
    n = len(z)
    if n > nmax:
        s = (n - nmax) // 2
        z = z[s:s + nmax]
        n = nmax
    if n < 64:
        return 0.0, 0.0
    Z = np.abs(np.fft.fft(z * np.hanning(n))) ** 2
    i = int(np.argmax(Z))
    pk = Z[i - 1] + Z[i] + Z[(i + 1) % n]
    # compare against the local spectral floor around the peak (median of
    # +/-256 bins, excluding the peak itself), so a coloured/band-limited
    # spectrum does not look like a tone
    k = np.arange(i - 256, i + 257) % n
    k = k[np.abs(np.arange(-256, 257)) > 4]
    floor = 3.0 * np.median(Z[k]) / np.log(2) + EPS
    score = 10 * np.log10(pk / floor + EPS) - 10 * np.log10(np.log(n))
    # parabolic interpolation of the peak frequency
    a, b, c = np.log(Z[i - 1] + EPS), np.log(Z[i] + EPS), np.log(Z[(i + 1) % n] + EPS)
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    f = np.fft.fftfreq(n, 1.0 / fs)[i] + d * fs / n
    return float(score), float(f)


def estimate_unit(lengths, max_units=40):
    """Estimate the basic symbol time from run lengths.

    Searches for the largest T such that every run is close to an integer
    multiple of T. Returns (T_samples, fit_error) or (None, None).
    fit_error is the mean deviation in symbol units (<0.1 good, >0.2 poor).
    """
    r = np.asarray(lengths, float)
    r = r[r > 0]
    if len(r) < 4:
        return None, None
    b = np.percentile(r, 5) if len(r) >= 20 else r.min()
    if b <= 0:
        return None, None
    rr = r[r <= max_units * b]
    if len(rr) < 3:
        rr = r
    cands = b * np.linspace(1.15, 0.3, 341)
    errs = np.empty(len(cands))
    for k, T in enumerate(cands):
        u = rr / T
        n = np.maximum(1.0, np.round(u))
        errs[k] = np.mean(np.abs(u - n) / np.sqrt(n))
    # prefer the largest T whose error is within 20% of the best one
    emin = errs.min()
    ok = np.flatnonzero(errs <= emin * 1.2 + 0.01)
    T = cands[ok[0]]
    for _ in range(3):  # least-squares refinement
        n = np.maximum(1.0, np.round(rr / T))
        T = rr.sum() / n.sum()
    u = rr / T
    n = np.maximum(1.0, np.round(u))
    err = float(np.mean(np.abs(u - n)))
    return float(T), err


def robust_unit(vals, lens, min_len0, max_runs_needed=8):
    """Estimate the symbol time while progressively removing glitches.

    Tries increasing glitch sizes; accepts the first estimate whose symbol time
    is clearly longer than the glitches removed. Returns (T, err, vals, lens).
    """
    best = (None, None, vals, lens)
    m = max(1.0, float(min_len0))
    for _ in range(10):
        v, l = merge_short_runs(vals, lens, int(math.ceil(m)))
        if len(l) < max_runs_needed:
            break
        core = l[1:-1] if len(l) > 6 else l
        T, err = estimate_unit(core)
        if T and err is not None:
            if best[0] is None or err < best[1] - 0.02:
                best = (T, err, v, l)
            if T >= 2.5 * m and err < 0.15:
                return T, err, v, l
        m *= 1.6
    return best


def bits_to_hex(bits):
    if not bits:
        return ""
    b = bits + "0" * ((-len(bits)) % 4)
    return "".join("%x" % int(b[i:i + 4], 2) for i in range(0, len(b), 4))


def fmt_hz(f):
    if f is None:
        return "?"
    a = abs(f)
    if a >= 1e9:
        return "%.6f GHz" % (f / 1e9)
    if a >= 1e6:
        return "%.4f MHz" % (f / 1e6)
    if a >= 1e3:
        return "%.2f kHz" % (f / 1e3)
    return "%.1f Hz" % f


def fmt_baud(r):
    if r is None:
        return "?"
    return "%.2f kBd" % (r / 1e3) if r >= 1e3 else "%.1f Bd" % r


# =============================================================================
#  Line-coding analysis (what to pick in URH's "Decoding" box)
# =============================================================================

def analyze_line_code(vals, units, family, bits_per_symbol=1):
    """vals: level per run, units: run length in symbols (int)."""
    res = dict(coding="NRZ", detail="", preamble="", bits="", hex="",
               urh_decoding="Non Return To Zero (NRZ)", substitution=None)
    vals = list(map(int, vals))
    units = [int(max(1, u)) for u in units]
    if len(units) < 4:
        res["detail"] = "too few symbols to judge the line code"
        return res

    # Split into frames on very long gaps (OOK inter-frame / sync gaps).
    gap_units = 12 if family == "ASK" else 10 ** 9
    frames, cur = [], []
    for v, u in zip(vals, units):
        if v == 0 and u > gap_units:
            if cur:
                frames.append(cur)
            cur = []
        else:
            cur.append((v, u))
    if cur:
        frames.append(cur)
    frames = [f for f in frames if len(f) >= 4] or [list(zip(vals, units))]
    frame = max(frames, key=lambda f: sum(u for _, u in f))
    fv = [v for v, _ in frame]
    fu = [u for _, u in frame]

    if bits_per_symbol > 1:
        sym = []
        for v, u in zip(fv, fu):
            sym += [v] * min(u, 16)
        bits = "".join(format(s, "0%db" % bits_per_symbol) for s in sym)
        res.update(bits=bits[:256], hex=bits_to_hex(bits[:256]),
                   detail="%d-level symbols, %d bits/symbol (NRZ)" % (2 ** bits_per_symbol, bits_per_symbol))
        return res

    stream = "".join(str(v) * min(u, 32) for v, u in zip(fv, fu))

    # Preamble: leading alternating symbols
    n_alt = 1
    while n_alt < len(stream) and stream[n_alt] != stream[n_alt - 1]:
        n_alt += 1
    if n_alt >= 8:
        res["preamble"] = "%d alternating symbols (%s...)" % (n_alt, stream[:8])

    inner = fu[1:-1] if len(fu) > 4 else fu
    frac12 = np.mean([u in (1, 2) for u in inner])
    has2 = any(u == 2 for u in inner)

    # --- Manchester -----------------------------------------------------
    best_pair, best_off = 0.0, 0
    for off in (0, 1):
        s = stream[off:]
        s = s[:len(s) // 2 * 2]
        if len(s) >= 8:
            pairs = [s[i] != s[i + 1] for i in range(0, len(s), 2)]
            frac = float(np.mean(pairs))
            if frac > best_pair:
                best_pair, best_off = frac, off
    if frac12 >= 0.93 and has2 and best_pair >= 0.9:
        s = stream[best_off:]
        s = s[:len(s) // 2 * 2]
        dec = "".join("1" if s[i:i + 2] == "10" else "0" for i in range(0, len(s), 2)
                      if s[i] != s[i + 1])
        res.update(coding="Manchester",
                   detail="runs are only 1T/2T and %.0f%% of symbol pairs are 01/10" % (100 * best_pair),
                   urh_decoding="Manchester I (try Manchester II if bits come out inverted)",
                   bits=dec[:256], hex=bits_to_hex(dec[:256]))
        return res

    # --- PWM / pulse-distance (OOK only) --------------------------------
    if family == "ASK":
        pairs = []
        for i in range(len(fv) - 1):
            if fv[i] == 1 and fv[i + 1] == 0:
                pairs.append((fu[i], fu[i + 1]))
        if len(pairs) >= 6:
            hc = Counter(h for h, _ in pairs)
            lc = Counter(l for _, l in pairs)
            n = len(pairs)
            htop = hc.most_common(2)
            ltop = lc.most_common(2)
            periods = Counter(h + l for h, l in pairs)
            pmode, pcnt = periods.most_common(1)[0]
            near = sum(c for p, c in periods.items() if abs(p - pmode) <= 1) / n
            if (len(htop) == 2 and htop[0][1] >= 0.15 * n and htop[1][1] >= 0.15 * n
                    and (htop[0][1] + htop[1][1]) >= 0.8 * n and near >= 0.75):
                hs, hl = sorted([htop[0][0], htop[1][0]])
                p0 = "1" * hs + "0" * (pmode - hs)
                p1 = "1" * hl + "0" * (pmode - hl)
                dec = "".join("0" if h == hs else "1" for h, _ in pairs if h in (hs, hl))
                res.update(coding="PWM (pulse width)",
                           detail="high pulses of %dT and %dT, constant %dT period" % (hs, hl, pmode),
                           urh_decoding="Substitution",
                           substitution={p0: "0", p1: "1"},
                           bits=dec[:256], hex=bits_to_hex(dec[:256]))
                return res
            if (htop[0][1] >= 0.85 * n and len(ltop) == 2 and ltop[0][1] >= 0.15 * n
                    and ltop[1][1] >= 0.15 * n and (ltop[0][1] + ltop[1][1]) >= 0.8 * n):
                h = htop[0][0]
                ls, ll = sorted([ltop[0][0], ltop[1][0]])
                p0 = "1" * h + "0" * ls
                p1 = "1" * h + "0" * ll
                dec = "".join("0" if l == ls else "1" for _, l in pairs if l in (ls, ll))
                res.update(coding="Pulse-distance / PPM",
                           detail="constant %dT pulses, gaps of %dT and %dT" % (h, ls, ll),
                           urh_decoding="Substitution",
                           substitution={p0: "0", p1: "1"},
                           bits=dec[:256], hex=bits_to_hex(dec[:256]))
                return res

    longest = max(inner) if inner else 0
    detail = "mixed run lengths up to %dT" % longest
    if family == "PSK":
        detail += "; if bits look scrambled try NRZ + Invert / differential decoding"
    res.update(detail=detail, bits=stream[:256], hex=bits_to_hex(stream[:256]))
    return res


# =============================================================================
#  Per-burst classification
# =============================================================================

def occupied_band(f, p, noise, thresholds=(10, 6, 3)):
    """Return (fc, bw, f_lo, f_hi, inband_snr_db) of the signal in a PSD."""
    df = f[1] - f[0]
    ps = moving_average(p, 5)
    noise_v = np.broadcast_to(noise, ps.shape)
    above = None
    for thr_db in thresholds:
        a = ps > noise_v * 10 ** (thr_db / 10)
        if a.sum() >= 2:
            above = a
            break
    if above is None:
        return None
    v, l, s = runs_of(above.astype(np.int8))
    regs = [(si, si + li) for vi, li, si in zip(v, l, s) if vi == 1]
    pw = [float(np.sum(np.clip(p[a:b] - noise_v[a:b], 0, None))) for a, b in regs]
    imax = int(np.argmax(pw))
    keep = [r for r, w in zip(regs, pw)
            if w >= 0.1 * pw[imax] and ((r[1] - r[0]) >= 3 or r == regs[imax])]
    lo = min(r[0] for r in keep)
    hi = max(r[1] for r in keep)
    idx = np.arange(lo, hi)
    w = np.clip(p[idx] - noise_v[idx], 0, None)
    if w.sum() <= 0:
        return None
    fc = float(np.sum(f[idx] * w) / w.sum())
    bw = float((hi - lo) * df)
    snr = 10 * np.log10(w.sum() / (np.sum(noise_v[idx]) + EPS) + EPS)
    return fc, bw, float(f[lo]), float(f[hi - 1]), float(snr)


def slice_runs(levels, min_len):
    v, l, _ = runs_of(levels)
    return merge_short_runs(v, l, max(1, int(min_len)))


def classify_segment(seg, fs, noise_pow, noise_samples=None):
    """Classify a segment with no on/off structure (constant-ish envelope).

    Returns a partial result dict.
    """
    out = dict(features={}, notes=[])
    n = len(seg)
    nfft = int(np.clip(1 << int(round(np.log2(max(n / 16, 1)))), 256, 8192))
    f, p = welch_psd(seg, fs, nfft)
    if noise_samples is not None and len(noise_samples) >= 2 * len(f):
        _, noise = welch_psd(noise_samples, fs, len(f))
        noise = moving_average(noise, 9)
    elif noise_pow is not None:
        noise = noise_pow
    else:
        noise = np.percentile(p, 20)
    ob = occupied_band(f, p, noise)
    if ob is None:
        out.update(family="NONE", modulation="no signal", confidence="-")
        return out
    fc, bw, flo, fhi, snr_in = ob
    df = f[1] - f[0]
    bw = max(bw, 4 * df)
    out.update(carrier_offset_hz=fc, occupied_bw_hz=bw, inband_snr_db=snr_in)

    t = np.arange(n) / fs
    y = seg.astype(np.complex128) * np.exp(-2j * np.pi * fc * t)
    y = fft_lowpass(y, fs, min(fs / 2, 0.65 * bw + 2 * df))
    y /= np.sqrt(np.mean(np.abs(y) ** 2)) + EPS

    # ---- features ---------------------------------------------------------
    w0 = int(max(1, round(0.5 * fs / bw)))
    amp = np.abs(moving_average(y, w0)) if w0 > 1 else np.abs(y)
    amp_cv = float(np.std(amp) / (np.mean(amp) + EPS))
    apk = hist_peaks(amp[::max(1, len(amp) // 200000)], min_height=0.2, valley=0.5, min_weight=0.1)

    d = y[1:] * np.conj(y[:-1])
    fi = np.angle(moving_average(d, w0)) * fs / (2 * np.pi)
    step = max(1, len(fi) // 200000)
    fpk = hist_peaks(fi[::step], min_height=0.12, valley=0.55, min_weight=0.06)

    tones = {}
    for k in (1, 2, 4, 8):
        tones[k] = tone_score(y ** k, fs)
    out["features"].update(
        amp_cv=round(amp_cv, 3), amp_levels=len(apk), freq_levels=len(fpk),
        tone_x1_db=round(tones[1][0], 1), tone_x2_db=round(tones[2][0], 1),
        tone_x4_db=round(tones[4][0], 1), tone_x8_db=round(tones[8][0], 1))
    TONE = 7.0

    # ---- decision tree ------------------------------------------------------
    fam = None
    if len(fpk) >= 2:
        fam = "FSK"
    elif tones[1][0] >= TONE and tones[1][0] >= max(tones[2][0], tones[4][0]) - 3 and amp_cv < 0.25:
        fam = "CW"
    elif tones[2][0] >= TONE:
        fam, order = "PSK", 2
    elif tones[4][0] >= TONE:
        fam, order = ("QAM", 4) if len(apk) >= 2 else ("PSK", 4)
    elif tones[8][0] >= TONE:
        fam, order = "PSK", 8
    elif len(apk) >= 2 and amp_cv > 0.15:
        fam = "ASK"

    if fam == "FSK":
        _classify_fsk(out, y, fi, fpk, fs, bw, w0)
    elif fam in ("PSK", "QAM"):
        _classify_psk(out, y, fs, bw, order, tones, fam)
    elif fam == "ASK":
        _classify_ask_multilevel(out, amp, apk, fs, w0)
    elif fam == "CW":
        out.update(family="CW", modulation="Unmodulated carrier (CW)", confidence="medium",
                   bits_per_symbol=0)
        out["notes"].append("A single steady tone: no digital modulation in this burst "
                            "(or an OOK 'on' period longer than the analysis window).")
    else:
        out.update(family="UNKNOWN", modulation="Unknown", confidence="low", bits_per_symbol=0)
        out["notes"].append("No FSK clusters, no M-th power line and no amplitude levels. "
                            "Could be analog FM/AM, OFDM, DSSS, LoRa/CSS chirps, or SNR too low. "
                            "URH is unlikely to decode this directly.")
    return out


def _classify_fsk(out, y, fi, fpk, fs, bw, w0):
    fpk = sorted(fpk, key=lambda p: -p["weight"])
    if len(fpk) >= 4:
        levels = sorted(p["center"] for p in fpk[:4])
        M = 4
    elif len(fpk) == 3:
        c = sorted(p["center"] for p in fpk)
        sp = np.diff(c)
        if 0.6 < sp[0] / sp[1] < 1.6:
            levels, M = c, 4
            out["notes"].append("Only 3 frequency levels seen; assuming 4-FSK with one rare level.")
        else:
            levels, M = [c[0], c[-1]], 2
    else:
        levels, M = sorted(p["center"] for p in fpk[:2]), 2

    def quantise(fv):
        lv = np.asarray(levels)
        mids = 0.5 * (lv[1:] + lv[:-1])
        return np.searchsorted(mids, fv).astype(np.int8)

    v0, l0, _ = runs_of(quantise(fi))
    T, err, v, l = robust_unit(v0, l0, max(2, w0))
    if T:
        # second pass with smoothing matched to the symbol time
        w1 = int(max(1, round(T / 4)))
        d = y[1:] * np.conj(y[:-1])
        fi2 = np.angle(moving_average(d, w1)) * fs / (2 * np.pi)
        v0, l0, _ = runs_of(quantise(fi2))
        T2, err2, v2, l2 = robust_unit(v0, l0, max(2, 0.3 * T))
        if T2 and abs(T2 - T) / T < 0.3:
            T, err, v, l = T2, err2, v2, l2
        # refine level centres from the samples
        lv = np.asarray(levels)
        q = quantise(fi2)
        sep = (lv[-1] - lv[0]) / (M - 1)
        new = []
        for i, c in enumerate(lv):
            sel = (q == i) & (np.abs(fi2 - c) < 0.35 * sep)
            new.append(float(np.median(fi2[sel])) if sel.sum() > 20 else float(c))
        levels = new
        fi = fi2

    lv = np.asarray(levels)
    dev = float((lv[-1] - lv[0]) / 2)
    sep = (lv[-1] - lv[0]) / (M - 1)
    between = np.ones(len(fi), bool)
    for c in lv:
        between &= np.abs(fi - c) > 0.25 * sep
    trans_frac = float(np.mean(between & (fi > lv[0]) & (fi < lv[-1])))

    rs = fs / T if T else None
    h = (2 * dev / (M - 1)) / rs if rs else None
    name = "%d-FSK" % M
    if h is not None and abs(h - 0.5) < 0.08 and M == 2:
        name += " (MSK/GMSK, h~0.5)"
    elif trans_frac > 0.15 and out.get("inband_snr_db", 0) > 18:
        name += " (Gaussian-shaped, GFSK-like)"
    conf = "high" if (T and err is not None and err < 0.12) else ("medium" if T else "low")
    out.update(family="FSK", modulation=name, bits_per_symbol=int(np.log2(M)),
               confidence=conf, samples_per_symbol=T, symbol_rate=rs, fit_error=err,
               deviation_hz=dev, mod_index=h, fsk_levels_hz=[round(c, 1) for c in lv],
               _runs=(v, l))
    out["features"]["transition_frac"] = round(trans_frac, 3)


def _cyclic_rate(sig, fs, fmin, fmax):
    s = sig - np.mean(sig)
    n = min(len(s), 1 << 18)
    s = s[(len(s) - n) // 2:(len(s) - n) // 2 + n]
    S = np.abs(np.fft.rfft(s * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    sel = np.flatnonzero((f >= fmin) & (f <= fmax))
    if len(sel) < 3:
        return None, 0.0
    i = sel[np.argmax(S[sel])]
    score = 10 * np.log10(S[i] / (np.median(S[sel]) + EPS) + EPS)
    if 0 < i < len(S) - 1:
        a, b, c = np.log(S[i - 1] + EPS), np.log(S[i] + EPS), np.log(S[i + 1] + EPS)
        dd = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0
    else:
        dd = 0
    return float(f[i] + dd * fs / n), float(score)


def _classify_psk(out, y, fs, bw, order, tones, fam):
    # remove residual carrier using the M-th power line
    f_res = tones[order][1] / order
    t = np.arange(len(y)) / fs
    y = y * np.exp(-2j * np.pi * f_res * t)
    out["carrier_offset_hz"] = out.get("carrier_offset_hz", 0.0) + f_res

    fmin, fmax = max(bw / 40, 10 * fs / len(y)), min(1.2 * bw, fs / 2)
    r1, s1 = _cyclic_rate(np.abs(y) ** 2, fs, fmin, fmax)
    r2, s2 = _cyclic_rate(np.abs(np.angle(y[1:] * np.conj(y[:-1]))), fs, fmin, fmax)
    rs, sc = (r1, s1) if s1 >= s2 else (r2, s2)
    T = fs / rs if rs else None
    preview = ""
    if T and T >= 2:
        nsym = int((len(y) - T) // T)
        best, best_off = -1, 0
        for off in np.linspace(0, T, 16, endpoint=False):
            idx = (off + np.arange(nsym) * T).astype(int)
            e = np.mean(np.abs(y[idx]) ** 2)
            if e > best:
                best, best_off = e, off
        idx = (best_off + np.arange(nsym) * T).astype(int)
        s = y[idx]
        sa = np.abs(s)
        rings = hist_peaks(sa / (np.mean(sa) + EPS), min_height=0.2, valley=0.6, min_weight=0.08)
        cv_sym = float(np.std(sa) / (np.mean(sa) + EPS))
        out["features"]["sym_amp_cv"] = round(cv_sym, 3)
        if order == 4 and len(rings) >= 2 and cv_sym > 0.15:
            fam = "QAM"
        dphi = np.angle(s[1:] * np.conj(s[:-1]))
        if order == 2:
            preview = "".join("1" if abs(p) > np.pi / 2 else "0" for p in dphi[:256])
        else:
            q = (np.round(dphi / (2 * np.pi / order)) % order).astype(int)
            preview = "".join(str(v) for v in q[:128])
    names = {2: "BPSK", 4: "QPSK", 8: "8PSK"}
    if fam == "QAM":
        name = "QAM (16-QAM or similar: x^4 line + several amplitude rings)"
    else:
        name = names[order]
    conf = "high" if tones[order][0] > 15 else "medium"
    if sc < 8:
        conf = "medium" if conf == "high" else "low"
        out["notes"].append("Symbol-rate line is weak; treat the samples/symbol value as approximate.")
    out.update(family=fam, modulation=name, bits_per_symbol=int(np.log2(order)) if fam == "PSK" else 4,
               confidence=conf, samples_per_symbol=T, symbol_rate=rs, fit_error=None,
               psk_diff_preview=preview)
    out["features"]["symbol_line_db"] = round(sc, 1)


def _classify_ask_multilevel(out, amp, apk, fs, w0):
    lv = sorted(p["center"] for p in apk)
    M = 4 if len(lv) >= 4 else 2
    if M == 2:
        lv = [lv[0], lv[-1]]
    lva = np.asarray(lv)
    mids = 0.5 * (lva[1:] + lva[:-1])
    q = np.searchsorted(mids, amp).astype(np.int8)
    v0, l0, _ = runs_of(q)
    T, err, v, l = robust_unit(v0, l0, max(2, w0))
    depth = 1 - lv[0] / (lv[-1] + EPS)
    out.update(family="ASK", modulation="%d-ASK (depth %.0f%%, not full on/off)" % (M, 100 * depth),
               bits_per_symbol=int(np.log2(M)), confidence="medium" if T else "low",
               samples_per_symbol=T, symbol_rate=fs / T if T else None, fit_error=err,
               _runs=(v, l))


# =============================================================================
#  Whole-capture analysis
# =============================================================================

def analyze_capture(x, fs, center_freq=None, max_bursts=3, max_gap_s=0.005,
                    save_dir=None, log=print):
    """Find bursts in x and classify each. Returns a report dict."""
    x = np.asarray(x, np.complex64)
    report = dict(sample_rate=fs, center_freq=center_freq, n_samples=len(x),
                  duration_s=len(x) / fs, bursts=[], summary=None)
    if len(x) < 2000:
        report["error"] = "capture too short"
        return report

    # Locate the signal in frequency first and band-limit to it, so burst
    # detection works on in-band SNR instead of full-band SNR.
    f_all, p_all = welch_psd(x, fs, 4096)
    nfl = np.percentile(p_all, 30)
    ob = occupied_band(f_all, p_all, nfl, thresholds=(6, 3))
    if ob is not None and ob[1] < 0.6 * fs:
        fc0, bw0 = ob[0], ob[1]
        # generous, smooth filter: keeps OOK edges sharp and avoids ringing
        xe = shift_and_filter_long(x, fs, fc0, min(fs / 2, 1.5 * bw0 + 8 * fs / 4096))
        report["band"] = dict(center_offset_hz=round(fc0, 1), bw_hz=round(bw0, 1))
    else:
        fc0, bw0 = 0.0, fs
        xe = x
    pw = np.abs(xe).astype(np.float64) ** 2
    w_short = int(np.clip(round(0.1 * fs / bw0), 1, max(1, fs * 10e-6)))
    w_long = max(4 * w_short, int(round(fs * 1e-3)))
    p_s = moving_average(pw, w_short)
    db_l = 10 * np.log10(moving_average(pw, w_long) + EPS)
    noise_db = float(np.percentile(db_l, 5))      # in-band noise (envelope domain)
    sig_db = float(np.percentile(db_l, 99.5))
    contrast = sig_db - noise_db
    noise_pow = 10 ** (noise_db / 10)
    packets = []
    mask = None
    if contrast < 6:
        # continuous signal (or nothing at all)
        f, p = welch_psd(x, fs, 4096)
        if 10 * np.log10(p.max() / (np.percentile(p, 20) + EPS)) < 10:
            report["error"] = "no signal found (spectrum is flat). Check frequency/gain."
            return report
        n = min(len(x), 1 << 20)
        packets = [(0, n)]
        report["mode"] = "continuous"
    else:
        thr_db = noise_db + min(max(6.0, 0.5 * contrast), contrast - 3)
        mask = 10 * np.log10(p_s + EPS) > thr_db
        g0 = max(2, 2 * w_short)
        # an on-period must outlast the filter's correlation time (~1/bw),
        # otherwise it is a noise blip
        min_on = max(g0, int(0.8 * fs / bw0))
        mask = morph_clean(mask, g0, min_on)
        v, l, s = runs_of(mask.astype(np.int8))
        ons = [(si, si + li) for vi, li, si in zip(v, l, s) if vi == 1]
        gap = int(max_gap_s * fs)
        for a, b in ons:
            if packets and a - packets[-1][1] < gap:
                packets[-1] = (packets[-1][0], b)
            else:
                packets.append((a, b))
        min_len = max(64, int(fs * 100e-6))
        packets = [p for p in packets if p[1] - p[0] >= min_len]
        report["mode"] = "bursty"
    if not packets:
        report["error"] = "no bursts above the noise floor"
        return report

    report["noise_floor_db"] = round(noise_db, 1)   # in-band
    report["n_bursts_found"] = len(packets)
    energy = lambda p: float(np.sum(pw[p[0]:p[1]]) - (p[1] - p[0]) * noise_pow)
    chosen = sorted(sorted(packets, key=lambda p: -energy(p))[:max_bursts])

    # noise-only samples for a per-bin noise reference (removes DC spike etc.)
    noise_samples = None
    if mask is not None:
        dil = moving_average(mask.astype(float), max(1, int(fs * 1e-3))) > 0
        ns = x[~dil]
        if len(ns) > 4096:
            noise_samples = ns[: 1 << 20]
    if noise_samples is not None:
        raw_noise_pow = float(np.mean(np.abs(noise_samples) ** 2))
    else:  # continuous: estimate full-band noise from the quietest PSD bins
        raw_noise_pow = float(np.percentile(p_all, 20))

    for bi, (a, b) in enumerate(chosen):
        res = classify_burst(x, fs, a, b, mask, p_s, noise_db, raw_noise_pow,
                             noise_samples, center_freq, (fc0, bw0))
        if report["mode"] == "bursty":
            res["snr_db"] = round(10 * np.log10(np.mean(pw[a:b]) / noise_pow - 1 + EPS), 1)
        if res.get("family") == "NONE":
            continue
        res["index"] = len(report["bursts"]) + 1
        if save_dir:
            res["saved_file"] = save_burst(x, fs, a, b, res, save_dir, res["index"])
        report["bursts"].append(res)

    # majority vote across bursts
    mods = Counter(r["modulation"] for r in report["bursts"] if r.get("family") not in ("NONE",))
    if mods:
        top, cnt = mods.most_common(1)[0]
        best = next(r for r in report["bursts"] if r["modulation"] == top)
        report["summary"] = dict(modulation=top, votes="%d/%d" % (cnt, len(report["bursts"])),
                                 urh=best.get("urh"))
    return report


def classify_burst(x, fs, a, b, mask, p_s, noise_db, raw_noise_pow, noise_samples, center_freq,
                   band=(0.0, None)):
    """noise_db: in-band envelope noise (same domain as p_s);
    raw_noise_pow: full-band noise power of the raw samples x."""
    seg = x[a:b]
    res = dict(start_s=round(a / fs, 6), duration_ms=round((b - a) / fs * 1e3, 3), notes=[])

    ook = None
    if mask is not None:
        ook = _try_ook(x, fs, a, b, mask, p_s, noise_db, raw_noise_pow, noise_samples, band)
    if ook is not None:
        res.update(ook)
    else:
        # choose the longest on-stretch if the packet is a train of transmissions
        if mask is not None:
            v, l, s = runs_of(mask[a:b].astype(np.int8))
            on = [(si, si + li) for vi, li, si in zip(v, l, s) if vi == 1]
            off_frac = float(np.sum(l[v == 0])) / (b - a)
            if on and off_frac > 0.2:
                sa, sb = max(on, key=lambda r: r[1] - r[0])
                # only a real train of transmissions if the pieces are long;
                # short pieces are just envelope dips of filtered PSK/QAM
                if (sb - sa) < 0.9 * (b - a) and (sb - sa) >= max(0.3 * (b - a), 0.002 * fs):
                    seg = x[a + sa:a + sb]
                    res["notes"].append("Packet holds %d separate transmissions; analysed the longest "
                                        "(%.2f ms)." % (len(on), (sb - sa) / fs * 1e3))
        r = classify_segment(seg, fs, raw_noise_pow if mask is not None else None, noise_samples)
        res["notes"] = res["notes"] + r.pop("notes", [])
        res.update(r)

    # line coding
    runs = res.pop("_runs", None)
    T = res.get("samples_per_symbol")
    if runs is not None and T:
        v, l = runs
        units = np.maximum(1, np.round(np.asarray(l) / T)).astype(int)
        lc = analyze_line_code(v, units, res["family"], res.get("bits_per_symbol", 1))
        res["line_coding"] = lc
    elif res.get("family") == "PSK" and res.get("psk_diff_preview"):
        res["line_coding"] = dict(coding="NRZ (absolute phase) / differential",
                                  detail="URH's PSK demodulator gives absolute-phase bits with a "
                                         "180 deg ambiguity. If the payload looks wrong, try NRZ + Invert "
                                         "or a differential decoding.",
                                  urh_decoding="Non Return To Zero (NRZ)", preamble="",
                                  bits=res["psk_diff_preview"] if res.get("bits_per_symbol") == 1 else "",
                                  hex="", substitution=None)

    if center_freq is not None and res.get("carrier_offset_hz") is not None:
        res["carrier_freq_hz"] = center_freq + res["carrier_offset_hz"]
    on = mask[a:b] if mask is not None else np.ones(b - a, bool)
    sig_amp = float(np.sqrt(np.mean(np.abs(x[a:b][on]) ** 2))) if on.any() else None
    res["urh"] = urh_settings(res, fs, 10 * np.log10(raw_noise_pow + EPS), sig_amp)
    return res


def _try_ook(x, fs, a, b, mask, p_s, noise_db, raw_noise_pow, noise_samples, band):
    fc0, bw0 = band
    bw0 = bw0 or fs
    m = mask[a:b]
    v, l, s = runs_of(m.astype(np.int8))
    n_on = int(np.sum(v == 1))
    off_frac = float(np.sum(l[v == 0]) / (b - a))
    if n_on < 4 or off_frac < 0.1:
        return None
    ps = p_s[a:b]
    off_db = 10 * np.log10(np.median(ps[~m]) + EPS)
    if off_db - noise_db > 4:
        return None  # gaps don't reach the noise floor -> envelope dips, not OOK

    # Re-slice at the *linear* amplitude midpoint: unbiased pulse widths.
    amp = np.sqrt(ps)
    a_on, a_off = np.median(amp[m]), np.median(amp[~m])
    m2 = amp > 0.5 * (a_on + a_off)
    v, l, _ = runs_of(m2.astype(np.int8))
    T, err, vv, ll = robust_unit(v, l, 2)
    if not T or err is None or err > 0.2:
        return None
    # remove any remaining on/off width bias, then re-estimate
    for _ in range(2):
        n = np.maximum(1, np.round(ll / T))
        r = ll - n * T
        on_b = np.mean(r[vv == 1]) if np.any(vv == 1) else 0.0
        off_b = np.mean(r[vv == 0]) if np.any(vv == 0) else 0.0
        delta = 0.5 * (on_b - off_b)
        if abs(delta) < 0.03 * T:
            break
        ll = np.maximum(1, np.round(ll - np.where(vv == 1, delta, -delta))).astype(int)
        T2, err2 = estimate_unit(ll[1:-1] if len(ll) > 6 else ll)
        if T2:
            T, err = T2, err2
    if T < 0.7 * fs / bw0:
        return None  # pulses shorter than the bandwidth allows -> not OOK
    on_units = ll[vv == 1] / T
    if len(on_units) == 0 or np.median(on_units) > 16:
        return None  # long separate transmissions, not OOK symbols

    seg = x[a:b]
    # The gaps must be empty over a wider band too (catches FSK whose other
    # tone fell outside the envelope filter).
    m2e = morph_clean(m2, 1, 1)
    er = max(1, int(T / 4))
    gap = ~(moving_average(m2e.astype(float), 2 * er + 1) > 0)
    if gap.sum() > 32:
        cut = min(fs / 2, 3 * bw0 + 8 * fs / 4096)
        tt = np.arange(len(seg)) / fs
        xw = fft_lowpass(seg.astype(np.complex128) * np.exp(-2j * np.pi * fc0 * tt), fs, cut, 1.0)
        nb = raw_noise_pow * min(1.0, 2 * cut / fs)
        if np.mean(np.abs(xw[gap]) ** 2) > nb * 10 ** (2.5 / 10):
            return None

    # Guard against filtered PSK whose envelope dips look like gaps:
    # OOK has a carrier line (x^1); PSK has none, only in x^2/x^4.
    on_samples = seg[m2]
    # (computed on the contiguous segment: joining on-pieces would smear lines)
    t1, f1 = tone_score(seg, fs)
    t2, _ = tone_score(seg ** 2, fs)
    t4, _ = tone_score(seg ** 4, fs)
    if t1 < 6 and max(t2, t4) > 8:
        return None
    m = m2

    # carrier offset / bandwidth from the on-portions
    nfft = int(np.clip(1 << int(round(np.log2(max(len(on_samples) / 16, 1)))), 256, 8192))
    f, p = welch_psd(on_samples, fs, nfft)
    if noise_samples is not None and len(noise_samples) >= 2 * len(f):
        _, noise = welch_psd(noise_samples, fs, len(f))
        noise = moving_average(noise, 9)
    else:
        noise = raw_noise_pow
    ob = occupied_band(f, p, noise)
    fc = float(f[np.argmax(moving_average(p, 3))])
    bw = ob[1] if ob else None

    # amplitude levels within the on-portions (4-ASK etc.)
    amp = np.sqrt(p_s[a:b][m])
    if len(amp) < 50:
        amp = np.sqrt(p_s[a:b])
    apk = hist_peaks(amp[::max(1, len(amp) // 100000)], min_height=0.25, valley=0.5, min_weight=0.12)
    name = "OOK (on-off keying, ASK 100%)"
    bps = 1
    notes = []
    if len(apk) >= 3:
        name = "Multi-level ASK (%d on-levels + off)" % len(apk)
        bps = 2
        notes.append("Several amplitude levels while 'on'. In URH set Bits/Symbol=2 for 4-ASK.")
    conf = "high" if err < 0.1 else "medium"
    return dict(family="ASK", modulation=name, bits_per_symbol=bps, confidence=conf,
                carrier_offset_hz=fc, occupied_bw_hz=bw, samples_per_symbol=T,
                symbol_rate=fs / T, fit_error=err,
                features=dict(off_frac=round(off_frac, 3), on_pulses=n_on,
                              tone_x1_db=round(t1, 1), tone_x2_db=round(t2, 1)),
                notes=notes, _runs=(vv, ll))


def _noise_thr(noise_rms, sig_amp):
    """URH 'Noise' threshold: above the noise, well below the signal."""
    thr = 2.0 * noise_rms
    if sig_amp:
        thr = min(thr, 0.5 * sig_amp) if sig_amp > 2 * noise_rms else 0.5 * (noise_rms + sig_amp)
    return thr


def urh_settings(res, fs, noise_db, sig_amp=None):
    fam = res.get("family")
    if fam in ("ASK", "FSK", "PSK"):
        mod = fam
    else:
        mod = None
    T = res.get("samples_per_symbol")
    u = dict(Modulation=mod or "n/a (URH cannot demodulate %s)" % fam,
             **{"Bits/Symbol": res.get("bits_per_symbol", 1) or 1})
    if T:
        u["Samples/Symbol"] = int(round(T))
        u["Tolerance"] = int(max(1, round(0.08 * T)))
    u["Center"] = "use 'Autodetect parameters', then fine-tune in the Demodulated view"
    if res.get("bits_per_symbol", 1) and res.get("bits_per_symbol", 1) > 1:
        u["Center spacing"] = "auto (needs URH 2.9+ for >1 bit/symbol)"
    u["Noise"] = "%.4g (for the original capture)" % _noise_thr(10 ** (noise_db / 20), sig_amp)
    lc = res.get("line_coding") or {}
    if lc:
        u["Decoding"] = lc.get("urh_decoding", "NRZ")
        if lc.get("substitution"):
            u["Substitution"] = ", ".join("%s -> %s" % (k, v) for k, v in lc["substitution"].items()) + \
                " (swap 0/1 if needed)"
    u["Sample rate (when opening file)"] = "%g" % fs
    if fam == "PSK":
        u["Note"] = ("Carrier must be at 0 Hz for URH PSK: open the --save-bursts file, "
                     "or retune by %s." % fmt_hz(res.get("carrier_offset_hz")))
    if fam == "QAM":
        u["Note"] = "URH has no QAM demodulator; use a GNU Radio Constellation Decoder flowgraph."
    return u


def save_burst(x, fs, a, b, res, save_dir, idx):
    os.makedirs(save_dir, exist_ok=True)
    pad = int(min(0.25 * (b - a), 0.005 * fs)) + 100
    s, e = max(0, a - pad), min(len(x), b + pad)
    y = x[s:e].astype(np.complex128)
    fc = res.get("carrier_offset_hz") or 0.0
    y = y * np.exp(-2j * np.pi * fc * np.arange(len(y)) / fs)
    bw = res.get("occupied_bw_hz")
    if bw:
        y = fft_lowpass(y, fs, min(fs / 2, 0.75 * bw + 5e3))
    tag = (res.get("family") or "UNK").lower()
    fn = os.path.join(save_dir, "burst%02d_%s_%dsps.complex" % (idx, tag, int(fs)))
    y = y.astype(np.complex64)
    y.tofile(fn)
    # URH noise threshold for this (filtered, quieter) file
    pre = y[:max(16, a - s - 16)]
    n_rms = float(np.sqrt(np.mean(np.abs(pre) ** 2))) if len(pre) else 0.0
    s_amp = float(np.sqrt(np.mean(np.abs(y[a - s:b - s]) ** 2)))
    res.setdefault("urh", {})["Noise (saved burst file)"] = "%.4g" % _noise_thr(n_rms, s_amp)
    return fn


# =============================================================================
#  Report printing
# =============================================================================

def print_report(rep, out=sys.stdout):
    p = lambda *a: print(*a, file=out)
    p("=" * 78)
    p("Capture: %.3f s @ %s sps%s, mode: %s" % (
        rep["duration_s"], "%g" % rep["sample_rate"],
        (", tuned " + fmt_hz(rep["center_freq"])) if rep.get("center_freq") else "",
        rep.get("mode", "?")))
    if rep.get("error"):
        p("  -> %s" % rep["error"])
        return
    p("In-band noise floor: %.1f dBFS, bursts found: %d (showing %d)" % (
        rep["noise_floor_db"], rep["n_bursts_found"], len(rep["bursts"])))
    for r in rep["bursts"]:
        p("-" * 78)
        p("Burst %d  @ %.4f s, %.2f ms%s" % (r["index"], r["start_s"], r["duration_ms"],
                                            (", SNR ~%.0f dB" % r["snr_db"]) if "snr_db" in r else ""))
        p("  Modulation     : %s   [confidence: %s]" % (r.get("modulation"), r.get("confidence")))
        if r.get("carrier_offset_hz") is not None:
            line = "  Carrier        : %s offset" % fmt_hz(r["carrier_offset_hz"])
            if r.get("carrier_freq_hz"):
                line += "  (= %s)" % fmt_hz(r["carrier_freq_hz"])
            if r.get("occupied_bw_hz"):
                line += ", occupied BW ~%s" % fmt_hz(r["occupied_bw_hz"])
            p(line)
        if r.get("symbol_rate"):
            p("  Symbol rate    : %s  (%.2f samples/symbol)%s" % (
                fmt_baud(r["symbol_rate"]), r["samples_per_symbol"],
                ("  fit err %.3f" % r["fit_error"]) if r.get("fit_error") is not None else ""))
        if r.get("deviation_hz") is not None:
            p("  FSK deviation  : +/-%s%s, levels %s" % (
                fmt_hz(r["deviation_hz"]),
                (", h = %.2f" % r["mod_index"]) if r.get("mod_index") else "",
                ", ".join(fmt_hz(c) for c in r.get("fsk_levels_hz", []))))
        lc = r.get("line_coding")
        if lc:
            p("  Line coding    : %s%s" % (lc["coding"], (" - " + lc["detail"]) if lc.get("detail") else ""))
            if lc.get("preamble"):
                p("  Preamble       : %s" % lc["preamble"])
            if lc.get("bits"):
                b = lc["bits"][:96]
                p("  Decoded preview: %s%s" % (b, "..." if len(lc["bits"]) > 96 else ""))
                if lc.get("hex"):
                    p("                  hex %s" % lc["hex"][:48])
        p("  Features       : %s" % ", ".join("%s=%s" % kv for kv in r.get("features", {}).items()))
        for n in r.get("notes", []):
            p("  Note           : %s" % n)
        p("  URH settings   :")
        for k, v in r.get("urh", {}).items():
            p("      %-32s %s" % (k + ":", v))
        if r.get("saved_file"):
            p("  Saved burst    : %s  (open in URH, sample rate %g)" % (r["saved_file"], rep["sample_rate"]))
    if rep.get("summary"):
        p("=" * 78)
        p("MOST LIKELY: %s  (%s bursts agree)" % (rep["summary"]["modulation"], rep["summary"]["votes"]))
    p("=" * 78)


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# =============================================================================
#  GNU Radio flowgraphs
# =============================================================================

if HAVE_GR:
    class SampleCollector(gr.sync_block):
        """Sink that keeps the most recent `capacity` complex samples in a
        thread-safe ring buffer (live mode) or appends until full (file mode)."""

        def __init__(self, capacity, ring=True):
            gr.sync_block.__init__(self, name="SampleCollector",
                                   in_sig=[np.complex64], out_sig=None)
            self._cap = int(capacity)
            self._buf = np.zeros(self._cap, dtype=np.complex64)
            self._w = 0
            self._count = 0
            self._ring = ring
            self._lock = threading.Lock()

        def work(self, input_items, output_items):
            x = input_items[0]
            n = len(x)
            with self._lock:
                if self._ring:
                    if n >= self._cap:
                        self._buf[:] = x[-self._cap:]
                        self._w = 0
                    else:
                        e = self._w + n
                        if e <= self._cap:
                            self._buf[self._w:e] = x
                        else:
                            k = self._cap - self._w
                            self._buf[self._w:] = x[:k]
                            self._buf[:n - k] = x[k:]
                        self._w = e % self._cap
                    self._count += n
                else:
                    room = self._cap - self._count
                    k = min(room, n)
                    if k > 0:
                        self._buf[self._count:self._count + k] = x[:k]
                        self._count += k
            return n

        def total(self):
            with self._lock:
                return self._count

        def snapshot(self):
            with self._lock:
                if not self._ring:
                    return self._buf[:self._count].copy()
                if self._count < self._cap:
                    return self._buf[:self._count].copy()
                return np.concatenate((self._buf[self._w:], self._buf[:self._w]))

    class FileCaptureTop(gr.top_block):
        """file_source -> format conversion -> head -> SampleCollector"""

        def __init__(self, path, fmt, max_samples, skip_samples=0, dc_block=False):
            gr.top_block.__init__(self, "modulation_id file capture")
            item = {"fc32": gr.sizeof_gr_complex, "cs8": 1, "cu8": 1, "cs16": 2}[fmt]
            self.src = blocks.file_source(item, path, False)
            if skip_samples:
                per = 1 if fmt == "fc32" else 2
                self.src.seek(int(skip_samples * per), os.SEEK_SET)
            last = self._converter(fmt)
            self.head = blocks.head(gr.sizeof_gr_complex, int(max_samples))
            self.sink = SampleCollector(max_samples, ring=False)
            if dc_block:
                from gnuradio import filter as grfilter
                self.dcb = grfilter.dc_blocker_cc(1024, True)
                self.connect(last, self.dcb, self.head, self.sink)
            else:
                self.connect(last, self.head, self.sink)

        def _converter(self, fmt):
            if fmt == "fc32":
                return self.src
            if fmt == "cs8":        # int8 I/Q (HackRF, URH .complex16s)
                self.cv = blocks.char_to_float(1, 128.0)
                self.connect(self.src, self.cv)
                tail = self.cv
            elif fmt == "cu8":      # uint8 I/Q (RTL-SDR, URH .complex16u)
                self.cv = blocks.uchar_to_float()
                self.off = blocks.add_const_ff(-127.5)
                self.scl = blocks.multiply_const_ff(1.0 / 127.5)
                self.connect(self.src, self.cv, self.off, self.scl)
                tail = self.scl
            else:                   # cs16 int16 I/Q (USRP sc16, URH .complex32s)
                self.cv = blocks.short_to_float(1, 32768.0)
                self.connect(self.src, self.cv)
                tail = self.cv
            self.deint = blocks.deinterleave(gr.sizeof_float, 1)
            self.f2c = blocks.float_to_complex(1)
            self.connect(tail, self.deint)
            self.connect((self.deint, 0), (self.f2c, 0))
            self.connect((self.deint, 1), (self.f2c, 1))
            return self.f2c

    class LiveCaptureTop(gr.top_block):
        """SDR source -> (DC blocker) -> SampleCollector ring buffer"""

        def __init__(self, args):
            gr.top_block.__init__(self, "modulation_id live capture")
            self.src = make_sdr_source(args)
            self.sink = SampleCollector(int(args.capture * args.samp_rate), ring=True)
            if args.dc_block:
                from gnuradio import filter as grfilter
                self.dcb = grfilter.dc_blocker_cc(1024, True)
                self.connect(self.src, self.dcb, self.sink)
            else:
                self.connect(self.src, self.sink)


def make_sdr_source(args):
    fs = args.samp_rate
    tune = args.freq + args.lo_offset
    if args.source == "osmosdr":
        import osmosdr
        src = osmosdr.source(args=args.device_args or "")
        src.set_sample_rate(fs)
        src.set_center_freq(tune, 0)
        src.set_freq_corr(args.ppm, 0)
        src.set_dc_offset_mode(0, 0)
        src.set_iq_balance_mode(0, 0)
        if args.gain is None:
            src.set_gain_mode(True, 0)
        else:
            src.set_gain_mode(False, 0)
            src.set_gain(args.gain, 0)
            if args.if_gain is not None:
                src.set_if_gain(args.if_gain, 0)
            if args.bb_gain is not None:
                src.set_bb_gain(args.bb_gain, 0)
        if args.antenna:
            src.set_antenna(args.antenna, 0)
        src.set_bandwidth(0, 0)
        return src
    if args.source == "uhd":
        from gnuradio import uhd
        src = uhd.usrp_source(args.device_args or "",
                              uhd.stream_args(cpu_format="fc32", channels=[0]))
        src.set_samp_rate(fs)
        src.set_center_freq(tune, 0)
        if args.gain is not None:
            src.set_gain(args.gain, 0)
        if args.antenna:
            src.set_antenna(args.antenna, 0)
        return src
    if args.source == "soapy":
        from gnuradio import soapy
        dev = args.device_args or "driver=rtlsdr"
        src = soapy.source(dev, "fc32", 1, "", "", [""], [""])
        src.set_sample_rate(0, fs)
        src.set_frequency(0, tune)
        if args.gain is None:
            src.set_gain_mode(0, True)
        else:
            src.set_gain_mode(0, False)
            src.set_gain(0, args.gain)
        if args.antenna:
            src.set_antenna(0, args.antenna)
        return src
    raise ValueError("unknown source %r" % args.source)


EXT_FORMATS = {
    ".complex16s": "cs8", ".cs8": "cs8", ".s8": "cs8",
    ".complex16u": "cu8", ".cu8": "cu8", ".u8": "cu8",
    ".complex32s": "cs16", ".cs16": "cs16", ".sc16": "cs16",
    ".complex": "fc32", ".cfile": "fc32", ".cf32": "fc32", ".fc32": "fc32", ".raw": "fc32",
}



# -----------------------------------------------------------------------------
#  WAV input: sample rate (and SDR centre frequency) come from the header
# -----------------------------------------------------------------------------

def read_wav_info(path):
    """Parse a RIFF/RF64 WAV header without decoding the audio.

    Returns dict(sample_rate, channels, bits, fmt ('pcm'|'float'),
    data_offset, data_bytes, n_frames, center_freq or None).
    center_freq is read from an SDR#/HDSDR 'auxi' chunk when present.
    """
    import struct
    size = os.path.getsize(path)
    info = dict(center_freq=None)
    with open(path, "rb") as fh:
        riff, _, wave = struct.unpack("<4sI4s", fh.read(12))
        if riff not in (b"RIFF", b"RF64") or wave != b"WAVE":
            raise ValueError("%s is not a WAV file" % path)
        ds64_data = None
        pos = 12
        while pos + 8 <= size:
            fh.seek(pos)
            cid, clen = struct.unpack("<4sI", fh.read(8))
            body = pos + 8
            if cid == b"ds64":
                d = fh.read(min(clen, 28))
                ds64_data = struct.unpack("<Q", d[8:16])[0]
            elif cid == b"fmt ":
                d = fh.read(min(clen, 40))
                tag, ch, sr, _, align, bits = struct.unpack("<HHIIHH", d[:16])
                if tag == 0xFFFE and len(d) >= 26:          # WAVE_FORMAT_EXTENSIBLE
                    tag = struct.unpack("<H", d[24:26])[0]
                info.update(sample_rate=float(sr), channels=ch, bits=bits, block_align=align,
                            fmt={1: "pcm", 3: "float"}.get(tag, "tag%d" % tag))
            elif cid == b"auxi" and clen >= 36:
                d = fh.read(36)
                cf = struct.unpack("<I", d[32:36])[0]
                if 1e3 < cf < 4e9:
                    info["center_freq"] = float(cf)
            elif cid == b"data":
                n = ds64_data if (clen == 0xFFFFFFFF and ds64_data) else clen
                n = min(n, size - body)
                info.update(data_offset=body, data_bytes=n)
                break
            pos = body + clen + (clen & 1)
    if "sample_rate" not in info or "data_offset" not in info:
        raise ValueError("WAV header has no fmt/data chunk")
    info["n_frames"] = info["data_bytes"] // max(1, info["block_align"])
    return info


def _wav_read_numpy(path, info, max_frames, skip_frames):
    ch, bits, fmt = info["channels"], info["bits"], info["fmt"]
    bpf = info["block_align"]
    skip = min(skip_frames, info["n_frames"])
    n = min(max_frames, info["n_frames"] - skip)
    with open(path, "rb") as fh:
        fh.seek(info["data_offset"] + skip * bpf)
        raw = fh.read(n * bpf)
    if fmt == "float":
        a = np.frombuffer(raw, np.float32 if bits == 32 else np.float64).astype(np.float32)
    elif bits == 8:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif bits == 16:
        a = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif bits == 24:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        a = (np.where(v & 0x800000, v - (1 << 24), v)).astype(np.float32) / 8388608
    elif bits == 32:
        a = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError("unsupported WAV sample size: %d bits" % bits)
    return a.reshape(-1, ch)


def analytic(x):
    """Real signal -> complex analytic signal (negative frequencies removed)."""
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h).astype(np.complex64)


if HAVE_GR:
    class WavCaptureTop(gr.top_block):
        """wavfile_source -> (I/Q pair | Hilbert for mono) -> head -> collector"""

        def __init__(self, path, channels, max_samples, swap_iq=False):
            gr.top_block.__init__(self, "modulation_id wav capture")
            self.src = blocks.wavfile_source(path, False)
            if channels >= 2:
                self.f2c = blocks.float_to_complex(1)
                i_ch, q_ch = (1, 0) if swap_iq else (0, 1)
                self.connect((self.src, i_ch), (self.f2c, 0))
                self.connect((self.src, q_ch), (self.f2c, 1))
                self.nulls = []
                for c in range(2, channels):
                    ns = blocks.null_sink(gr.sizeof_float)
                    self.nulls.append(ns)
                    self.connect((self.src, c), ns)
                last = self.f2c
            else:
                from gnuradio import filter as grfilter
                self.hil = grfilter.hilbert_fc(257)   # mono audio -> analytic signal
                self.connect(self.src, self.hil)
                last = self.hil
            self.head = blocks.head(gr.sizeof_gr_complex, int(max_samples))
            self.sink = SampleCollector(max_samples, ring=False)
            self.connect(last, self.head, self.sink)


def load_wav(args):
    info = read_wav_info(args.file)
    fs = info["sample_rate"]
    if args.samp_rate and abs(args.samp_rate - fs) > 0.5:
        print("[!] --samp-rate %g ignored: the WAV header says %g Hz" % (args.samp_rate, fs),
              file=sys.stderr)
    args.samp_rate = fs
    if args.freq is None and info["center_freq"]:
        args.freq = info["center_freq"]
    ch = info["channels"]
    max_frames = int(args.max_seconds * fs)
    skip = int(args.skip_seconds * fs)
    x = None
    if HAVE_GR:
        try:
            tb = WavCaptureTop(args.file, ch, max_frames + skip, args.swap_iq)
            tb.run()
            x = tb.sink.snapshot()[skip:]
        except Exception as e:  # e.g. a sample format libsndfile rejects
            print("[!] GNU Radio wavfile_source failed (%s); using numpy." % e, file=sys.stderr)
    if x is None:
        a = _wav_read_numpy(args.file, info, max_frames, skip)
        if ch >= 2:
            i_, q_ = (a[:, 1], a[:, 0]) if args.swap_iq else (a[:, 0], a[:, 1])
            x = (i_ + 1j * q_).astype(np.complex64)
        else:
            x = analytic(a[:, 0])
    kind = "I/Q (stereo: left=I, right=Q)" if ch >= 2 else "mono audio"
    # stereo files where both channels are the same audio are not I/Q
    if ch >= 2 and len(x) > 1000:
        r, q = x.real.astype(np.float64), x.imag.astype(np.float64)
        c = np.dot(r, q) / (np.sqrt(np.dot(r, r) * np.dot(q, q)) + EPS)
        if c > 0.98:
            x = analytic(x.real)
            kind = "stereo audio with identical channels (treated as mono audio)"
            ch = 1
    info["kind"] = kind
    info["is_audio"] = ch < 2
    return x, info


def load_file(args):
    fmt = args.format
    if fmt == "auto":
        ext = os.path.splitext(args.file)[1].lower()
        fmt = EXT_FORMATS.get(ext, "fc32")
    max_samples = int(args.max_seconds * args.samp_rate)
    skip = int(args.skip_seconds * args.samp_rate)
    # never allocate more than the file actually holds
    per_sample = {"fc32": 8, "cs8": 2, "cu8": 2, "cs16": 4}[fmt]
    in_file = max(0, os.path.getsize(args.file) // per_sample - skip)
    max_samples = max(1, min(max_samples, in_file))
    if HAVE_GR:
        tb = FileCaptureTop(args.file, fmt, max_samples, skip, args.dc_block)
        tb.run()
        x = tb.sink.snapshot()
    else:
        print("[!] GNU Radio not found - reading file with numpy instead.", file=sys.stderr)
        dt = {"fc32": np.complex64, "cs8": np.int8, "cu8": np.uint8, "cs16": np.int16}[fmt]
        per = 1 if fmt == "fc32" else 2
        raw = np.fromfile(args.file, dtype=dt, count=max_samples * per, offset=skip * per * np.dtype(dt).itemsize)
        if fmt == "fc32":
            x = raw
        else:
            raw = raw.astype(np.float32)
            if fmt == "cu8":
                raw = (raw - 127.5) / 127.5
            elif fmt == "cs8":
                raw /= 128.0
            else:
                raw /= 32768.0
            x = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    return x, fmt


# =============================================================================
#  Synthetic signals for --selftest
# =============================================================================

def _rrc(beta, sps, span=8):
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(ti) - 1 / (4 * beta)) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) +
                                        (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / \
                   (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def _gauss(bt, sps, span=4):
    t = np.arange(-span * sps, span * sps + 1) / sps
    a = np.sqrt(np.log(2) / 2) / bt
    h = np.sqrt(np.pi) / a * np.exp(-(np.pi * t / a) ** 2)
    return h / h.sum()


def synth(kind, fs=1e6, snr_db=12.0, seed=1):
    """Return (iq, expected_label, expected_sps)."""
    rng = np.random.default_rng(seed)
    bits = lambda n: rng.integers(0, 2, n)
    pre = np.tile([1, 0], 16)

    def fsk(syms_levels, sps, dev, bt=None):
        f = np.repeat(syms_levels, sps).astype(float) * dev
        if bt:
            f = np.convolve(f, _gauss(bt, sps), mode="same")
        return np.exp(1j * 2 * np.pi * np.cumsum(f) / fs)

    def psk(M, sps, beta=0.35, n=2000, qam=False):
        if qam:
            lv = np.array([-3, -1, 1, 3])
            s = (rng.choice(lv, n) + 1j * rng.choice(lv, n)) / np.sqrt(10)
        else:
            s = np.exp(1j * (2 * np.pi * rng.integers(0, M, n) / M + (np.pi / 4 if M == 4 else 0)))
        up = np.zeros(n * sps, complex)
        up[::sps] = s
        return np.convolve(up, _rrc(beta, sps), mode="same") * np.sqrt(sps)

    if kind == "ook_pwm":
        T = 350
        sig = []
        for _ in range(4):
            sig += [1] * T + [0] * (31 * T)                 # sync
            for b_ in bits(24):
                sig += ([1] * (3 * T) + [0] * T) if b_ else ([1] * T + [0] * (3 * T))
        base = np.array(sig, float)
        exp, sps, foff = "OOK", T, 61e3
    elif kind == "ook_manchester":
        T = 125
        data = np.concatenate((pre, bits(64)))
        chips = np.ravel([[1, 0] if d else [0, 1] for d in data])
        base = np.repeat(chips, T).astype(float)
        base = np.concatenate((np.zeros(2000), base))
        exp, sps, foff = "OOK", T, -40e3
    elif kind == "fsk2":
        T = 100
        sync = [int(c) for c in format(0x2DD4, "016b")]
        data = np.concatenate((pre, sync, bits(160)))
        base = fsk(2 * data - 1, T, 25e3)
        exp, sps, foff = "2-FSK", T, -30e3
    elif kind == "gfsk":
        T = 20
        data = np.concatenate((pre, bits(800)))
        base = fsk(2 * data - 1, T, 25e3, bt=0.5)
        exp, sps, foff = "2-FSK", T, 80e3
    elif kind == "gmsk":
        T = 20
        data = np.concatenate((pre, bits(1500)))
        base = fsk(2 * data - 1, T, fs / T / 4, bt=0.3)
        exp, sps, foff = "2-FSK", T, 15e3
    elif kind == "fsk4":
        T = 100
        lv = np.array([-3, -1, 1, 3]) / 3.0
        base = fsk(lv[rng.integers(0, 4, 400)], T, 36e3)
        exp, sps, foff = "4-FSK", T, 20e3
    elif kind == "bpsk":
        base, exp, sps, foff = psk(2, 40), "BPSK", 40, 10e3
    elif kind == "qpsk":
        base, exp, sps, foff = psk(4, 40), "QPSK", 40, -25e3
    elif kind == "8psk":
        base, exp, sps, foff = psk(8, 40), "8PSK", 40, 5e3
    elif kind == "qam16":
        base, exp, sps, foff = psk(4, 40, qam=True), "QAM", 40, 0.0
    else:
        raise ValueError(kind)

    base = base.astype(complex)
    base = base * np.exp(2j * np.pi * foff * np.arange(len(base)) / fs)
    sigpow = np.mean(np.abs(base[np.abs(base) > 0.05]) ** 2)
    lead, tail = int(0.02 * fs), int(0.03 * fs)
    sig = np.concatenate((np.zeros(lead), base, np.zeros(tail)))
    npow = sigpow / 10 ** (snr_db / 10)
    noise = np.sqrt(npow / 2) * (rng.standard_normal(len(sig)) + 1j * rng.standard_normal(len(sig)))
    return (0.3 * (sig + noise)).astype(np.complex64), exp, sps


def selftest(snr_db=12.0, through_gr=True):
    kinds = ["ook_pwm", "ook_manchester", "fsk2", "gfsk", "gmsk", "fsk4",
             "bpsk", "qpsk", "8psk", "qam16"]
    fs = 1e6
    rows, ok_all = [], True
    for k in kinds:
        x, exp, sps = synth(k, fs, snr_db)
        if through_gr and HAVE_GR:
            # push the samples through a real GNU Radio flowgraph
            tb = gr.top_block()
            src = blocks.vector_source_c(x.tolist(), False)
            snk = SampleCollector(len(x), ring=False)
            tb.connect(src, snk)
            tb.run()
            x = snk.snapshot()
        rep = analyze_capture(x, fs, max_bursts=1)
        if not rep["bursts"]:
            rows.append((k, exp, "NONE", "-", sps, "-", "FAIL"))
            ok_all = False
            continue
        r = rep["bursts"][0]
        got = r["modulation"]
        est = r.get("samples_per_symbol")
        good_mod = got.startswith(exp) or (exp == "OOK" and got.startswith("OOK"))
        good_sps = est is not None and abs(est - sps) / sps < 0.05
        lc = (r.get("line_coding") or {}).get("coding", "-")
        status = "ok" if (good_mod and good_sps) else ("mod ok / sps off" if good_mod else "FAIL")
        ok_all &= status == "ok"
        rows.append((k, exp, got[:34], lc[:20], sps, "%.1f" % est if est else "-", status))
    print("Self-test at %.0f dB SNR (full-band), fs = 1 Msps%s" % (
        snr_db, ", via GNU Radio flowgraph" if (through_gr and HAVE_GR) else ""))
    print("%-15s %-6s %-35s %-21s %6s %7s  %s" % ("signal", "expect", "detected", "line code", "sps", "est", "result"))
    for row in rows:
        print("%-15s %-6s %-35s %-21s %6s %7s  %s" % row)
    return ok_all


# =============================================================================
#  CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See the module docstring for examples.")
    src = ap.add_argument_group("input")
    src.add_argument("--file", help="I/Q recording to analyse")
    src.add_argument("--format", default="auto", choices=["auto", "fc32", "cs8", "cu8", "cs16"],
                     help="file sample format (auto from extension; URH .complex16s=cs8, "
                          ".complex16u=cu8, .complex32s=cs16, .complex=fc32)")
    src.add_argument("--source", choices=["osmosdr", "uhd", "soapy"], default="osmosdr",
                     help="live SDR source block (default osmosdr)")
    src.add_argument("--device-args", default="", help='e.g. "rtl=0", "hackrf=0", "driver=hackrf"')
    src.add_argument("--freq", type=float, default=None, help="centre frequency in Hz")
    src.add_argument("--samp-rate", type=float, default=None,
                     help="sample rate in Hz (read from the header for .wav; default 2e6 otherwise)")
    src.add_argument("--swap-iq", action="store_true",
                     help="stereo WAV has Q on the left channel (mirrors the spectrum)")
    src.add_argument("--gain", type=float, default=None, help="RF gain dB (omit for AGC - not recommended)")
    src.add_argument("--if-gain", type=float, default=None)
    src.add_argument("--bb-gain", type=float, default=None)
    src.add_argument("--antenna", default=None)
    src.add_argument("--ppm", type=float, default=0.0, help="frequency correction (osmosdr)")
    src.add_argument("--lo-offset", type=float, default=0.0,
                     help="tune SDR this many Hz away from --freq to dodge the DC spike")
    src.add_argument("--dc-block", action="store_true", help="insert a GNU Radio DC blocker")

    an = ap.add_argument_group("analysis")
    an.add_argument("--capture", type=float, default=2.0, help="live analysis window in seconds")
    an.add_argument("--loop", action="store_true", help="keep analysing live windows until Ctrl-C")
    an.add_argument("--max-seconds", type=float, default=10.0, help="max seconds read from a file")
    an.add_argument("--skip-seconds", type=float, default=0.0, help="skip this much of the file")
    an.add_argument("--max-bursts", type=int, default=3, help="bursts to classify per window")
    an.add_argument("--max-gap-ms", type=float, default=5.0,
                    help="on-periods closer than this are one packet (default 5 ms)")
    an.add_argument("--save-bursts", metavar="DIR", help="write each burst (centred, filtered) as URH .complex")
    an.add_argument("--json", metavar="FILE", help="also write the report as JSON")
    an.add_argument("--selftest", action="store_true", help="classify synthetic test signals and exit")
    an.add_argument("--selftest-snr", type=float, default=12.0)
    args = ap.parse_args()

    if args.selftest:
        ok = selftest(args.selftest_snr)
        sys.exit(0 if ok else 1)

    def emit(rep):
        print_report(rep)
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(to_jsonable(rep), fh, indent=2)

    if args.file and os.path.splitext(args.file)[1].lower() in (".wav", ".wave", ".rf64"):
        x, info = load_wav(args)
        print("WAV: %g Hz sample rate (from header), %d channel(s), %d-bit %s, %.2f s -> %s" % (
            info["sample_rate"], info["channels"], info["bits"], info["fmt"],
            info["n_frames"] / info["sample_rate"], info["kind"]))
        if info["center_freq"]:
            print("     centre frequency %s (from the SDR 'auxi' chunk)" % fmt_hz(info["center_freq"]))
        if info["is_audio"]:
            print("     Audio, not I/Q: this is already-demodulated sound. 'Carrier' below = the audio\n"
                  "     tone (e.g. AFSK 1200/2200 Hz shows as 2-FSK). URH needs the I/Q recording\n"
                  "     for RF-level settings; for audio use the symbol rate and line coding.")
        rep = analyze_capture(x, args.samp_rate, args.freq, args.max_bursts,
                              args.max_gap_ms / 1e3, args.save_bursts)
        if info["is_audio"]:
            for r in rep["bursts"]:
                c = r.get("carrier_offset_hz") or 0.0
                if r.get("fsk_levels_hz"):
                    tones = ", ".join(fmt_hz(c + lv) for lv in r["fsk_levels_hz"])
                    r["notes"].append("Audio tones at %s (AFSK if e.g. 1200/2200 Hz = Bell 202, "
                                      "1300/2100 Hz = V.23). Bit polarity may be inverted." % tones)
                else:
                    r["notes"].append("Audio tone centre %s." % fmt_hz(c))
        emit(rep)
        return

    if args.samp_rate is None:
        args.samp_rate = 2e6
        if args.file:
            print("[!] No --samp-rate given; assuming 2 Msps. Raw I/Q files have no header, so "
                  "results are only right if this matches the recording.", file=sys.stderr)

    if args.file:
        x, fmt = load_file(args)
        print("Read %d samples (%s) from %s" % (len(x), fmt, args.file))
        rep = analyze_capture(x, args.samp_rate, args.freq, args.max_bursts,
                              args.max_gap_ms / 1e3, args.save_bursts)
        emit(rep)
        return

    if not HAVE_GR:
        sys.exit("GNU Radio is required for live capture (pip/apt install gnuradio).")
    if args.freq is None:
        sys.exit("--freq is required for live capture")
    tb = LiveCaptureTop(args)
    tuned = args.freq + args.lo_offset
    print("Capturing at %s (tuned %s), %g sps, window %.1f s. Ctrl-C to stop." % (
        fmt_hz(args.freq), fmt_hz(tuned), args.samp_rate, args.capture))
    tb.start()
    try:
        need = int(args.capture * args.samp_rate)
        while True:
            t0 = time.time()
            while tb.sink.total() < need:
                time.sleep(0.05)
                if time.time() - t0 > args.capture * 5 + 5:
                    raise RuntimeError("SDR is not delivering samples")
            x = tb.sink.snapshot()
            rep = analyze_capture(x, args.samp_rate, tuned, args.max_bursts,
                                  args.max_gap_ms / 1e3, args.save_bursts)
            emit(rep)
            if not args.loop:
                break
            need = tb.sink.total() + int(args.capture * args.samp_rate)
    except KeyboardInterrupt:
        pass
    finally:
        tb.stop()
        tb.wait()


if __name__ == "__main__":
    main()
