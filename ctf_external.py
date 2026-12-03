#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ctf_external.py - wrappers around the standard SDR/CTF command-line tools.

sdrflag.py does the RF work (finding, channelising and demodulating
signals) and hands audio, discriminator output, transport streams and images
to established decoders instead of re-implementing them:

  tool          package (Debian/Ubuntu)   used for
  ------------  ------------------------  ------------------------------------------
  sox           sox                       resampling audio for multimon-ng
  multimon-ng   multimon-ng               AFSK1200/2400 (APRS/AX.25), POCSAG, FLEX,
                                          EAS/SAME, DTMF, Morse CW, ZVEI/EEA/EIA/CCIR,
                                          FSK9600, X10 ...
  direwolf      direwolf                  APRS / AX.25 (second, more sensitive decoder)
  ffmpeg        ffmpeg                    transport streams (DVB-T / ATSC): every audio
  ffprobe                                 track to WAV, video frames to PNG
  zbarimg       zbar-tools                QR / barcodes in any image produced
  tesseract     tesseract-ocr             text shown in TV frames / SSTV / raster images
  steghide      steghide                  hidden data in JPEG/BMP/WAV (blank passphrase
                                          and passphrases found elsewhere)
  m17-demod     build from source:        M17 digital voice (Codec2) and text/packet
                github.com/mobilinkd/m17-cxx-demod

  sudo apt install sox multimon-ng direwolf ffmpeg zbar-tools steghide tesseract-ocr

Every wrapper checks that its tool exists and returns None / [] when it does
not, so the triage still runs (with a note saying what is missing).
"""

import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

TOOLS = {
    "c2dec": "c2dec",
    "sox": "sox", "multimon": "multimon-ng", "direwolf": "direwolf", "ffmpeg": "ffmpeg",
    "ffprobe": "ffprobe", "zbarimg": "zbarimg", "steghide": "steghide", "m17": "m17-demod",
    "tesseract": "tesseract",
}
INSTALL_HINT = {
    "c2dec": "apt install codec2",
    "sox": "apt install sox", "multimon": "apt install multimon-ng", "direwolf": "apt install direwolf",
    "ffmpeg": "apt install ffmpeg", "ffprobe": "apt install ffmpeg", "zbarimg": "apt install zbar-tools",
    "steghide": "apt install steghide", "tesseract": "apt install tesseract-ocr",
    "m17": "build https://github.com/mobilinkd/m17-cxx-demod (cmake; needs libcodec2-dev, "
           "libboost-program-options-dev) and put m17-demod on PATH - optional, a built-in M17 "
           "decoder is used otherwise",
}

PURPOSE = {
    "sox": "audio resampling for multimon-ng / speech variants", "multimon": "POCSAG, FLEX, AFSK, EAS, DTMF, Morse",
    "direwolf": "APRS / AX.25", "ffmpeg": "transport streams, media tracks, video frames",
    "ffprobe": "media inspection", "zbarimg": "QR codes / barcodes in images", "steghide": "steganography in JPEG/BMP/WAV",
    "tesseract": "OCR of text in images and video frames", "c2dec": "Codec2 voice (M17)",
    "m17": "reference M17 demodulator (optional)",
}


def report():
    """Human-readable dependency report (sdrflag.py --deps)."""
    lines = []
    for k, path in status().items():
        lines.append("  %-4s %-11s %-40s %s" % ("ok" if path else "--", TOOLS[k], PURPOSE.get(k, ""),
                                                "" if path else "-> " + INSTALL_HINT[k]))
    for mod, why, hint in (("numpy", "everything", "pip install numpy"),
                           ("gnuradio", "SDR capture, DVB-T/ATSC receivers, test signals", "apt install gnuradio"),
                           ("pocketsphinx", "offline speech-to-text", "pip install pocketsphinx"),
                           ("whisper", "better speech-to-text (optional)", "pip install openai-whisper")):
        try:
            __import__(mod)
            ok = True
        except Exception:
            ok = False
        lines.append("  %-4s %-11s %-40s %s" % ("ok" if ok else "--", mod, why, "" if ok else "-> " + hint))
    return "\n".join(lines)

# multimon-ng demodulators whose output is self-validating (CRC/BCH/framing),
# so a hit is strong evidence. DTMF and MORSE_CW are handled separately.
MULTIMON_STRONG = ["AFSK1200", "AFSK2400", "POCSAG512", "POCSAG1200", "POCSAG2400", "FLEX",
                   "EAS", "FSK9600", "UFSK1200", "CLIPFSK", "FMSFSK", "HAPN4800"]


def have(name):
    return shutil.which(TOOLS.get(name, name)) is not None


def status():
    return {k: (shutil.which(v) or None) for k, v in TOOLS.items()}


def missing_note(name):
    return "%s not installed (%s)" % (TOOLS[name], INSTALL_HINT[name])


def _pcm16(a, scale=0.7):
    a = np.asarray(a, float)
    a = a - np.mean(a)
    pk = np.percentile(np.abs(a), 99.9) + 1e-20
    return (np.clip(a / pk * scale, -1, 1) * 32767).astype("<i2")


def _resample(a, fs_in, fs_out):
    if abs(fs_in - fs_out) < 1:
        return np.asarray(a, float)
    n = len(a)
    f = np.abs(np.fft.rfftfreq(n, 1.0 / fs_in))
    cut = 0.45 * min(fs_in, fs_out)
    h = 0.5 * (1 + np.cos(np.pi * np.clip((f - 0.9 * cut) / (0.2 * cut), 0, 1)))
    y = np.fft.irfft(np.fft.rfft(a) * h, n)
    m = int(n * fs_out / fs_in)
    return np.interp(np.arange(m) * fs_in / fs_out, np.arange(n), y)


def _run(cmd, data=None, timeout=600):
    try:
        p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return p.stdout, p.stderr, p.returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        return b"", str(e).encode(), -1


# -----------------------------------------------------------------------------
#  multimon-ng (via sox, exactly as in the usual GQRX -> sox -> multimon-ng chain)
# -----------------------------------------------------------------------------

def multimon(a, fs, demods):
    """Run multimon-ng on audio `a` (sample rate fs). Returns {demod: [lines]}."""
    if not have("multimon") or len(a) < fs * 0.2:
        return None
    raw48 = _pcm16(_resample(a, fs, 48000)).tobytes()
    if have("sox"):
        raw, _, rc = _run(["sox", "-t", "raw", "-e", "signed-integer", "-b", "16", "-r", "48000", "-c", "1",
                           "-", "-e", "signed-integer", "-b", "16", "-r", "22050", "-t", "raw", "-"], raw48)
        if rc != 0:
            raw = None
    else:
        raw = None
    if raw is None:   # no sox: resample in numpy
        raw = _pcm16(_resample(a, fs, 22050)).tobytes()
    cmd = ["multimon-ng", "-q", "-t", "raw"]
    for d in demods:
        cmd += ["-a", d]
    out, _, _ = _run(cmd + ["-"], raw)
    res = {}
    txt = out.decode("latin-1")
    if "MORSE_CW" in demods:
        # MORSE_CW prints decoded characters without a prefix
        morse = "".join(l for l in txt.splitlines(True) if not re.match(r"^[A-Z0-9_]+: ", l))
        if morse.strip():
            res["MORSE_CW"] = [morse]
    for line in txt.splitlines():
        m = re.match(r"^([A-Z0-9_]+): ?(.*)$", line)
        if m and m.group(1) in demods:
            res.setdefault(m.group(1), []).append(m.group(2))
    # multimon-ng prints the AX.25 info field on the line after the header
    if "AFSK1200" in res or "AFSK2400" in res:
        lines = txt.splitlines()
        for key in ("AFSK1200", "AFSK2400"):
            if key in res:
                full = []
                for i, l in enumerate(lines):
                    if l.startswith(key + ":"):
                        info = lines[i + 1] if i + 1 < len(lines) and not re.match(r"^[A-Z0-9_]+: ", lines[i + 1]) else ""
                        full.append(l[len(key) + 1:].strip() + " " + info.strip())
                res[key] = full
    return res


def dtmf_digits(lines):
    return "".join(l.strip()[:1] for l in lines if l.strip())


# -----------------------------------------------------------------------------
#  direwolf (APRS / AX.25)
# -----------------------------------------------------------------------------

def direwolf(a, fs, baud=1200):
    if not have("direwolf"):
        return None
    raw = _pcm16(_resample(a, fs, 48000)).tobytes()
    with tempfile.TemporaryDirectory() as td:
        conf = os.path.join(td, "dw.conf")
        open(conf, "w").write("ADEVICE stdin null\nCHANNEL 0\nMODEM %d\n" % baud)
        out, err, _ = _run(["direwolf", "-c", conf, "-q", "hd", "-t", "0", "-r", "48000", "-b", "16", "-"], raw)
    pk = []
    for line in out.decode("latin-1").splitlines():
        m = re.match(r"^\[[0-9.]+\] (.+)$", line)
        if m and ">" in m.group(1):
            pk.append(m.group(1).replace("<0x20>", " ").replace("<0x0d>", ""))
    return pk


# -----------------------------------------------------------------------------
#  M17 (m17-cxx-demod)
# -----------------------------------------------------------------------------

def m17_demod(disc_hz, fs, out_wav):
    """Feed an FM discriminator (in Hz) to m17-demod the way rtl_fm would:
    48 kHz signed 16-bit, scaled freq * 32768 / 48000 (pi rad/sample = 2^14).
    m17-demod writes Codec2-decoded voice (8 kHz s16) to stdout and LSF /
    packet / SMS text to stderr. Returns dict(text, wav, rc) or None."""
    if not have("m17"):
        return None
    d = _resample(np.asarray(disc_hz, float), fs, 48000)
    raw = np.clip(d * 32768.0 / 48000.0, -32767, 32767).astype("<i2").tobytes()
    out, err, rc = _run(["m17-demod", "-l", "-d"], raw, timeout=900)
    wav = None
    if len(out) > 1600:
        import wave
        with wave.open(out_wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(out[: len(out) // 2 * 2])
        wav = out_wav
    text = err.decode("latin-1", "replace")
    # packet payloads can also land on stdout: keep any printable runs
    text += "\n" + "\n".join(m.decode("latin-1") for m in re.findall(rb"[ -~]{6,}", out[:200000]))
    return dict(text=text, wav=wav, rc=rc)


# -----------------------------------------------------------------------------
#  ffmpeg / ffprobe (transport streams from DVB-T / ATSC receivers)
# -----------------------------------------------------------------------------

def ffprobe(path):
    if not have("ffprobe"):
        return None
    out, _, rc = _run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path])
    try:
        return json.loads(out.decode())
    except ValueError:
        return None


def ffmpeg_extract(path, outdir, max_frames=8):
    """Every audio track -> uncompressed WAV (lossy re-encoding would destroy
    hidden subcarriers), every video track -> a few PNG frames.
    Returns dict(audio=[(index, wav, rate)], video=[(index, [pngs])], info)."""
    if not have("ffmpeg"):
        return None
    info = ffprobe(path) or {}
    os.makedirs(outdir, exist_ok=True)
    res = dict(audio=[], video=[], info=info)
    for st in info.get("streams", []):
        idx = st.get("index")
        if st.get("codec_type") == "audio":
            wav = os.path.join(outdir, "track%d_audio.wav" % idx)
            _run(["ffmpeg", "-v", "error", "-y", "-i", path, "-map", "0:%d" % idx, "-ac", "1",
                  "-c:a", "pcm_s16le", wav])
            if os.path.exists(wav) and os.path.getsize(wav) > 1000:
                res["audio"].append((idx, wav, int(st.get("sample_rate", 48000))))
        elif st.get("codec_type") == "video":
            pat = os.path.join(outdir, "track%d_frame_%%03d.png" % idx)
            dur = float(st.get("duration", 0) or info.get("format", {}).get("duration", 0) or 0)
            fps = max(0.2, min(2.0, max_frames / dur)) if dur > 0 else 1.0
            _run(["ffmpeg", "-v", "error", "-y", "-i", path, "-map", "0:%d" % idx,
                  "-vf", "fps=%g" % fps, "-frames:v", str(max_frames), pat])
            pngs = sorted(os.path.join(outdir, f) for f in os.listdir(outdir)
                          if f.startswith("track%d_frame_" % idx))
            res["video"].append((idx, pngs))
    return res


def read_wav(path):
    import wave
    with wave.open(path) as w:
        fs = w.getframerate()
        ch = w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, fs


# -----------------------------------------------------------------------------
#  images: QR codes and steganography
# -----------------------------------------------------------------------------

def zbar(image_path):
    if not have("zbarimg") or not os.path.exists(image_path):
        return []
    out, _, _ = _run(["zbarimg", "-q", "--raw", image_path], timeout=60)
    return [l for l in out.decode("utf-8", "replace").splitlines() if l.strip()]


def steghide(path, passphrases=("",)):
    """Try steghide extraction with each passphrase. Returns (passphrase, data) or None."""
    if not have("steghide") or os.path.splitext(path)[1].lower() not in (".jpg", ".jpeg", ".bmp", ".wav", ".au"):
        return None
    for pw in passphrases:
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "out.bin")
            _, _, rc = _run(["steghide", "extract", "-sf", path, "-p", pw, "-xf", dst, "-f", "-q"], timeout=60)
            if rc == 0 and os.path.exists(dst):
                return pw, open(dst, "rb").read()
    return None


def ocr(image_path):
    """Text in an image (tesseract). Returns '' when unavailable/empty."""
    if not have("tesseract") or not os.path.exists(image_path):
        return ""
    out, _, _ = _run(["tesseract", image_path, "-", "--psm", "6"], timeout=120)
    return out.decode("utf-8", "replace").strip()
