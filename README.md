# sdrflag

**Find every signal in a radio recording, work out what it is, demodulate it, decode it, and hunt for the flag.**

`sdrflag` is a signal-identification and decoding toolkit for RF capture-the-flag challenges (GRCon,
DownUnderCTF, BSides, HackTheBox...). Point it at an I/Q recording, a SigMF file, a WAV or a transport
stream: it finds every transmission in the capture, tests each against a library of CTF scenarios,
saves the demodulated audio, images, decoded text and carved files, and searches everything for flags.

```
$ python3 sdrflag.py --file sigid.sigmf-meta
...
Channels:
  #  frequency     bandwidth  SNR    modulation       content     audio
  1  914.6000 MHz  24.38 kHz  54 dB  FM               SSTV image  -
  2  914.6999 MHz  13.36 kHz  55 dB  FM               speech      signal02/914.6999_MHz_FM_voice_clean.wav
  3  914.8000 MHz  10.31 kHz  54 dB  NBFM AFSK1200    APRS/AX.25  -
  4  914.9000 MHz  15.70 kHz  51 dB  M17 4-FSK        voice+data  signal04/m17_voice.wav
  5  915.1001 MHz  80.62 kHz  54 dB  WBFM             RDS         signal05/915.1001_MHz_FM.wav
  ...
FLAGS FOUND:
   flag{rad1O_d4ta_5yst3M}        <- 915.1001 MHz: RDS data
   flag{no_31_b4uD_i5_en0ugH}     <- 915.3800 MHz: PSK31 (BPSK 31.25 Bd, varicode)
   flag{sl0w_en0uGh_f0r_U}        <- QR/barcode in 914.6000_MHz_FM_sstv_ScottieS1.png
   ...
```

---

## Contents

- [What it does](#what-it-does)
- [What it can identify and decode](#what-it-can-identify-and-decode)
- [Installation](#installation)
- [Usage](#usage)
- [Output](#output)
- [How flags are found](#how-flags-are-found)
- [Tested against real CTFs](#tested-against-real-ctfs)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Limitations and tips](#limitations-and-tips)
- [Credits](#credits)

---

## What it does

```
recording (I/Q, SigMF, WAV, .ts/.mp4, or live SDR / band scan)
   │
   ├─ SigMF metadata ─────── flags in text fields, pictures/QR codes drawn by annotation boxes
   │
   ├─ signal discovery ───── every transmission: centre, bandwidth, SNR, duty cycle
   │                         (neighbours kept apart; FSK lobes re-joined only when they alternate)
   │
   └─ per signal ─┬─ RF scenarios ──── digital TV (DVB-T, ATSC), analog TV, spectrum painting,
                  │                    CW, M17, PSK31, OOK/FSK/PSK data, DSB-SC, SSB (side + carrier)
                  ├─ demodulators ──── AM, NBFM, WBFM (+ stereo L-R, RDS, SCA/SAP subcarriers), USB/LSB
                  ├─ audio scenarios ─ speech, DTMF, Morse, SSTV, APT, WEFAX, AFSK/APRS, RTTY, POCSAG,
                  │                    PSK31, audio subcarriers, reversed / spectrum-inverted speech
                  ├─ bit scenarios ─── ASCII/UART/Manchester/NRZI/HDLC/POCSAG, base64/hex, file carving,
                  │                    bitmaps & QR codes
                  └─ post-processing ─ speech-to-text (+ NATO phonetic alphabet), QR (zbarimg), OCR
                                       (tesseract), steghide, strings, ROT13 / Morse / reversed text
```

Every scenario returns a 0–1 plausibility score, so the report ranks the likely answers first, and a
channel table summarises what each signal is. The tool wraps proven decoders (multimon-ng, direwolf,
ffmpeg, zbarimg, tesseract, steghide, sox, codec2) instead of re-implementing them, and falls back to its own
numpy implementations when a tool is missing.

## What it can identify and decode

| Category | Signal | How | External tool |
|---|---|---|---|
| Analog voice | AM, NBFM, WBFM | demodulate, clean up, transcribe | (pocketsphinx / Whisper) |
| | USB / LSB | sideband and suppressed-carrier frequency found from the spectrum | |
| | DSB-SC | squaring-line detection, sideband reception | |
| | Reversed / spectrum-inverted speech | variants rendered and transcribed, best one chosen | sox |
| Broadcast FM | Mono, **stereo L−R**, **RDS** (PS/RadioText), SCA/SAP subcarriers | pilot-locked 38 kHz demod, own RDS decoder | |
| Digital voice | **M17** (voice, callsigns, **SMS packets**) | built-in decoder: sync, de-scramble, de-interleave, Viterbi | codec2 (`c2dec`); `m17-demod` used if present |
| Text modes | CW Morse (any speed), **PSK31**, RTTY | built-in | multimon-ng (Morse) |
| Packet / paging | APRS / AX.25, POCSAG, FLEX, EAS/SAME | | multimon-ng, direwolf |
| Tones | DTMF (with repeat detection) | | multimon-ng |
| Images | SSTV (Martin, Scottie, Robot, PD), NOAA APT, WEFAX, line rasters, spectrum paintings, bits-as-bitmap | built-in | zbarimg (QR), tesseract (OCR) |
| Data | OOK/ASK, 2/4-FSK, GFSK, BPSK/QPSK burst analysis → bits → ASCII, UART, Manchester, NRZI, HDLC, base64/hex/base32, embedded files (PNG/JPEG/ZIP/PDF/...) | built-in (`modulation_id.py` gives URH settings) | steghide, strings |
| Video | DVB-T (generates a gr-dtv receiver), ATSC 8VSB (generates `atsc_rx.py`), analog TV raster | GNU Radio gr-dtv | ffmpeg |
| Media | `.ts/.mp4/.mkv`: every audio track and video frames analysed | | ffmpeg, tesseract |
| Metadata | SigMF: flags in text fields; QR / pictures drawn with annotations | | zbarimg |

## Installation

Tested on Ubuntu 24.04 with GNU Radio 3.10 and Python 3.12. Debian, Kali, DragonOS and other
Debian-based distributions use the same package names.

```bash
git clone https://github.com/AlphaNorse/SDRFlag/sdrflag.git
cd sdrflag
make install          # apt packages (sudo) + pip packages, then shows what was found
```

Or step by step:

```bash
sudo apt install $(grep -v '^#' apt-packages.txt)
python3 -m pip install -r requirements.txt
python3 sdrflag.py --deps         # which decoders are available
```

`apt-packages.txt` lists the system packages and `requirements.txt` the Python ones. Only Python 3,
numpy and GNU Radio are essential. Every external decoder is optional: if one is missing, the
report says which tool to install, and everything else still runs.

**Optional extras**

| | |
|---|---|
| `make speech` | Installs [Whisper](https://github.com/openai/whisper), which recognises speech far more accurately than the default pocketsphinx. It downloads a model on first use. Pick the model with `SDRFLAG_WHISPER_MODEL=small`. |
| `m17-demod` | The reference M17 demodulator ([m17-cxx-demod](https://github.com/mobilinkd/m17-cxx-demod)). It's used when it is on `PATH`. Without it the built-in decoder runs. |
| `gr-osmosdr` | Needed for live capture and band scanning with an RTL-SDR, HackRF, etc. |

## Usage

```bash
# SigMF: sample rate, data type and centre frequency come from the metadata
python3 sdrflag.py --file capture.sigmf-meta

# raw I/Q (no header): give the sample rate (and optionally the centre frequency)
python3 sdrflag.py --file dump.cfile --samp-rate 2e6 --freq 433.92e6
python3 sdrflag.py --file dump.cu8 --format cu8 --samp-rate 2.4e6

# audio recordings (sample rate from the header)
python3 sdrflag.py --file recording.wav

# transport streams / media: every audio track and video frames
python3 sdrflag.py --file atsc.ts

# only some channels (offsets from centre, or absolute with --freq)
python3 sdrflag.py --file dump.iq --format fc32 --samp-rate 882e3 --channels -160e3,180e3

# live SDR
python3 sdrflag.py --live --freq 145.8e6 --samp-rate 1e6 --dwell 120
python3 sdrflag.py --scan 420e6 450e6 --samp-rate 2.4e6 --gain 30 --dwell 15

# the Makefile shortcut
make run FILE=capture.sigmf-meta
```

| Option | Meaning |
|---|---|
| `--file PATH` | I/Q (`.cfile .complex .iq .cu8 .cs8 .cs16`), SigMF (`.sigmf-meta/.sigmf-data`), WAV, or media (`.ts .mp4 .mkv`) |
| `--format` | `auto` (default), `fc32`, `cs8`, `cu8`, `cs16` for raw I/Q |
| `--samp-rate`, `--freq` | sample rate (required for raw I/Q) and centre frequency (for absolute labels) |
| `--max-seconds` | how much of the recording to analyse (default 180) |
| `--channels`, `--channel-bw` | analyse only these frequencies |
| `--max-signals`, `--min-snr` | discovery limits (default 12 signals, 8 dB) |
| `--flag-regex` | your CTF's flag format (default: `flag{...}`, `ctf{...}`, `<prefix>{...}` and more) |
| `--transcribe auto/on/off` | speech-to-text of voice channels (default `auto`: every channel that carries speech) |
| `--out DIR` | output folder (default `ctf_out/`) |
| `--deps` | show which external tools are installed |
| `--live`, `--scan`, `--dwell`, `--gain`, `--source`, `--device-args`, `--ppm` | SDR capture |

`modulation_id.py` also works on its own. It identifies the modulation of a burst and prints the
matching [Universal Radio Hacker](https://github.com/jopohl/urh) settings.

## Output

Each run creates a timestamped folder:

```
ctf_out/20261203_101500/
├── report.md                 # flags, channel table, ranked scenarios, per-signal details
├── report.json               # the same, machine readable
├── capture_waterfall.png
├── sigmf_annotations.png     # if the SigMF annotations draw a picture / QR code
└── signal01/ ... signalNN/   # one folder per signal
    ├── waterfall.png
    ├── <freq>_<demod>.wav              # demodulated audio
    ├── <freq>_<demod>_voice_clean.wav  # levelled, voice-band audio to listen to
    ├── *_reversed.wav, *_inverted.wav  # speech variants
    ├── *_sstv_*.png, *_raster_*.png    # decoded images
    ├── m17_voice.wav, m17_codec2_3200.bin
    ├── burst*_bits.txt, carved files, bitmaps
    ├── dvbt_rx.py / atsc_rx.py         # generated receivers for digital TV
    └── other_demods/                   # demodulations that don't fit the signal
```

The console shows the channel table, the flags found and the top-ranked scenarios with their evidence.

## How flags are found

* **Pattern matching:** `flag{...}` style strings everywhere: decoded text, transcripts, RDS,
  pager messages, packets, OCR, QR codes, strings of carved files, SigMF metadata. Set your CTF's
  format with `--flag-regex`.
* **Plain-language flags:** sentences like `FLAG 1 IS KALADIN` or `the flag is ITELILELCSEMZPCC`
  (typical in Morse and voice).
* **Phonetic alphabet:** for voice flags read out as `november november sierra x-ray ...`, the tool
  finds "the flag is" and decodes the letters with a NATO-alphabet grammar. It votes over several
  recogniser settings and audio variants, and marks the letters it is unsure of (e.g.
  `ywkscicxi[g|d]txbmyv`).
* **Spoken flags:** "d u c t f open curly brace ..." is rebuilt as `DUCTF{...}`.
* **Repeating sequences:** a DTMF string or message that repeats is reported as a flag candidate.
* **Hidden layers:** QR codes in SSTV images and carved JPEGs, steghide payloads (using words found
  elsewhere as passphrases), and ROT13, reversed, Morse and base64 text transforms.

## Tested against real CTFs

**GRCon 2022: "Signal identification" (13 flags in one 960 kHz recording).** The capture was
re-created from the challenge author's published transmitter and assets
([argilo/grcon22](https://github.com/argilo/grcon22)) with `make grcon22`:

| # | Signal | Offset | How sdrflag decodes it | Result |
|---|---|---|---|---|
| 1 | NBFM voice | −300 kHz | FM demod → speech → NATO-alphabet decoding | ✅ |
| 2 | WBFM mono | +100 kHz | WBFM L+R → speech → phonetic | ✅ |
| 3 | WBFM stereo | +100 kHz | pilot-locked 38 kHz L−R → speech → phonetic | ✅ |
| 4 | RDS | +100 kHz | RDS RadioText | ✅ |
| 5 | AM voice | +400 kHz | AM (channel widened to the free spectrum) → phonetic | ⚠️ 15/16 letters (one "delta" heard as "golf") |
| 6 | USB voice | +386 kHz | sideband + carrier from the spectrum → phonetic | ✅ |
| 7 | LSB voice | +420 kHz | sideband + carrier from the spectrum → phonetic | ✅ (one letter flagged as uncertain) |
| 8 | CW 8 WPM | +412 kHz | keyed-carrier Morse | ✅ |
| 9 | M17 | −100 kHz | built-in M17 decoder → Codec2 voice → phonetic | ✅ |
| 10 | APRS | −200 kHz | multimon-ng + direwolf | ✅ |
| 11 | PSK31 | +380 kHz | built-in BPSK31 varicode decoder | ✅ |
| 12 | POCSAG | +300 kHz | multimon-ng + built-in decoder | ✅ |
| 13 | SSTV (QR code in the picture) | −400 kHz | Scottie S1 decoder → zbarimg | ✅ |

All 11 transmitters are found and identified correctly, including the five packed into 48 kHz around
+400 kHz. Twelve flags are recovered exactly. The thirteenth is off by one letter; it was read out in
the phonetic alphabet over narrowband AM, and pocketsphinx is the weak link there. With Whisper
installed (`make speech`) the phonetic letters are recognised far more reliably.

**GRCon 2025 signal-identification capture** (`sigid-1`, solutions in
[N. Rogers' write-up](https://livethisdream.github.io/posts/grcon25-ctf/)):
* CW → `flag1: KALADIN`
* M17 SMS → `flag2{ashynburns}`, plus the M17 voice (Codec2) rendered to WAV and its phonetic
  spelling decoded (`juliet tango hotel echo ...`; confirm by listening)
* APRS → `flag4{theeverstormcomes}`
* DSB-SC DTMF → `4253222600`

The write-up's other techniques are covered by synthetic tests: ATSC (generated receiver, audio
subcarriers, reversed speech, OCR), the Radiant 2FSK file transfer (JPEG with QR, steghide and text
flags), WBFM with RDS and SCA, and PAL spectrum-inverted audio.

**SigMF sample with three signals** (flag in `core:description`, QR code drawn by annotations):
all three signals are separated, and both `flag{thankyou}` and `flag{marc}` are found.

## Testing

```bash
make test        # ~10 quick synthetic scenarios (FSK text, OOK UART, CW, DTMF, APRS, POCSAG, SSTV, ...)
make test-all    # all 32 scenarios, including DVB-T, ATSC, Radiant, WBFM/RDS/SCA, SigMF (~45 min)
make grcon22     # re-create the GRCon22 capture and check all 13 flags (~30 min, needs gr-rds)
make lint
```

`ctf_test_signals.py` synthesises each challenge type, runs the triage and checks that the right
scenario ranks top and the flag is recovered. Run `python3 ctf_test_signals.py --generate-only
--outdir challenges/` to write the practice signals without analysing them, which is useful for
team training.

## Project layout

| File | Role |
|---|---|
| `sdrflag.py` | Main program: input handling, signal discovery, RF scenarios, demodulators, audio suite, transcription, reports |
| `ctf_decoders.py` | Decoders and helpers: SSTV, APT, RDS, AX.25, POCSAG, RTTY, PSK31, M17, DTMF, Morse, bit-level analysis, file carving, speech and phonetic-alphabet recognition |
| `ctf_external.py` | Wrappers for external tools (multimon-ng, direwolf, ffmpeg, zbarimg, tesseract, steghide, m17-demod, sox) and the dependency report |
| `modulation_id.py` | Burst detection, modulation classification (ASK/FSK/PSK, symbol rate, levels) and URH settings |
| `ctf_test_signals.py` | Synthetic CTF signal generator, regression tests, GRCon22 re-creation |
| `apt-packages.txt`, `requirements*.txt` | Dependencies |
| `Makefile` | install, run, test, grcon22, lint |

## Limitations and tips

* **Speech recognition** with pocketsphinx is good, but it can still swap a letter in a phonetic
  flag, especially on narrowband (SSB/AM) audio. The tool shows which letters it was unsure of.
  Install Whisper (`make speech`) for better accuracy, and always listen to the `*_voice_clean.wav`
  before submitting.
* **Long recordings** take time and memory. The 135 s, 960 kHz (1 GB) GRCon22 capture takes about
  40 minutes on 2 CPU cores, including speech recognition, and several GB of RAM (it ran within 7 GB).
  Use `--max-seconds` or `--channels` to limit the work, and `--transcribe off` to skip speech-to-text.
* **Digital TV** produces a ready-to-run GNU Radio receiver script rather than decoding inline,
  because DVB-T/ATSC demodulation is slow.
* **M17**: the built-in decoder handles voice (stream), link setup (callsigns) and packet/SMS frames,
  but not encrypted streams.
* **Unknown modulations**: start with the channel table and `waterfall.png`, then `modulation_id.py`
  for the URH settings.

## Credits

* GRCon22 CTF challenges and assets: Clayton Smith (VE3IRR), [argilo/grcon22](https://github.com/argilo/grcon22)
* GRCon25 CTF write-up: [N. Rogers](https://livethisdream.github.io/posts/grcon25-ctf/)
* M17 protocol constants: the [M17 specification](https://spec.m17project.org/) and
  [m17-cxx-demod](https://github.com/mobilinkd/m17-cxx-demod)
* PSK31 varicode: G3PLX's PSK31 specification
* Built on [GNU Radio](https://www.gnuradio.org/), [multimon-ng](https://github.com/EliasOenal/multimon-ng),
  [Dire Wolf](https://github.com/wb2osz/direwolf), [Codec2](https://github.com/drowe67/codec2),
  [pocketsphinx](https://github.com/cmusphinx/pocketsphinx), ffmpeg, ZBar, Tesseract and steghide

## License

/*
 * ----------------------------------------------------------------------------
 * "THE BEER-WARE LICENSE" (Revision 42):
 * AlphaNorse wrote this toolkit.  As long as you retain this notice you
 * can do whatever you want with this stuff. If we meet some day, and you think
 * this stuff is worth it, you can buy me a beer in return.   -Ayden
 * ----------------------------------------------------------------------------
 */.
