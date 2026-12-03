PYTHON ?= python3
PIP ?= $(PYTHON) -m pip
OUT ?= ctf_out
FILE ?=
RATE ?=

QUICK_TESTS = fsk_ascii,ook_uart,cw_morse,am_dtmf,fm_aprs,pocsag,sstv_wav,rtty_wav,adjacent_signals,sigmf_meta
SOURCES = sdrflag.py ctf_decoders.py ctf_external.py modulation_id.py ctf_test_signals.py

.PHONY: help deps pip install speech check run test test-all grcon22 grcon22-assets lint clean

help:            ## show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-15s %s\n", $$1, $$2}'

deps:            ## install system packages (sudo apt)
	sudo apt-get update
	sudo apt-get install -y $$(grep -v '^\s*#' apt-packages.txt | grep -v '^\s*$$' | tr '\n' ' ')

pip:             ## install Python packages
	$(PIP) install -r requirements.txt

install: deps pip check  ## everything needed to run sdrflag

speech:          ## optional: Whisper speech recognition (more accurate than pocketsphinx)
	$(PIP) install -r requirements-speech.txt

check:           ## report which external decoders are available
	$(PYTHON) sdrflag.py --deps

run:             ## triage a recording: make run FILE=capture.sigmf-meta  (RATE=2e6 for raw I/Q)
	@test -n "$(FILE)" || (echo "usage: make run FILE=<recording> [RATE=<samp rate>]"; exit 1)
	$(PYTHON) sdrflag.py --file "$(FILE)" $(if $(RATE),--samp-rate $(RATE),) --out $(OUT)

test:            ## quick regression tests on synthetic CTF signals (~5 min)
	$(PYTHON) ctf_test_signals.py --only $(QUICK_TESTS) --outdir test_out

test-all:        ## every synthetic scenario (~45 min)
	$(PYTHON) ctf_test_signals.py --outdir test_out

grcon22-assets:  ## fetch the GRCon22 CTF challenge assets (third_party/grcon22)
	mkdir -p third_party
	test -d third_party/grcon22 || git clone --depth 1 https://github.com/argilo/grcon22 third_party/grcon22

grcon22: grcon22-assets  ## re-create the GRCon22 'Signal identification' capture and check all 13 flags
	$(PYTHON) ctf_test_signals.py --grcon22 third_party/grcon22/sigid --outdir test_out

lint:            ## static checks
	$(PYTHON) -m pyflakes $(SOURCES)

clean:           ## remove outputs
	rm -rf $(OUT) test_out __pycache__
