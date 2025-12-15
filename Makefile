PYTHON ?= python3.10
VENV ?= venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

.PHONY: help install sam2-assets check dashboard

help:
	@echo "make venv          # create Python 3.10 venv at ./venv"
	@echo "make install       # install project deps (includes SAM2.1)"
	@echo "make sam2-assets    # download SAM2.1 config/checkpoint"
	@echo "make check         # syntax check key modules"
	@echo "make dashboard     # run the Streamlit dashboard"

$(VENV)/bin/activate:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip setuptools wheel

venv: $(VENV)/bin/activate
	@echo "venv ready"

$(VENV)/.deps-installed: requirements.txt | $(VENV)/bin/activate
	$(PIP) install -r requirements.txt
	touch $(VENV)/.deps-installed

install: $(VENV)/.deps-installed

sam2-assets:
	mkdir -p configs/sam2.1
	curl -L -o configs/sam2.1/sam2.1_hiera_l.yaml \
	  https://raw.githubusercontent.com/facebookresearch/sam2/refs/heads/main/sam2/configs/sam2.1/sam2.1_hiera_l.yaml
	curl -L -o configs/sam2.1/sam2.1_hiera_s.yaml \
	  https://raw.githubusercontent.com/facebookresearch/sam2/refs/heads/main/sam2/configs/sam2.1/sam2.1_hiera_s.yaml
	curl -L -o sam2.1_hiera_large.pt \
	  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
	curl -L -o sam2.1_hiera_small.pt \
	  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

check: $(VENV)/.deps-installed
	$(PY) -m compileall src/segmentation.py dashboard.py

dashboard: install
	$(PY) -m streamlit run dashboard.py