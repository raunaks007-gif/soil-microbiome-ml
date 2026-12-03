.PHONY: all setup test test-ext run-app pptx resources download dada2 eda features model interpret

PYTHON ?= ./.mamba/env/bin/python
RSCRIPT ?= ./.mamba/bioinfo/bin/Rscript

all: eda features model interpret test

resources:
	$(PYTHON) scripts/check_resources.py

download:
	$(PYTHON) scripts/download_fastq.py

dada2:
	$(PYTHON) scripts/process_sequences.py

eda:
	$(PYTHON) scripts/phase3_eda.py

features:
	$(PYTHON) scripts/phase4_features.py

model:
	$(PYTHON) scripts/phase5_models.py

interpret:
	$(PYTHON) scripts/phase6_interpret.py

test:
	$(PYTHON) -m pytest tests/ -v

test-ext:
	$(PYTHON) -m pytest tests_ext/ -v

run-app:
	$(PYTHON) -m streamlit run app/app.py --server.port 8501

pptx:
	$(PYTHON) scripts_ext/build_presentation.py
