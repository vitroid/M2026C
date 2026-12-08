# Keep the uv virtual environment outside Dropbox so each machine has its own environment.
export UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026C
PYTHON ?= $(UV_PROJECT_ENVIRONMENT)/bin/python

.PHONY: sync check-env bench-a bench-b bench-c bench-d bench-e bench-all figs pdf pdf-ja pdf-all clean-tex

sync:
	uv sync

check-env:
	$(PYTHON) -c "import sys, numpy, scipy, matplotlib, genice2, vdwp; print(sys.executable); print('vdwp.cage:', hasattr(vdwp, 'cage'))"

bench-a:
	$(PYTHON) scripts/bench_field_ablation.py

bench-b:
	$(PYTHON) scripts/bench_single_ablation.py

bench-c:
	$(PYTHON) scripts/bench_proton_disorder.py

bench-d:
	$(PYTHON) scripts/bench_h2_isotherm_sh.py

bench-e:
	$(PYTHON) scripts/bench_fft_density.py

bench-all: bench-a bench-b bench-c bench-d bench-e

figs:
	$(PYTHON) scripts/plot_figures.py

pdf:
	cd manuscript && latexmk -pdf -bibtex -interaction=nonstopmode M2026C.tex

pdf-ja:
	cd manuscript && latexmk -lualatex -bibtex -interaction=nonstopmode M2026C-ja.tex

pdf-all: pdf pdf-ja

clean-tex:
	cd manuscript && latexmk -c M2026C.tex M2026C-ja.tex
