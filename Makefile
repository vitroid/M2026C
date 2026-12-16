# Keep the uv virtual environment outside Dropbox so each machine has its own environment.
export UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026C
PYTHON ?= $(UV_PROJECT_ENVIRONMENT)/bin/python

.PHONY: sync check-env test bench-a bench-b bench-c bench-multi bench-d bench-e bench-indep bench-ablation bench-sens bench-all figs pdf pdf-ja pdf-v3 pdf-ja-v3 pdf-all clean-tex

sync:
	uv sync

check-env:
	$(PYTHON) -c "import sys, numpy, scipy, matplotlib, genice2, vdwp; print(sys.executable); print('vdwp.cage:', hasattr(vdwp, 'cage'))"

test:
	$(PYTHON) -m unittest discover -s tests -v

bench-a:
	$(PYTHON) scripts/bench_field_ablation.py

bench-b:
	$(PYTHON) scripts/bench_single_ablation.py

bench-c:
	$(PYTHON) scripts/bench_proton_disorder.py

bench-multi:
	$(PYTHON) scripts/bench_h2_multi.py

bench-d:
	$(PYTHON) scripts/bench_h2_isotherm_sh.py

bench-e:
	$(PYTHON) scripts/bench_fft_density.py

bench-indep:
	$(PYTHON) scripts/bench_independent_validation.py

bench-ablation:
	$(PYTHON) scripts/bench_sampling_and_interp_ablations.py

bench-sens:
	$(PYTHON) scripts/bench_physical_sensitivity.py

bench-all: bench-a bench-b bench-c bench-multi bench-d bench-e bench-indep bench-ablation bench-sens

figs:
	$(PYTHON) scripts/plot_figures.py

pdf:
	cd manuscript && latexmk -pdf -bibtex -interaction=nonstopmode M2026C.tex

pdf-ja:
	cd manuscript && latexmk -lualatex -bibtex -interaction=nonstopmode M2026C-ja.tex

pdf-v3:
	cd manuscript && latexmk -pdf -bibtex -interaction=nonstopmode M2026C-v3.tex

pdf-ja-v3:
	cd manuscript && latexmk -lualatex -bibtex -interaction=nonstopmode M2026C-ja-v3.tex

pdf-all: pdf-v3 pdf-ja-v3

clean-tex:
	cd manuscript && latexmk -c M2026C.tex M2026C-ja.tex M2026C-v3.tex M2026C-ja-v3.tex
