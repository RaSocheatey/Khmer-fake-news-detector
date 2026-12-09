# Shortcuts. On Windows without `make`, run the command shown on each line.
.PHONY: install dev web demo benchmark train serve dev-web test lint notebooks clean

install:      ## Python package + API
	pip install -e ".[app]"

dev:          ## everything for development
	pip install -e ".[dev,notebooks]"

web:          ## build the React app into web/dist (served by kfn serve)
	cd web && npm ci && npm run build

demo:         ## Khmer pipeline: news + dataset + train
	kfn demo

benchmark:    ## LIAR2: real labels, real results (~2 min)
	kfn benchmark

train:
	kfn train

serve:        ## web app + API on http://localhost:8000
	kfn serve

dev-web:      ## hot-reload frontend on :5173 (run `make serve` in another terminal)
	cd web && npm run dev

test:
	pytest

lint:
	ruff check src tests

notebooks:    ## re-run notebooks 01-03 and 05 (needs kfn demo + kfn benchmark)
	jupyter nbconvert --to notebook --execute --inplace notebooks/0[1235]_*.ipynb

clean:
	rm -rf data/processed/*.csv models/*.joblib reports/figures reports/benchmark reports/*.md reports/*.json reports/*.csv web/dist
