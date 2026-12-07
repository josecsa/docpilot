# Corpus config. The published results use the Kubernetes docs, pinned in the YAML.
CORPUS ?= corpora/kubernetes.yaml

.PHONY: install data eval eval-bm25 test lint serve up down

install:
	pip install -e ".[embeddings,postgres,dev]"

data:
	docpilot fetch --corpus $(CORPUS)
	docpilot ingest --corpus $(CORPUS) --out data/chunks.jsonl

eval:
	docpilot eval --retrievers bm25,dense,hybrid --update-readme README.md

eval-bm25:
	docpilot eval --retrievers bm25 --min-mrr 0.55

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

serve:
	docpilot serve

up:
	docker compose up --build

down:
	docker compose down
