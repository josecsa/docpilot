# Kubernetes docs commit used for the published results (pinned for reproducibility).
DOCS_REF ?= 380372f60632ed7ce70516ecaaab4710ffb8703a

.PHONY: install data eval eval-bm25 test lint serve up down

install:
	pip install -e ".[embeddings,postgres,dev]"

data:
	docpilot fetch --dest data/k8s-website --ref $(DOCS_REF)
	docpilot ingest --docs data/k8s-website/content/en/docs --out data/chunks.jsonl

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
