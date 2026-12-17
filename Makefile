.PHONY: install test eval eval-gate run docker clean

install:
	pip install -r requirements.txt
	pip install pytest httpx

test:
	python -m pytest -q

# Report only (exit 0). The sample data contains deliberately flawed
# outputs, so the gated run below is expected to fail.
eval:
	python -m evalguard.cli --no-gate

eval-gate:
	python -m evalguard.cli --golden data/golden.jsonl --outputs data/sample_outputs.jsonl --documents data/documents.jsonl --out-json report.json --out-md report.md

run:
	uvicorn evalguard.api:app --reload

docker:
	docker build -t llm-evaluation-guardrails .
	docker run --rm -p 8000:8000 llm-evaluation-guardrails

clean:
	rm -rf .pytest_cache **/__pycache__ report.json report.md
