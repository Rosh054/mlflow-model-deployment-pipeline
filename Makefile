.PHONY: install train mlflow api up down test demo clean lint

PYTHON ?= python3
VENV ?= .venv
PIP = $(VENV)/bin/pip
PY = $(VENV)/bin/python

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Install complete. Activate with: source $(VENV)/bin/activate"

train:
	$(PY) scripts/run_training.py --n-rows 5000

train-smoke:
	$(PY) scripts/run_training.py --n-rows 500

mlflow:
	$(PY) scripts/start_mlflow.py

api:
	$(PY) -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

up:
	docker compose up --build -d

down:
	docker compose down

test:
	$(PY) -m pytest tests/ -v --tb=short

demo: train
	@echo "Starting API in background for demo seeding..."
	@$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
	@sleep 3
	$(PY) scripts/seed_demo_predictions.py --count 10
	@pkill -f "uvicorn app.main:app" || true

lint:
	$(VENV)/bin/ruff check app ml scripts tests

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache htmlcov .coverage
	rm -rf mlruns data/*.csv data/*.db data/artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
