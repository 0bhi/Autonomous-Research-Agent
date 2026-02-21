.PHONY: install setup setup-full migrate up down test lint format clean verify

install:
	pip install -r requirements.txt

setup: install
	@if [ ! -f .env ]; then \
		cp .env.example .env 2>/dev/null || echo "# Environment variables" > .env; \
		echo "Created .env file. Please update with your configuration."; \
	fi

setup-full: setup migrate verify
	@echo "Full setup complete!"

verify:
	python scripts/verify_setup.py

migrate:
	alembic upgrade head

migrate-create:
	alembic revision --autogenerate -m "$(msg)"

up:
	cd docker && docker compose up -d

down:
	cd docker && docker compose down

run:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

run-worker:
	python -m src.workflows.worker

test:
	pytest tests/ -v --cov=src --cov-report=html

lint:
	ruff check src/ tests/
	mypy src/

format:
	black src/ tests/
	ruff check --fix src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .coverage htmlcov dist build *.egg-info

