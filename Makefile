.PHONY: install lint typecheck test harness all clean

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests harness
	ruff format --check src tests harness

typecheck:
	mypy

test:
	pytest --cov=toolregistry --cov-report=term-missing

harness:
	python -m harness.run

all: lint typecheck test harness

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage build dist *.egg-info
