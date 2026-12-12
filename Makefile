.PHONY: install install-ml lint format test cov run notebook clean help

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package with dev tools and set up pre-commit
	pip install -e ".[dev]" && pre-commit install

install-ml:  ## Install the full ML stack (training/notebook)
	pip install -e ".[ml,notebook,dev]"

lint:  ## Check lint and formatting (no changes)
	ruff check . && ruff format --check .

format:  ## Auto-fix lint issues and format the code
	ruff check --fix . && ruff format .

test:  ## Run the test suite
	pytest

cov:  ## Run tests with a coverage report
	pytest --cov=urban_detection --cov-report=term-missing

run:  ## Train the model (requires the ML stack and the dataset)
	yolo detect train model=yolov8s.pt data=dataModel.yaml epochs=70 imgsz=640 batch=16 cls=2.0 project=runs

notebook:  ## Launch JupyterLab
	jupyter lab

clean:  ## Remove caches and build artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null; true
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info src/*.egg-info
