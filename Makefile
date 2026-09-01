# Makefile for development commands

.PHONY: help install install-dev test lint format clean run-api run-frontend

help:
	@echo "AI Voice Deepfake Shield - Development Commands"
	@echo "================================================"
	@echo "make install          - Install dependencies"
	@echo "make install-dev      - Install with dev dependencies"
	@echo "make test             - Run tests"
	@echo "make lint             - Run linter (flake8)"
	@echo "make format           - Format code with black"
	@echo "make clean            - Remove cache and build files"
	@echo "make run-api          - Start FastAPI server"
	@echo "make run-frontend     - Start Streamlit frontend"
	@echo "make download-data    - Download datasets (ASVspoof2019, WaveFake, MLAAD)"
	@echo "make preprocess-data  - Preprocess downloaded data"
	@echo "make train            - Train model"
	@echo "make evaluate         - Evaluate model"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=. --cov-report=html

lint:
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 . --count --exit-zero --max-complexity=10 --max-line-length=88 --statistics

format:
	black .

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ .coverage htmlcov/

run-api:
	python -m api.app --model-path models/checkpoints/best.pt

run-frontend:
	streamlit run frontend/app.py

download-data:
	python -m data.download --dataset asvspoof2019 --output-dir data/raw
	python -m data.download --dataset wavefake --output-dir data/raw

preprocess-data:
	python -m data.preprocess --input-dir data/raw --output-dir data/processed

split-data:
	python -m data.split --input-dir data/processed --split-dir data/splits

train:
	python -m train.trainer --config train/configs/default.yaml

evaluate:
	python -m eval.evaluator --model-path models/checkpoints/best.pt --test-dir data/splits/eval

requirements-freeze:
	pip freeze > requirements-frozen.txt
