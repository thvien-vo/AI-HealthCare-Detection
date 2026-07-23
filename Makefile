.PHONY: install install-dev run-fall run-eyes run-stroke run-all test lint clean

install:
	pip install -r requirements.txt

install-dev:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements-dev.txt

run-fall:
	python main.py --mode fall --device cpu

run-eyes:
	python main.py --mode eyes

run-stroke:
	python main.py --mode stroke

run-all:
	python main.py --mode all

test:
	python -m pytest tests/ -v

lint:
	flake8 src/ main.py --max-line-length=100

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
