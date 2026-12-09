.PHONY: test demo
PYTHON ?= python
test:
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) -m deepfake_lab demo --output data/demo
	$(PYTHON) -m deepfake_lab run --manifest data/demo/manifest.csv --config configs/demo.json --output runs/demo
