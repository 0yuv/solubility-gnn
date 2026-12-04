PY      ?= python3
DATA    := data/delaney-processed.csv

.PHONY: all data audit baseline train eval test clean

all: audit baseline train

$(DATA):
	$(PY) -c "import urllib.request; urllib.request.urlretrieve('https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv', '$(DATA)')"

data: $(DATA)

audit: data
	$(PY) src/data.py

baseline: data
	$(PY) src/baseline.py

train: data
	$(PY) src/gin.py

# Full evaluation: baseline then graph model, all seeds.
eval: baseline train

test:
	$(PY) -m pytest tests/ -q

clean:
	rm -rf results __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache
