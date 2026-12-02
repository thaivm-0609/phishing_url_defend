.PHONY: setup train compare run test collect synthetic demo

setup:
	python -m pip install -r requirements.txt

train:
	python -m src.modeling.trainer

compare:
	python -m src.modeling.evaluator

run:
	python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

demo:
	python -m src.modeling.trainer --synthetic
	python -m src.modeling.evaluator
	python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

test:
	pytest tests/ -v

collect:
	python -m src.data_collection.run_collection

synthetic:
	python -m src.modeling.trainer --synthetic
	python -m src.modeling.evaluator
