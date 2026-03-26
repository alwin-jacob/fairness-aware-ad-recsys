.PHONY: data train-phase1 train-phase2 evaluate serve dashboard loadtest test clean

data:
	python scripts/generate_data.py --config configs/base.yaml

train-phase1:
	python scripts/train.py --config configs/phase1.yaml

train-phase2:
	python scripts/train.py --config configs/phase2.yaml

evaluate:
	python scripts/evaluate.py --config configs/phase2.yaml --all-models

serve:
	python scripts/serve.py --config configs/phase2.yaml

dashboard:
	python scripts/dashboard.py --config configs/phase2.yaml

loadtest:
	locust -f scripts/loadtest.py --headless -u 100 -r 20 --run-time 60s --host http://localhost:8000

test:
	pytest tests/ -v --tb=short

clean:
	rm -rf checkpoints/ data/processed/ __pycache__ .pytest_cache
