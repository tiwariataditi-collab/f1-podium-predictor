.PHONY: setup check-data eda train train-fast backtest evaluate artifacts app test lint docker

setup:
	python -m pip install -r requirements.txt -r requirements-dev.txt

check-data:
	python -c "from pathlib import Path; required=['races','results','drivers','constructors','qualifying','circuits']; missing=[f'{name}.csv' for name in required if not (Path('data/raw') / f'{name}.csv').exists()]; assert not missing, f'Missing raw files: {missing}'"

eda:
	python -m src.f1_podium_prediction.pipelines.eda --config configs/config.yml

train:
	python -m src.f1_podium_prediction.pipelines.train --config configs/config.yml

train-fast:
	python -m src.f1_podium_prediction.pipelines.train --config configs/config.yml

backtest:
	python -m src.f1_podium_prediction.pipelines.backtest --config configs/config.yml

evaluate:
	python -m src.f1_podium_prediction.pipelines.evaluate --config configs/config.yml

artifacts:
	python -m src.f1_podium_prediction.pipelines.build_app_artifacts --config configs/config.yml

app:
	streamlit run app/streamlit_app.py

test:
	python -m pytest -q

lint:
	python -m ruff check .

docker:
	docker build -t f1-podium .