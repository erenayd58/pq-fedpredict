.PHONY: up down validate_data train_local lint

# Always invoke docker compose from workspace root so build contexts resolve correctly
up:
	cd .. && docker compose up --build

down:
	cd .. && docker compose down -v

validate_data:
	docker exec -it ingestion-validator python validate_batch.py data_samples/v1.0.0/clean

train_local:
	cd .. && docker compose run --rm fl-server python /app/src/train/train_local.py

lint:
	black .
	isort .
	flake8 .
	python3 -m pytest tests/pipeline tests/monitor tests/api -q
