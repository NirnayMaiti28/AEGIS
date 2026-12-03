.PHONY: run test bench bench-list docker-up docker-down

run:
	AEGIS_API_KEY?=dev-aegis-key python -m gateway.main
test:
	pytest tests/ -q
bench:
	python -m benchmarks.run_all
bench-list:
	python -m benchmarks.run_all --list
bench-gpu:
	python -m benchmarks.run_all --only gpu
docker-up:
	docker compose up --build
docker-down:
	docker compose down
