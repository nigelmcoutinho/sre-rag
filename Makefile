.PHONY: install ingest rebuild ask docker-build docker-ingest docker-ask

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements.txt

ingest:
	python ingest.py

rebuild:
	python ingest.py --rebuild

ask:
	python ask.py

docker-build:
	docker build -t sre-rag .

docker-ingest:
	docker run --rm --env-file .env -v $(PWD)/data:/app/data sre-rag ingest.py

docker-ask:
	docker run --rm -it --env-file .env -v $(PWD)/data:/app/data sre-rag ask.py
