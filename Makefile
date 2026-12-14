.PHONY: install test train web
install:
	pip install -r requirements.txt
test:            ## uses the saved model in artifacts/, no download needed
	pytest -q
train:           ## downloads PolicyQA and PrivacyQA (about 95 MB), retrains both models and rewrites results/eval.json
	python experiments/run_eval.py
web:             ## the website at http://localhost:7860
	uvicorn web.server:app --port 7860
