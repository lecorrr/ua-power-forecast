.PHONY: check fmt lint types test data notebooks

check: lint types test

fmt:
	uv run ruff format .

lint:
	uv run ruff format --check .
	uv run ruff check .

types:
	uv run mypy

test:
	uv run pytest --cov

data:
	uv run uapf fetch weather
	uv run uapf fetch rates
	uv run uapf fetch prices
	uv run uapf build
	uv run uapf check

# Runs every notebook again on your data and saves it with its outputs. Needs the data folder
# and a saved validation run (`uv run uapf backtest`).
notebooks:
	uv run --group notebooks jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.record_timing=False \
		notebooks/*.ipynb
