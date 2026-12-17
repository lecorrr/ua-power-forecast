.PHONY: check fmt lint types test data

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
