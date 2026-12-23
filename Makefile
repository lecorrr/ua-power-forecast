.PHONY: check fmt lint types test data notebooks report-example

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

# Runs every notebook again on your data and saves it with its outputs. Needs the data folder and
# saved runs of the validation and the test year with every model (`uv run uapf backtest --models
# all`, then the same with `--period test`).
notebooks:
	uv run --group notebooks jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.record_timing=False \
		notebooks/*.ipynb

# Writes the client report from the newest saved run of the test year into docs/client-report, the
# example kept in the repository. The HTML version, with the charts inside, stays out of git.
report-example:
	rm -rf docs/client-report
	uv run uapf report --period test --out docs/client-report
