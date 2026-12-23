.PHONY: check fmt lint types test data daily schedule unschedule notebooks report-example

UNITS := $(or $(XDG_CONFIG_HOME),$(HOME)/.config)/systemd/user
DAILY := uapf-daily.service uapf-daily.timer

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
	uv run uapf fetch prices
	uv run uapf fetch weather
	uv run uapf fetch rates
	uv run uapf build
	uv run uapf check

# Brings the data up to date and forecasts tomorrow, unless that forecast is there already.
daily:
	uv run uapf daily

# Has systemd do the same every morning, on Linux, for as long as you are logged in (ops/). It needs
# the token saved with `uapf token`. Runs it once now, to show that it works from there too.
schedule:
	uv run uapf --version
	mkdir -p $(UNITS)
	for unit in $(DAILY); do sed 's|@CHECKOUT@|$(CURDIR)|g' ops/$$unit > $(UNITS)/$$unit || exit 1; done
	systemctl --user daemon-reload
	systemctl --user enable uapf-daily.timer
	systemctl --user restart uapf-daily.timer
	@echo "running it once, which takes a few minutes"
	systemctl --user start uapf-daily.service; failed=$$?; \
		journalctl --user -u uapf-daily.service -n 40 -o cat --no-pager; exit $$failed
	systemctl --user list-timers uapf-daily.timer --no-pager

unschedule:
	systemctl --user disable --now uapf-daily.timer
	cd $(UNITS) && rm -f $(DAILY)
	systemctl --user daemon-reload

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
