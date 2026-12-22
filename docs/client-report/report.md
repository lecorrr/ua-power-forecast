# Day-ahead electricity prices in Ukraine: how close the forecast gets

Validation year, 1 December 2024 to 30 November 2025: 365 days, 8,760 hours. Written 22 December 2026.

## In short

- For every hour of the next day you get a forecast of the price, a 50% and a 90% range around it, and the chance that the hour clears at the maximum price. It is ready before the day-ahead auction closes, at 12:00 Kyiv time the day before.
- Over these 365 days the forecast missed the price by 810 UAH/MWh on average, 14% less than the benchmark of repeating an earlier day's price (939), and was closer on 62% of the days.
- It missed by more than 2,000 UAH/MWh in 9.9% of the hours, against 14.7% for the benchmark.
- Its ranges held the price as often as they claim: the 90% range in 89.9% of the hours, the 50% range in 51.5%.
- These figures come from the year the models were chosen on, so they may flatter the forecast a little. A later year, held back until the models are final, will give figures that cannot.

## What you get each day

- The forecast: the middle of the likely prices for the hour, in UAH/MWh. Half of the time the price comes out above it, half of the time below.
- The 50% range: the price should fall inside it in one hour out of two.
- The 90% range: the price should fall inside it in nine hours out of ten. Where it reaches the maximum price, the cap is a real possibility.
- The chance of the cap: how likely the hour is to clear exactly at the maximum price the regulator allows.

A few hours of the forecast for Thursday 27 November 2025, with the price the auction set, which became known after it:

| time | forecast | 50% range | 90% range | chance of the cap | price |
|---|---:|---:|---:|---:|---:|
| 03:00 | 1,936 | 376 to 2,929 | 10 to 4,798 | <1% | 125 |
| 08:00 | 6,900 | 6,880 to 6,900 | 5,541 to 6,900 | 87% | 6,879 |
| 13:00 | 5,600 | 5,580 to 5,600 | 4,499 to 5,600 | 85% | 5,600 |
| 18:00 | 12,864 | 11,844 to 14,437 | 9,234 to 15,000 | 9% | 12,270 |
| 21:00 | 9,815 | 9,133 to 11,824 | 7,271 to 15,000 | 2% | 14,905 |

## How close it gets

|  | forecast | benchmark |
|---|---:|---:|
| Mean miss, UAH/MWh | 810 | 939 |
| Half of the hours missed by less than | 495 | 500 |
| Hours missed by more than 2,000 | 9.9% | 14.7% |
| Hours missed by more than 3,000 | 3.5% | 6.4% |

The benchmark repeats the price of the same hour a day earlier, or a week earlier for Mondays, Saturdays and Sundays. The difference in mean miss is far too large to be chance (Diebold-Mariano test, p < 0.001). In a typical hour the forecast and the benchmark do about as well; the gain comes from fewer large misses. The forecast had the smaller mean miss in 11 of the 12 months; in October 2025 the benchmark did better.

![Mean miss of the forecast and of the benchmark, month by month](charts/monthly_misses.png)

## Hours at the price cap

The regulator, NEURC, sets the highest and the lowest price allowed in each hour. In 13.1% of these hours the price cleared exactly at the maximum. The forecast moves to the cap in hours where it judges the cap more likely than not. At the cap its mean miss was 353 UAH/MWh (361 for the benchmark); below the cap, 878 (1,026).

Of the hours given a chance of the cap of 90% or more, 86% cleared at it; of those given under 10%, 3%.

## How far to trust the ranges

On average the 50% range was 1,134 UAH/MWh wide and the 90% range 3,030. The price fell under the 90% range in 6.7% of the hours and over it in 3.4%. The misses fall mostly under, since no price clears above the maximum cap. The 90% range held 96.7% of the prices that cleared at the cap and 88.9% of the others, so how often it holds depends on the kind of hour. Month by month it held between 85.7% (March 2025) and 95.7% (June 2025).

![Share of hours inside the 90% and the 50% range, month by month](charts/monthly_held.png)

## One week, forecast against the price

![The forecast and its ranges against the price, 24 to 30 November 2025](charts/week.png)

From Monday 24 November 2025 to Sunday 30 November 2025, Kyiv time. The dashed line is the maximum price the regulator allowed.

## How it works

Prices come from the ENTSO-E Transparency Platform for Ukraine and its neighbours (Hungary, Poland, Romania, Slovakia), weather forecasts from Open-Meteo for 6 places in Ukraine, the euro rate from the National Bank of Ukraine, and the price caps from the regulator's decisions. Each day the models learn from the year before, using only what was known at 12:00 the day before the auction: the latest prices, weather forecasts made two days ahead, the calendar and the caps.

Gradient-boosted trees (LightGBM) forecast five points of each hour's price, the middle one being the forecast and the others the ends of the ranges. A separate model gives the chance of the cap. Each day the ranges are widened or narrowed by how far they missed in the 28 days before.

## Limits

- These figures come from the year the models were chosen on, so they may flatter the forecast a little. A later year, held back until the models are final, will give figures that cannot.
- When the market rules change, such as a new price cap, the forecast is weaker until it has seen some weeks under the new rules.
- Outages, grid emergencies and imports can move prices in ways that none of the inputs show in advance.
- The ranges hold over a period, not in every hour: read them as a measure of how uncertain an hour is, not as a guarantee.

Made by `uapf report` from the backtest run 20261222T133516Z-validation, on data 874a56cd and code fe88f68.
