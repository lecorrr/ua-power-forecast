# Day-ahead electricity prices in Ukraine: how close the forecast gets

Validation year, 1 December 2024 to 30 November 2025: 365 days, 8,760 hours. Written 23 December 2026.

## In short

- For every hour of the next day you get a forecast of the price, a 50% and a 90% range around it, and the chance that the hour clears at the maximum price. It is ready before the day-ahead auction closes, at 12:00 Kyiv time the day before.
- Over these 365 days the forecast missed the price by 791 UAH/MWh on average, 16% less than the benchmark of repeating an earlier day's price (939), and was closer on 66% of the days.
- It missed by more than 2,000 UAH/MWh in 9.6% of the hours, against 14.7% for the benchmark.
- Its ranges held: the 90% range in 91.9% of the hours, the 50% range in 52.5%.
- These figures come from the year the models were chosen on, so they may flatter the forecast a little. A later year, held back until the models are final, will give figures that cannot.

## What you get each day

- The forecast: the middle of the likely prices for the hour, in UAH/MWh. Half of the time the price comes out above it, half of the time below.
- The 50% range: the price should fall inside it in one hour out of two.
- The 90% range: the price should fall inside it in nine hours out of ten. Where it reaches the maximum price, the cap is a real possibility.
- The chance of the cap: how likely the hour is to clear exactly at the maximum price the regulator allows.

A few hours of the forecast for Thursday 27 November 2025, with the price the auction set, which became known after it:

| time | forecast | 50% range | 90% range | chance of the cap | price |
|---|---:|---:|---:|---:|---:|
| 03:00 | 1,610 | 318 to 3,600 | 10 to 5,600 | <1% | 125 |
| 08:00 | 6,900 | 6,900 to 6,900 | 5,984 to 6,900 | 87% | 6,879 |
| 13:00 | 5,600 | 5,600 to 5,600 | 4,944 to 5,600 | 85% | 5,600 |
| 18:00 | 13,043 | 12,270 to 14,121 | 10,173 to 15,000 | 9% | 12,270 |
| 21:00 | 10,136 | 9,450 to 12,048 | 7,682 to 15,000 | 2% | 14,905 |

## How close it gets

|  | forecast | benchmark |
|---|---:|---:|
| Mean miss, UAH/MWh | 791 | 939 |
| Half of the hours missed by less than | 471 | 500 |
| Hours missed by more than 2,000 | 9.6% | 14.7% |
| Hours missed by more than 3,000 | 3.4% | 6.4% |

The benchmark repeats the price of the same hour a day earlier, or a week earlier for Mondays, Saturdays and Sundays. The difference in mean miss is far too large to be chance (Diebold-Mariano test, p < 0.001). Most of the gain comes from fewer large misses. The forecast had the smaller mean miss in 11 of the 12 months; in October 2025 the benchmark did better.

![Mean miss of the forecast and of the benchmark, month by month](charts/monthly_misses.png)

## Hours at the price cap

The regulator, NEURC, sets the highest and the lowest price allowed in each hour. In 13.1% of these hours the price cleared exactly at the maximum. The forecast moves to the cap in hours where it judges the cap more likely than not. At the cap its mean miss was 324 UAH/MWh (361 for the benchmark); below the cap, 862 (1,026).

Of the hours given a chance of the cap of 90% or more, 86% cleared at it; of those given under 10%, 3%.

## How far to trust the ranges

On average the 50% range was 1,207 UAH/MWh wide and the 90% range 3,299. The price fell under the 90% range in 5.3% of the hours and over it in 2.8%. The misses fall mostly under, since no price clears above the maximum cap. The 90% range held 96.3% of the prices that cleared at the cap and 91.2% of the others, so how often it holds depends on the kind of hour. Month by month it held between 86.2% (December 2024) and 96.5% (January 2025).

![Share of hours inside the 90% and the 50% range, month by month](charts/monthly_held.png)

## One week, forecast against the price

![The forecast and its ranges against the price, 24 to 30 November 2025](charts/week.png)

From Monday 24 November 2025 to Sunday 30 November 2025, Kyiv time. The dashed line is the maximum price the regulator allowed.

## How it works

Prices come from the ENTSO-E Transparency Platform for Ukraine and its neighbours (Hungary, Poland, Romania, Slovakia), weather forecasts from Open-Meteo for 6 places in Ukraine, the euro rate from the National Bank of Ukraine, and the price caps from the regulator's decisions. Each day the models learn again from the days before it, using only what was known when the auction closed, at 12:00 the day before delivery: the latest prices, weather forecasts made two days ahead, the calendar and the caps.

Two models forecast five points of each hour's price, gradient-boosted trees (LightGBM) and a small neural network (PyTorch), and their average is used: the middle point is the forecast and the others are the ends of the ranges. A separate model gives the chance of the cap. Each day the ranges are widened or narrowed by how far they missed in the 28 days before.

## Limits

- These figures come from the year the models were chosen on, so they may flatter the forecast a little. A later year, held back until the models are final, will give figures that cannot.
- When the market rules change, such as a new price cap, the forecast is weaker until it has seen some weeks under the new rules.
- Outages, grid emergencies and imports can move prices in ways that none of the inputs show in advance.
- The ranges hold over a period, not in every hour: read them as a measure of how uncertain an hour is, not as a guarantee.

Made by `uapf report` from the backtest run 20261222T225219Z-validation, on data 874a56cd and code a9e9cc9.
