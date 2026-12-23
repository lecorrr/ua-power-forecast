# Day-ahead electricity prices in Ukraine: how close the forecast gets

Test year, 1 December 2025 to 30 November 2026: 365 days, 8,760 hours. Written 23 December 2026.

## In short

- For every hour of the next day you get a forecast of the price, a 50% and a 90% range around it, and the chance that the hour clears at the maximum price. It is ready before the day-ahead auction closes, at 12:00 Kyiv time the day before.
- Over these 365 days the forecast missed the price by 1,443 UAH/MWh on average, 22% less than the benchmark of repeating an earlier day's price (1,850), and was closer on 69% of the days.
- Repeating yesterday's price on every day did better than the benchmark here (1,597). The forecast's average miss was 10% less than that.
- It missed by more than 2,000 UAH/MWh in 24.1% of the hours, against 32.0% for the benchmark.
- Its ranges held the price as often as they claim: the 90% range in 89.7% of the hours, the 50% range in 51.9%.
- These figures come from a year held back while the models were chosen, so they show how the forecast does on prices it was not tuned to.

## What you get each day

- The forecast: the middle of the likely prices for the hour, in UAH/MWh. Half of the time the price comes out above it, half of the time below.
- The 50% range: the price should fall inside it in one hour out of two.
- The 90% range: the price should fall inside it in nine hours out of ten. Where it reaches the maximum price, the cap is a real possibility.
- The chance of the cap: how likely the hour is to clear exactly at the maximum price the regulator allows.

A few hours of the forecast for Thursday 26 November 2026, with the price the auction set, which became known after it:

| time | forecast | 50% range | 90% range | chance of the cap | price |
|---|---:|---:|---:|---:|---:|
| 03:00 | 6,497 | 5,400 to 7,783 | 2,775 to 10,880 | <1% | 6,300 |
| 08:00 | 14,174 | 12,554 to 15,000 | 9,090 to 15,000 | 46% | 15,000 |
| 13:00 | 12,451 | 9,874 to 13,771 | 4,430 to 15,000 | 3% | 13,000 |
| 18:00 | 15,000 | 14,469 to 15,000 | 12,317 to 15,000 | 59% | 15,000 |
| 21:00 | 15,000 | 13,851 to 15,000 | 11,131 to 15,000 | 55% | 14,999 |

## How close it gets

|  | forecast | benchmark |
|---|---:|---:|
| Mean miss, UAH/MWh | 1,443 | 1,850 |
| Half of the hours missed by less than | 877 | 1,058 |
| Hours missed by more than 2,000 | 24.1% | 32.0% |
| Hours missed by more than 3,000 | 13.2% | 21.2% |

The benchmark repeats the price of the same hour a day earlier, or a week earlier for Mondays, Saturdays and Sundays. The difference in mean miss is far too large to be chance (Diebold-Mariano test, p < 0.001). The forecast had the smaller mean miss in every one of the 12 months.

![Mean miss of the forecast and of the benchmark, month by month](charts/monthly_misses.png)

## Hours at the price cap

The regulator, NEURC, sets the highest and the lowest price allowed in each hour. In 10.2% of these hours the price cleared exactly at the maximum. The forecast moves to the cap in hours where it judges the cap more likely than not. At the cap its mean miss was 854 UAH/MWh (1,067 for the benchmark); below the cap, 1,510 (1,939).

Of the hours given a chance of the cap of 90% or more, 88% cleared at it; of those given under 10%, 3%.

## How far to trust the ranges

On average the 50% range was 2,093 UAH/MWh wide and the 90% range 5,959. The price fell under the 90% range in 6.7% of the hours and over it in 3.6%. The misses fall mostly under, since no price clears above the maximum cap. The 90% range held 92.6% of the prices that cleared at the cap and 89.3% of the others. Month by month it held between 86.0% (December 2025) and 93.1% (September 2026).

![Share of hours inside the 90% and the 50% range, month by month](charts/monthly_held.png)

## One week, forecast against the price

![The forecast and its ranges against the price, 23 to 29 November 2026](charts/week.png)

From Monday 23 November 2026 to Sunday 29 November 2026, Kyiv time. The dashed line is the maximum price the regulator allowed.

## How it works

Prices come from the ENTSO-E Transparency Platform for Ukraine and its neighbours (Hungary, Poland, Romania, Slovakia), weather forecasts from Open-Meteo for 6 places in Ukraine, the euro rate from the National Bank of Ukraine, and the price caps from the regulator's decisions. Each day the models learn again from the days before it, using only what was known when the auction closed, at 12:00 the day before delivery: the latest prices, weather forecasts made two days ahead, the calendar and the caps.

Two models forecast five points of each hour's price, gradient-boosted trees (LightGBM) and a small neural network (PyTorch), and their average is used: the middle point is the forecast and the others are the ends of the ranges. A separate model gives the chance of the cap. Each day the ranges are widened or narrowed by how far they missed in the 28 days before.

## Limits

- These figures come from a year held back while the models were chosen, so they show how the forecast does on prices it was not tuned to.
- When the market rules change, such as a new price cap, the forecast is weaker until it has seen some weeks under the new rules.
- Outages, grid emergencies and imports can move prices in ways that none of the inputs show in advance.
- The ranges hold over a period, not in every hour: read them as a measure of how uncertain an hour is, not as a guarantee.

Made by `uapf report` from the backtest run 20261223T134328Z-test, on data 874a56cd and code 3c96b20.
