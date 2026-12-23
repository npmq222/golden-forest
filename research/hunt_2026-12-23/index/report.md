# Hunter "index": report (window 2012-2016, 44 ledger lines)

Of the 44 lines, 6 are repeats (01a twice through a script slip; 5 finalist re-scores, of which vix_stretch and putcall_extreme are new pools of all 7 indices).
About 20 distinct ideas and control tests. Signs were fixed before scoring. `features.py` passes `check_causal`.
Literature was read through search summaries and abstracts, not full papers.

## Finalists, ranked
All are long-biased "buy fear" or calendar rules, all use mids at 15:55 or 09:55 New York.

1. **fear_dip** (5d, from 15:55; S&P, Nasdaq, Dow, DAX, FTSE, EuroStoxx)
   - Mechanism: liquidity providers demand more pay for absorbing selling when VIX is high. Nagel, Evaporating Liquidity, 2012; Drechsler-Moreira-Savov on volatility risk of liquidity provision.
   - Rule: v = max(-3-day log return / (sig*sqrt 3), 0) * max(VIX / 250-day median VIX - 1, 0). VIX is the previous close. Sign +.
   - ic 0.297, p 0.004 (null mean 0.037), years .55 .33 .35 .33 .23, gross/net 58/52 bp, strong half 101/94, n 1262, 319 days.
   - The same fall without VIX: ic 0.154, p 0.012. US only 0.322, EU only 0.268 (2012 negative, few rows), Japan only 0.163 (p 0.19).
2. **vix_stretch** (5d, from 09:55 next morning; all 7 indices)
   - Mechanism: a VIX jump over its own 10-day mean marks forced hedging that unwinds. Practitioner rule (Connors style); I found no rigorous test of it. A small 2015 practitioner study (Luby) of VIX spikes agrees for 1-5 days.
   - Rule: v = max(ln(VIX / 10-day mean) - 0.05, 0). Sign +.
   - ic 0.252, p 0.004 (null mean 0.044), years .30 .24 .19 .28 .30, gross/net 63/56 bp, strong 89/82, n 1979. US only 0.300, p 0.008.
3. **putcall_extreme** (5d, from 09:55 next morning; all 7 indices)
   - Mechanism: contrarian to retail option demand. Practitioner idea; no rigorous source found.
   - Rule: z of the CBOE equity put/call over 60 days, used only if |z| > 1. Sign + (many puts: buy; many calls: sell).
   - ic 0.123, p 0.024, years .06 .11 .17 .13 .13, gross/net 28/21 bp, strong 25/19, n 2650. The strong half is no better, so size carries no extra information.
4. **turnaround_tuesday** (1d, from Monday 15:55; S&P, Nasdaq, Dow, DAX)
   - Mechanism: Monday selling after weekend news is absorbed by Tuesday. Practitioner studies (Schaeffer's 2021, QuantifiedStrategies).
   - Rule: Mondays only, v = max(-1-day return / sig, 0). Sign +.
   - ic 0.167, p 0.048, years -.26 .26 .30 .07 .25, gross/net 10/8 bp, strong 20/18, n 388. Control, same rule on the other weekdays: ic -0.031, p 0.90.
5. **preholiday** (1d, from 15:55 two sessions before a US holiday to 15:55 on the eve; S&P, Nasdaq, Dow)
   - Mechanism: short covering and low selling before market closures. StockCharts pre-holiday study; CXO Advisory reports that parts of it have faded.
   - Rule: v = 1. Exits on half days (13:00 close) have no quote and drop out. Sign +.
   - ic 0.296, p 0.056, years .52 .29 .60 .34 .03, gross/net 13/11 bp, n 102. Up to 45 entry days, many without an exit quote.

## Cautions
- The first three are one bet to a large degree. Correlation of the S&P inputs: fear_dip-vix_stretch 0.72, vix_stretch-putcall 0.37, fear_dip-putcall 0.27.
- Few independent events. Five calendar weeks give this share of the total score: fear_dip 62% (115 active weeks, 68% positive), vix_stretch US 55% (129, 69%), putcall US 45% (205, 52%).
  The best weeks are Oct and Dec 2014, Aug 2015, Feb and Nov 2016: sharp falls that recovered at once. There was no lasting bear market in the sample.
- Always long for 5 days earns 18/12 bp, so part of the bp figures is drift; ic minus null mean is the fairer number.
- Best p possible with the shift test is 0.004. With about 40 looks, one or two lines at p < 0.05 are expected by luck: 4 and 5 could be those.
- 2012 and part of 2013 have thin or zero-spread quotes, so net figures there are too good.

## Everything that failed
| line | idea | h | ic | p | why dropped |
|---|---|---|---|---|---|
| 01a | rest-of-day return, VIX above median, from 14:55 (hedging / LETF flow; Baltussen et al. 2021) | close | 0.063 | 0.08 | right sign 2012-15, -.07 in 2016; net 0.2 bp; best of the intraday ideas |
| 01b | same from 15:25 | close | 0.006 | 0.47 | 2016 -.17 |
| 02 | fade last-hour pressure | 1d | 0.044 | 0.20 | 2 of 5 years positive |
| 03a | noise-area breakout US (Zarattini et al.) | close | -0.008 | 0.55 | no effect |
| 03b | same, Europe | 120 | -0.006 | 0.55 | no effect |
| 03c | same, US, high VIX | close | 0.007 | 0.45 | no effect |
| 04b | fear_dip held one day | 1d | 0.060 | 0.19 | payoff comes on days 2-5 |
| 04c | 3-day fall without VIX | 5d | 0.154 | 0.012 | works, but VIX version is stronger |
| 05a | vix_stretch held one day | 1d | 0.074 | 0.15 | weak |
| 05c | vix_stretch to the same close | close | 0.014 | 0.43 | nothing intraday |
| 07a | Nasdaq against S&P residual at noon, fade | close | 0.001 | 0.51 | nothing |
| 07b | Dow against S&P residual at noon, fade | close | 0.011 | 0.008 | 0.5 bp gross, net -0.9; mostly 2012; possible input, not a trade |
| 07c | Nasdaq against S&P, 5-day residual, fade | 5d | -0.005 | 0.62 | nothing |
| 08 | fade European gap beyond the US-implied one | 120 | -0.053 | 0.96 | opposite sign in every year |
| 09 | DAX against EuroStoxx, fade | 120 | -0.003 | 0.75 | nothing |
| 10 | Nikkei residual to USDJPY and S&P, fade | close | 0.012 | 0.38 | signs alternate; 5 bp spread |
| 11a | fill of a gap inside yesterday's range, US | close | -0.066 | 0.98 | opposite sign: gaps continued |
| 11b | follow a gap outside the range, US | close | 0.046 | 0.14 | 4 of 5 years, mean net negative |
| 11c | gap fill, Europe | 240 | 0.006 | 0.43 | nothing |
| 12 | same half-hour, trailing 20 days (Heston et al. 2010) | 30 | -0.012 | 0.91 | nothing |
| 15 | breadth of 6 indices at 11:00, follow | close | 0.006 | 0.47 | signs alternate |
| 16 | AUDJPY lead, index catches up | 60 | -0.000 | 0.45 | nothing |
| 17 | weekday mean of trailing 26 weeks | 1d | -0.044 | 0.98 | opposite sign |
| 18 | 10-year yield lead over the index | 5d | 0.013 | 0.34 | signs alternate |
| 19 | VXN/VIX extreme, long Nasdaq short S&P | 5d | -0.006 | 0.66 | nothing |
| 20 | bounce at the European open after late US selling | 60 | -0.054 | 0.92 | wrong sign in 2015-16 |

Benchmarks and controls: 00 always long 5d (ic 0.052, p 0.79), 13b other weekdays (above), splits 04d, 04e, 04f, 05b, 05d, 06, 06b (US-only putcall 0.137, p 0.020; Europe and Japan 0.112, p 0.036).
Opposite signs in 08, 11a and 17 were not turned into new features.
