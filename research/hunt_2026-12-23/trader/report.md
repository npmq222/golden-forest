# Hunter "trader": day and swing trading methods, 2012-2016

56 ledger lines, 18 ideas. Nine symbols pooled (EURUSD USDJPY GBPUSD AUDUSD XAUUSD, S&P, Nasdaq, Dow, DAX). Signs fixed from the mechanism before scoring; none was flipped.
Three finalists. **None survives a correction for 56 looks** (best p = 0.008; Bonferroni would need about 0.001). About 3 lines with p < 0.05 are expected by luck alone.
Finalists 1 and 2 are one theme (rejection at a multi-day extreme), so count them as about 1.5 findings. `check_causal` passes.
"Day" = 17:00-17:00 New York; a real day has at least 60 five-minute bars. Bars are mids.

## 1. wick_reject_20d, hold 1d
- Mechanism: stops beyond a well-watched extreme are filled, then the price is pushed back; the unfinished move shows as a long wick. Source: candle and "rejection" practice; Osler 2003 and 2005 for
  stop clusters; Connors & Raschke, Street Smarts (1995), for 20-day extremes. I read abstracts and summaries, not the full texts.
- Rule: if the finished day made a low under the lows of the 20 days before, v = +lower wick / sig; if it made a high over the 20 highs, v = -upper wick / sig (both can add). Wick = from the body
  (first and last mid of the day) to the extreme. Decided at 03:00 New York the next day, US indices at 09:50.
- Pooled: n 2896, ic +0.067, p 0.008, years .063 .056 .031 .147 .043; gross 2.1, net -0.4 bp; larger half gross 5.3, net +2.7.
- By class: FX +0.023 (p .19, net -1.4); gold +0.120 (p .020, net -0.7, n 286, nearly all from 2015-16); index +0.113 (p .008, net +0.8, larger half +8.1; 2016 is -0.010).
- Neighbours: 5-day extreme +0.039 (p .020), 10-day +0.041 (p .016), 5-day held 2 days +0.032 (p .064). Control with the side only, no wick size: +0.021 (p .12), so the wick size carries the information.
- The 20-day version was chosen after the 5-day one worked, so its ic is flattered; 0.04 is a fairer figure.

## 2. failed_break_5d, hold 1d
- Mechanism: "Turtle Soup" (Connors & Raschke 1995): a break of a known extreme that finds no followers traps breakout traders. Published evidence is anecdotal.
- Rule: the price trades beyond the high (low) of the last 5 finished days, and within 60 minutes a 5-minute mid is back inside, after an excursion of at least 0.03 sig. Fade: v = -1 at a high, +1 at a low.
  First break per side and day.
- Pooled: n 2926, ic +0.049, p 0.028, years .058 .059 .070 .039 .030; gross 4.5, net +1.9 bp.
- By class: FX +0.050 (p .080, net +1.4); gold -0.043 (p .78, net -5.9, negative in 4 of 5 years); index +0.077 (p .044, net +4.4).
- Longs +0.075 (p .008) but 2015 .022 and 2016 -.008; shorts +0.022 (p .20).
- Neighbours: 120-minute window +0.054 (p .016), 0.1 sig excursion +0.045 (p .096), 20-day extreme +0.043 (p .064), held 2 days +0.040 (p .068), held 4 hours +0.007 (p .43).
  Previous day's extreme held 4 hours +0.027 (p .060; five positive years).
- **Control: fading every break of the 5-day extreme one hour later, failed or not, gives +0.042 (p .024, net +1.1).** Most of the effect is plain reversal beyond a 5-day extreme; the failure adds little.
  The model already has distances to highs and lows, so the extra information may be small. I did not measure it against those inputs.

## 3. efficiency_switch_4h, hold 240 minutes (feature only, not tradable)
- Mechanism: follow in an efficient market, fade in a choppy one (Kaufman's efficiency ratio).
- Rule: v = (|24-hour move| / sum of |30-minute moves| - 0.115) x last 4-hour return / sig, at 03, 06, 09, 12, 15 New York.
- 0.115 was meant to be the random-walk value; that is really 0.144. I found the slip after scoring and did not retune, so the feature follows slightly more than intended.
- Pooled: n 35888, ic +0.016, p 0.012, years .013 .014 -.002 .037 .016; gross -0.03, net -1.9 bp: no money in it by itself.
- By class: FX +0.005 (p .28); gold +0.053 (p .004, five positive years, net -3.3); index +0.015 (p .17). The variance-ratio version is weaker: pooled +0.007 (p .18), index +0.031 (p .044, 2 bad years).

## Data warning on the index results
Index spreads are missing in 2012, so index net figures are too good there. 2015-16 alone: wick +0.076 (p .17, net +1.8), failed break +0.044 (p .23, net +2.3). Right sign, not significant.

## What failed (pooled unless stated)
| idea | rule | ic | p | why it is out |
|---|---|---|---|---|
| Session VWAP (variance-weighted), follow | hourly, 60 min | +.002 | .33 | nothing; US indices alone -.008 |
| Noise area, follow (Zarattini, Aziz, Barbon 2024) | first exit from the 14-day band, to close | +.005 | .36 | US -.004, FX -.008 |
| Opening range 30 min, narrow, follow (Crabel 1990) | London; 09:30 for US; to close | -.011 | .77 | negative 4 of 5 years |
| Accepted break of previous day (2 hours outside), follow | 1d | -.025 | .95 | wrong sign, agrees with finding 2 |
| NR7 then break, follow | 1d | +.003 | .50 | unstable by year |
| Value area 80% rule | to close | -.015 | .71 | nothing |
| Floor pivots R2/S2, fade | 120 min | -.032 | .96 | wrong sign |
| 5-day trend with 4-hour pullback | 1d | -.022 | .88 | wrong sign |
| Round numbers, follow the cross (Osler) | 60 min | -.001 | .56 | FX alone +.005, p .47 |
| Directional change overshoot (Glattfelder et al. 2011) | 0.5 sig, 240 min | -.011 | .95 | wrong sign |
| Three pushes with shrinking steps, fade | 240 min | -.029 | .96 | wrong sign |
| Monday range break, follow | 1d | -.010 | .65 | nothing |
| Close within the day's range, fade (Pagonidis 2013), indices | 15:45, 1d | +.018 | .18 | 2 negative years; US alone +.030, p .12 |
| Cubic trend law (Safari & Schmidhuber 2025) | 24 hours, 1d | -.033 | 1.00 | wrong sign in all 5 years: one-day moves did not behave as the law says |
| Stalled London move, fade | 09:00, 240 min | -.047 | .87 | wrong sign, n 649 |
| Failed break of 5-day extreme, 4 hours | 240 min | +.007 | .43 | the reversal needs a day |

Not tested from the starting list: Hurst exponent (the variance ratio stands in for it), inside days (coded, never scored), New York opening range for FX, equal-time VWAP weights, swing-structure filter.
Pattern across the table: breakout following failed on nearly every definition, while fading multi-day extremes worked.
Contamination note: web searches returned a few statements about later years (for example that fading weak closes in equity ETFs still worked after 2013). No rule or choice was based on them.
