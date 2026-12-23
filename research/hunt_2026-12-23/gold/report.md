# Hunter "gold": XAUUSD, XAGUSD second

54 ledger lines: 49 configurations scored in the search, 4 repeats of the finalists through features.py, 1 placebo. Window 2012-2016. p is one-sided.
17 of the 50 distinct configurations have p < 0.05 (2.5 expected by chance), but they are variants of about 7 ideas, so the finalists are partly selected.
Signs were fixed before scoring. Sources: only abstracts and search summaries were read, no full papers. Those marked (m) are cited from memory and were not looked up.
features.py passes check_causal. "By day" figures below are checks on the same configurations, not new ones.

## Finalists, ranked

### 1. gold_friday_haven_vix (XAUUSD, to 15:55 the same day)
- Mechanism: before a weekend nobody can trade, hedges are bought and shorts closed; more when fear is high.
- Source: weekend-return literature (Blose; Blose and Gondhalekar, Weekend gold returns in bull and bear markets, 2013). It documents weekend returns, not this rule; the rule is mine.
- Rule: Friday 10:00 New York, v = last published VIX close. Always long; VIX sets the size.
- Score: n 247, ic 0.154, p 0.028, years 0.137 0.048 0.376 0.238 0.031, gross 9.3 bp, net 6.1, stronger half 14.8 / 11.6.
- For: t of the mean 2.4; Monday to Thursday at the same clock gives ic -0.014; entries at 08:00 and 12:00 also work (p 0.016, 0.008).
- Against: 2016 mean is -0.2 bp; without the best 5 Fridays the mean falls to 4.4 bp gross; silver is weaker (ic 0.019, p 0.052).
  Plain "long on Friday" has ic 0.127. p tests only the VIX part, because the null keeps the weekday. Correlation of VIX with the result inside Fridays: 0.15.

### 2. silver_residual_revert_60m (XAGUSD, 60 min) - input only, not tradable
- Mechanism: silver is the thinner market; its move that gold does not explain is order-flow pressure and is taken back.
- Source: gold-silver spread study on 15-minute data in which silver does most of the adjustment (search summary, informahealthcare 10.1080/096031000331644).
- Rule: hourly except 16:00-18:00; v = -(r60 silver - beta r60 gold) / expected 60-minute sd; beta from the previous 480 hourly samples.
- Score: n 25855, ic 0.026, p 0.004, years 0.038 0.051 -0.007 0.027 0.027, gross 0.92 bp, net -17.6.
- Check: with the signal one bar old, ic 0.020, p 0.004, so it is not only the bounce of one quote. The spread is about 18 bp.

### 3. gold_noise_band_active (XAUUSD, to 15:55) - weak
- Mechanism: a day that has left its usual range on high activity is driven by large orders worked through the day.
- Source: noise-area breakout, Zarattini et al. 2024 (m, equities); intraday predictability in gold and silver ETFs stronger on volatile days (Xu, Bouri, Saeed, Wen).
- Rule: hourly 03:00-14:00; move since 17:00 over its 20-day mean absolute size at this clock, minus 1, floored at 0, signed; zero unless the day's realised variance is above its 20-day norm.
- Score: n 3043, ic 0.103, p 0.012, years 0.077 0.239 0.111 0.087 -0.039, gross 1.34 bp, net -1.85, stronger half 6.2 / 3.0.
- Warning: rows of one day overlap. Summed by day, t is 1.7 weighted by v and 0.4 with equal size; without the best 5 of 584 days nothing is left.
  Averaged by day, trades LOSE 10 bp (days with few signals lose, days with 9-12 signals gain 23 bp a trade; the count is known only afterwards).
  The first signal of the day earns -2.5 bp. Only the top fifth of |v| pays (+19.8 bp); the other four lose. The active-day filter was my second version.
- Silver does not confirm the version without the filter (ic 0.019, p 0.27).

### 4. gold_fomc_reaction_drift (XAUUSD, 1d) - 39 events only
- Mechanism: a policy surprise is worked into positions over more than one session.
- Source: general underreaction and post-announcement drift argument (m); no gold-specific source found.
- Rule: 105 minutes after a scheduled FOMC statement, v = move from 5 minutes before the statement, in sig.
- Score: n 39, ic 0.279, p 0.044, years 0.177 0.516 0.278 0.423 -0.014, gross 25.4 bp, net 21.4.
- Silver: ic 0.266, p 0.040, 4 of 5 years (the same events, so not independent). Holding 2d: ic 0.280, p 0.036.
- Warning: three events give 64% of the v-weighted result; without the best 5 the mean is -15 bp; t of the plain mean is 1.0.

## Not handed in

| Idea (XAUUSD unless noted) | hold | ic | p | why not |
|---|---|---|---|---|
| Residual to EURUSD, USDJPY, AUDUSD, USDCHF reverts, 60m | 60 | 0.010 | 0.036 | 0.17 bp, 3 of 5 years, carried by 2014-2015 |
| same, 240m | 240 | 0.001 | 0.41 | only 2015 |
| USD-neutral gold move continues, 1d | 1d | 0.042 | 0.11 | positive in 5 of 5 years, but not significant; net -2.4 |
| Silver residual reverts, 240m (XAG) | 240 | 0.016 | 0.048 | weaker form of finalist 2 |
| Silver residual reverts, 1d (XAG) | 1d | -0.012 | 0.70 | nothing |
| Asia (Shanghai open) buys against the western move | 300 | -0.036 | 0.92 | wrong sign in 4 of 5 years |
| same, dips only | 300 | 0.034 | 0.72 | no timing value |
| Same half-hour, 40 days | 30 | 0.013 | 0.33 | 0.1 bp |
| Same 4-hour block, 60 days | 240 | 0.051 | 0.16 | not significant; net -2.2 |
| Same weekday and 4-hour block, 52 weeks | 240 | 0.009 | 0.98 | nothing |
| US equity fall in the last hour, long gold | close | -0.137 | 1.00 | strongly the WRONG sign, see below |
| US equity fall on the day, long gold | 1d | -0.002 | 0.39 | nothing |
| European equity fall over 2h, long gold | 240 | 0.072 | 0.032 | 3 of 5 years |
| Noise band without the activity filter | close | 0.081 | 0.008 | parent of finalist 3; net -1.9 |
| same, XAG | close | 0.019 | 0.27 | no confirmation |
| same, once at 10:00 | close | 0.113 | 0.004 | gross -1.35 bp: ic comes from a few large days |
| same, once at 10:00 | 1d | 0.032 | 0.29 | nothing |
| same, both metals agree | close | 0.083 | 0.012 | 3 of 5 years |
| European leg 02:00-08:00 continues | close | 0.073 | 0.012 | 3 of 5 years; +4.5 gross, stronger half negative net |
| same, XAG | close | 0.036 | 0.10 | 3 of 5 years |
| 15-minute shock without news reverts | 60 / 240 | 0.010 / 0.026 | 0.37 / 0.23 | not significant |
| 15-minute shock after news continues | 60 / 240 | -0.009 / -0.096 | 0.52 / 0.82 | n about 100 |
| Narrow Asian range, London break continues | 240 | 0.045 | 0.11 | 4 of 5 years, not significant; gross -0.3 |
| Crossing a 10 USD level continues | 60 | -0.017 | 0.87 | wrong sign |
| Approach to a 50 USD level turns back | 240 | 0.018 | 0.36 | nothing |
| Friday to Monday, VIX | 1d | 0.002 | 0.18 | the gain is on Friday itself |
| Friday squares the week's move | close | 0.008 | 0.51 | nothing |
| Realised skewness, 5 days (Amaya et al. 2015 (m)) | 5d | -0.065 | 0.93 | wrong sign |
| Signed variation, 1 day | 1d | 0.008 | 0.42 | nothing |
| 95-minute macro reaction continues (NFP, CPI, retail, PPI, GDP, PCE) | close / 1d | 0.043 / -0.004 | 0.22 / 0.53 | nothing |
| Gold catches up in London with the USD move of Asian hours | 300 | 0.007 | 0.42 | nothing |
| Gap to the move implied by 10-year yield and USD | 1d | -0.010 | 0.58 | nothing |
| COMEX option expiry, pull to the 25 USD strike | 240 | 0.267 | 0.024 | n 54, 3 of 5 years; other days ic 0.023, p 0.21; expiry date by rule, not checked against the exchange calendar |
| Day before a US holiday | close | 0.059 | 0.53 | n 41 |

## A lead I did not claim
After an S&P 500 fall of more than one expected sd in the last hour (US session, 11:00-15:00), gold FELL to the close: ic -0.137 against my sign, negative in 4 of 5 years,
3.2 bp a trade (about the cost). I had fixed the safe-haven sign, so this counts as evidence against that idea. Cash raising in stress would explain it, but only after the fact.
If wanted, the opposite sign should be registered as a new hypothesis and judged only on 2017-2019.

## Probability that it holds in 2017-2019 (my judgement: same sign, at least half the ic)
Friday VIX 35%; silver residual 65% (as an input, never as a trade); noise band 25%; FOMC drift 30%.
