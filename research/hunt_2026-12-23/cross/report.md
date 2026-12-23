# Hunter "cross": report

Window 2012-2016, New York times, bp for each trade. Ledger: 52 lines = 46 tests + 6 breakdowns of finalists.
`features.py` passes `check_causal`; its scores match the ledger (finalist 5: p 0.044 against 0.040, small change in how missing activity is handled).

## Read this first
Of the 46 tests, 6 have p < 0.05 and 6 have p > 0.95, so the wrong side is as heavy as the right side. The set as a whole does not show skill in choosing signs.
Take the finalists as candidates for the 2017-2019 test. None of them is established.

## Finalists

### 1. fomc_day_drift, hold 2d
- Mechanism: funds adjust slowly to a policy surprise, so the first reaction goes on. Source: Neuhierl and Weber, Monetary Momentum (2018; drift also in the dollar and Treasuries).
- Rule: at 15:55 on scheduled FOMC days, v = return from the statement to 15:55 / sig. 7 dollar pairs, EURJPY, GBPJPY, gold, 3 US indices. Sign: continuation.
- Score: ic +0.182, p 0.016, years +0.328 +0.124 +0.238 +0.108 +0.148, gross 7.7, net 4.8; stronger half 19.1 / 16.0.
- Weak points: 39 meetings only. Per meeting t = 2.2, and 1.2 without the best three. US indices alone do nothing (+0.065, p 0.38). ECB has the opposite sign.
- Holding 5d or measuring only the first hour gives the same sign (three variants in the table), but these are the same meetings, not new evidence.

### 2. yield10_1d_usd_gold, hold 2d (ledger name yield10_1d_usd, h = 2d)
- Mechanism: rate news reaches the dollar and gold with a delay. My own reasoning from the monetary-momentum papers; I found no paper that shows it at 1-2 days.
- Rule: at 08:05, v = last daily change of the 10-year yield / its trailing 60-day size; plus for USDJPY, USDCHF, USDCAD; minus for EURUSD, GBPUSD, AUDUSD, NZDUSD, gold.
- Score: ic +0.045, p 0.056, years +0.035 +0.005 +0.009 +0.071 +0.101, gross 3.7, net 0.3; stronger half 8.1 / 4.6.
- Not a copy of the market's own past day: ic +0.046 before and +0.047 after removing it. Gold carries most of it (+0.100, p 0.004); FX alone p 0.12.
- Weak points: the 2-day hold was the second one tried (1d: p 0.08). Weighting by trailing yield beta removes the effect.

### 3. yield10_20d_equity, hold 5d
- Mechanism: slow capital between bonds and stocks. Source: Pitkajarvi, Suominen, Vaittinen, Cross-asset signals and time series momentum (2020; monthly horizons).
- Rule: at 10:00, v = minus the 20-day change of the 10-year yield / its trailing 120-day size. 7 indices.
- Score: ic +0.077, p 0.040, years +0.098 +0.046 +0.235 +0.092 -0.057, gross 15.0, net 8.4; stronger half 30.0 / 23.4.
- After removing the index's own 20-day return: +0.072 to +0.066.
- Weak points: one slow signal on 7 correlated indices with overlapping holds, so few independent bets. 2014 dominates and 2016 is negative. It may belong to the QE years.

### 4. spx_lead_riskfx_1h, hold 60 min (model input only, loses after costs)
- Mechanism: stock indices lead currencies intraday. Source: Basnarkov et al., Lead-lag Relationships in Foreign Exchange Markets (2019; one-minute data, so an hour is my extension).
- Rule: each hour 11:00-15:00, v = S&P 500 return of the last hour / sig; plus AUDUSD, NZDUSD, USDJPY, EURJPY, GBPJPY; minus USDCAD.
- Score: ic +0.017, p 0.028, years -0.002 +0.014 +0.032 +0.008 +0.028, gross 0.28, net -1.28.

### 5. activity_mom_rev_fx, hold to 15:55 (model input only, loses after costs)
- Mechanism: moves on high activity carry information and go on; moves in quiet markets are liquidity and come back. My own reasoning, no direct source.
- Rule: at 10:00, v = return since midnight / sig x log(panel realised variance since midnight / its 20-day mean). 7 dollar pairs, EURJPY, GBPJPY, gold.
- Score: ic +0.022, p 0.044, years +0.050 -0.011 +0.008 +0.015 +0.061, gross 0.02, net -1.62.

## Breakdowns of finalists
| name | h | ic | p | 2012..2016 | gross / net |
|---|---|---|---|---|---|
| fomc_day_2d_fxgold | 2d | +0.2107 | 0.008 | +0.338 +0.097 +0.280 +0.149 +0.218 | 10.54 / 7.56 |
| fomc_day_2d_us | 2d | +0.0647 | 0.379 | +0.285 +0.212 +0.124 -0.048 -0.285 | -2.19 / -5.14 |
| yield10_2d_fxonly | 2d | +0.0371 | 0.116 | +0.025 -0.011 +0.014 +0.064 +0.088 | 2.32 / -0.9 |
| yield10_2d_gold | 2d | +0.0995 | 0.004 | +0.102 +0.111 -0.030 +0.128 +0.186 | 13.4 / 8.49 |
| yield10_20d_us | 5d | +0.0611 | 0.096 | +0.041 -0.027 +0.242 +0.141 -0.081 | 9.64 / 3.68 |
| yield10_20d_eu_jp | 5d | +0.0902 | 0.024 | +0.161 +0.115 +0.229 +0.059 -0.041 | 19.33 / 12.28 |

## Failed, or replaced by a sibling
| name | h | ic | p | 2012..2016 | gross / net | why |
|---|---|---|---|---|---|---|
| yield2_1d_usd | 1d | +0.0267 | 0.171 | +0.038 +0.013 +0.003 +0.028 +0.051 | 2.54 / 0.04 | same sign every year, weaker than the 10-year yield |
| yield10_1d_usd | 1d | +0.0329 | 0.080 | +0.012 +0.005 +0.038 +0.023 +0.084 | 1.81 / -0.7 | 2-day version is finalist 2 |
| yield2_5d_usd | 5d | +0.0034 | 0.546 | +0.055 -0.022 +0.000 -0.005 -0.001 | -0.78 / -6.57 | nothing at a week |
| yield10_catchup_usd | 1d | +0.0025 | 0.446 | +0.041 +0.018 -0.018 -0.033 +0.011 | 0.82 / -1.68 | the part of the yield move the pair has not made does not get made later |
| yield10_5d_equity | 5d | +0.0549 | 0.112 | +0.039 +0.045 +0.178 +0.102 -0.079 | 9.52 / 2.94 | weaker sibling of finalist 3 |
| vix_chg_equity_rebound | 1d | +0.0153 | 0.275 | -0.072 -0.009 +0.012 +0.091 +0.023 | 2.62 / -0.26 | right sign, too weak, 2012 against |
| vix_chg_fx_deleverage | 1d | -0.0270 | 0.952 | -0.014 -0.027 -0.054 +0.009 -0.050 | -3.0 / -5.55 | wrong sign: risk currencies tend to rebound after a VIX jump |
| putcall_contrarian | 1d | +0.0009 | 0.538 | +0.018 -0.026 -0.034 +0.073 -0.035 | 0.69 / -2.23 | nothing |
| oil_lead_cad_1h | 60 | -0.0017 | 0.566 | -0.023 -0.011 +0.020 +0.003 -0.001 | 0.06 / -1.34 | nothing: CAD absorbs oil at once |
| oil_lead_cad_1d | 1d | -0.0351 | 0.896 | -0.106 -0.064 -0.046 +0.043 -0.016 | 0.13 / -2.11 | wrong sign |
| pca3_resid1d_rev | 1d | -0.0144 | 0.988 | +0.018 -0.017 -0.019 -0.047 +0.015 | 0.18 / -2.26 | wrong sign: one-day deviations go on |
| pca3_resid5d_rev | 1d | -0.0016 | 0.598 | +0.016 -0.001 +0.002 -0.018 +0.007 | 0.03 / -2.41 | nothing |
| xs_rev1d_vix_fx | 1d | -0.0093 | 0.880 | -0.026 -0.012 -0.000 -0.023 +0.015 | 0.77 / -1.69 | no reversal in FX, VIX scaling does not help |
| ts_rev1d_vix_idx | 1d | -0.0089 | 0.610 | -0.023 +0.023 -0.058 -0.012 +0.021 | 2.13 / -1.1 | nothing |
| pca3_resid1h_rev | 60 | +0.0056 | 0.012 | +0.012 +0.001 +0.001 -0.000 +0.019 | 0.04 / -1.57 | p is low but ic 0.006, 0.04 bp; two years carry it |
| pca3_resid4h_rev | 240 | -0.0028 | 0.757 | +0.002 -0.005 -0.011 -0.007 +0.012 | 0.06 / -1.57 | nothing |
| tug_asia_fx | 420 | -0.0010 | 0.785 | +0.010 +0.004 -0.018 -0.007 +0.002 | 0.18 / -3.34 | nothing |
| tug_europe_fx | 360 | +0.0255 | 0.191 | +0.029 +0.011 +0.024 +0.036 +0.022 | 1.05 / -2.06 | 5 of 5 years, but null mean is 0.0095 (constant drift); p 0.19 |
| tug_us_fx | 415 | +0.0135 | 0.203 | +0.014 -0.015 +0.033 -0.005 +0.037 | 0.67 / -2.47 | weak |
| tug_europe_idx | 355 | -0.0457 | 0.996 | -0.046 -0.111 -0.020 +0.010 -0.073 | -1.08 / -3.44 | wrong sign, strongly |
| tug_us_idx | 355 | -0.0034 | 0.506 | +0.019 -0.025 +0.026 +0.006 -0.054 | -1.42 / -3.66 | nothing |
| same_weekday_26w | 1d | +0.0040 | 0.414 | +0.019 +0.033 -0.022 -0.003 -0.005 | 0.15 / -3.6 | nothing beyond the drift in the null |
| cot_change_reversal | 5d | +0.0056 | 0.474 | -0.076 +0.021 +0.032 +0.009 +0.039 | -1.3 / -7.67 | nothing |
| yield10_beta_1d | 1d | +0.0060 | 0.434 | +0.026 -0.064 +0.021 +0.028 +0.015 | 0.79 / -1.67 | weighting by the trailing yield beta destroys finalist 2 (a warning for it) |
| yield10_beta_close | close | -0.0080 | 0.725 | -0.010 -0.043 +0.004 +0.000 +0.008 | -0.68 / -2.31 | same, to 15:55 |
| event_1h_drift_us_1d | 1d | +0.0223 | 0.303 | +0.131 +0.027 -0.006 -0.139 +0.100 | -0.95 / -3.67 | FOMC, NFP and CPI pooled: sign flips by year |
| fomc_1h_drift_5d | 5d | +0.1342 | 0.080 | +0.189 +0.050 +0.225 +0.036 +0.177 | 9.89 / 3.92 | variant of finalist 1 |
| ecb_1h_drift_2d | 2d | -0.1244 | 0.948 | -0.013 -0.126 -0.142 +0.011 -0.473 | -3.49 / -7.52 | wrong sign (a warning for finalist 1) |
| news_cont_nonews_rev_fx | 1d | -0.0018 | 0.574 | +0.004 +0.009 +0.010 -0.019 -0.014 | 0.53 / -2.08 | nothing |
| news_cont_nonews_rev_idx | 1d | -0.0360 | 0.900 | -0.015 -0.078 -0.003 -0.119 +0.042 | -0.03 / -3.01 | wrong sign |
| fomc_cycle_even_weeks | 1d | +0.0254 | 0.287 | +0.030 -0.074 +0.001 +0.057 +0.079 | 2.87 / -0.12 | weak; published on a sample that contains these years |
| spx_catchup_fx_asia | 480 | -0.0392 | 0.996 | -0.092 -0.052 -0.059 -0.029 +0.003 | -0.36 / -2.08 | wrong sign, strongly: the FX move of the US session goes on in Asia |
| late_spx_inventory_fx | 180 | -0.0081 | 0.661 | -0.006 +0.014 +0.015 +0.007 -0.063 | -0.12 / -1.68 | nothing |
| late_spx_inventory_idx | 120 | -0.0132 | 0.677 | +0.018 +0.002 +0.088 +0.000 -0.098 | -0.3 / -3.23 | nothing; few night quotes |
| friday_squaring_fx | close | -0.0062 | 0.614 | -0.093 +0.109 -0.007 +0.065 -0.098 | 0.11 / -1.58 | nothing |
| friday_squaring_idx | close | -0.1418 | 0.992 | +0.006 +0.010 -0.090 -0.191 -0.297 | -7.07 / -9.24 | wrong sign, strongly: the move of the week goes on into the Friday close (2014-2016) |
| usdjpy_spx_break | 1d | -0.0233 | 0.797 | +0.015 +0.026 -0.112 +0.057 -0.090 | -0.64 / -2.49 | wrong sign |
| fomc_day_drift_5d | 5d | +0.1133 | 0.104 | +0.200 +0.087 +0.217 +0.048 +0.037 | 8.0 / 2.04 | variant of finalist 1 |
| fomc_1h_drift_5d_fxgold | 5d | +0.1993 | 0.012 | +0.188 +0.133 +0.258 +0.157 +0.259 | 23.24 / 17.28 | variant of finalist 1, same 39 meetings |
| breakeven_1d_gold | 1d | +0.0149 | 0.327 | -0.021 -0.032 +0.077 +0.143 -0.086 | -0.81 / -12.47 | nothing |
| index_peer_rev_1d | 1d | -0.0113 | 0.972 | +0.015 -0.037 -0.003 -0.022 -0.003 | 1.09 / -1.86 | wrong sign |

## Seen with the opposite sign: not claimed
Three failures were strong the other way: index week-to-date move goes on into the Friday close; European index session mean reverses the next day; the FX move of the US session, relative to
the S&P, goes on in Asia. By the sign rule these count as failures. Anyone who wants them needs a mechanism first and other data than 2012-2016.

## Limits
Papers were read as search summaries and abstracts, not in full. Boyarchenko et al. (Overnight Drift), Nagel (Evaporating Liquidity), Kang et al. (Tale of Two Premiums), Cieslak et al. (FOMC Cycle)
and Lou et al. (Tug of War) motivated the failed tests above. BoJ drift and volatility spill-over between regions were not tested.
