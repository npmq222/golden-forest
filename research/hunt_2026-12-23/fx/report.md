# Hunter "fx": 15 minutes to 5 days (blind panel, 2012-2016)

Ledger: 50 lines. `features.py` passes `check_causal`. No finalist survives a strict correction for 50 looks; treat them as candidates with a mechanism.
Note on `p`: for a rule with a constant sign and a fixed clock (1 and 2) shifting weeks gives the same trades, so `p` says nothing; the t of the daily outcomes is given instead.

## Finalists, ranked
### 1. tokyo_postfix_usdjpy, h = 300
- Rule: 01:00 UTC (10:00 Tokyo, 5 minutes after the 09:55 fix) short USDJPY, every day, for 5 hours.
- Mechanism: importers and banks buy dollars into the fix; dealers' prices go back afterwards. Krohn, Mueller, Whelan, "Foreign Exchange Fixings and Returns Around the Clock" (2021): dollar up before each main fix, down after.
- ic 0.076, t 2.74, years .100 .080 .026 .154 .047, gross 2.18, net 1.16 bp, n 1301.
- Against it: looked at after A3 (yen weak over the whole Tokyo day, sign of Breedon and Ranaldo) came out negative. The two papers predict opposite signs here, so the sign is not fully independent of the data.
- Overlaps the Gotobi effect already known: on non-Gotobi days ic 0.053, gross 1.45, net 0.44, still 5 of 5 years.
- Support: the dollar against six other currencies in the same hours: ic 0.059, 5 of 5 years, gross 1.08, net -0.59 (spreads too wide).
### 2. london_postfix_eurusd, h = "close"
- Rule: 11:00 New York (16:00 London, except in the weeks when the clocks differ) long EURUSD to 15:55, every day.
- Mechanism: same paper, plus Breedon and Ranaldo, "Intraday patterns in FX returns and order flow" (2013): currencies weaken in home hours and recover outside them.
- ic 0.076, t 2.74, years .122 .081 -.051 .066 .148, gross 2.05, net 1.23 bp, n 1298.
- Against it: EURUSD was taken after the three-pair version (A2: ic 0.060, 4 of 5 years, gross 1.66, net 0.40). It starts at the WMR fix, so it is close to the fixing reversal already tested, with a longer hold.
- Constant sign: useless to a once-a-day model as a value. A5 (sized by the dollar's rise 02:00-11:00) carries information but conditioning adds little: ic 0.067 against 0.046 for shifted weeks, p 0.19.
### 3. weekend_gap_fade, h = "1d"
- Rule: Sunday 19:00 New York, all nine pairs. gap = log move since Friday 16:00 / sig. If |gap| is above its trailing mean (EWMA, 26 weeks), v = -gap. Exit Monday 19:00.
- Mechanism: overreaction in a thin market. Dao, McGroarty, Urquhart (2016), weekend overreaction in spot FX.
- ic 0.195, p 0.004, years .513 .192 -.086 .051 .173, gross 7.26, net 4.78 bp, n 724 on 206 weekends.
- Against it: a few weekends carry it. Without 2012: ic 0.087, p 0.13, net -1.09. t with weekends as the unit: 2.0; without the 5 best weekends 0.6.
- Version with all gaps (H1): ic 0.116, p 0.004, 3 of 5 years, net 0.49. The project already has an opening-gap input.
### 4. news_shock_follow, h = "1d"
- Rule: half-hour clock points outside 15:00-19:00 New York. Z = 30-minute return over its trailing volatility at that clock (EWMA, 40 days). If |Z| > 3 and a scheduled release (all but crude stocks and jobless claims) fell in those 30 minutes, v = Z.
- Mechanism: slow repricing after information; order flow follows for hours (Evans and Lyons line of work).
- ic 0.123, p 0.036, years .156 .111 .052 .135 .194, gross 3.75, net 1.21 bp, n 600 at 202 times.
- Thresholds: 2 sigma ic 0.068 (p 0.08), 4 sigma ic 0.148 (p 0.06), both 5 of 5 years. Four cheap pairs only: ic 0.096, p 0.13, net 0.33.
- Against it: without the threshold there is little (G4 p 0.31, G5 p 0.27, G6 p 0.11). t with event times as the unit: 1.3; without the 5 best events -0.5.
### 5. halfhour_reversal, h = 60 (model input only, not tradable)
- Rule: every hour 20:00-14:00 New York, v = -clip(Z, -2, 2), all nine pairs. Mechanism: payment for liquidity provision after small moves.
- ic 0.0134, p 0.004, years .026 .008 .008 .023 .002, gross 0.19, net -1.29 bp, n 221,320.
- Fading away by 2016 and probably already covered by the existing EMA-distance and RSI inputs. The cap was chosen after G1 showed that big moves do not revert.

## Failed
| idea (ledger names) | result | why dropped |
|---|---|---|
| Europe weak in its own hours, 02-10 (A1) | ic .041, 4/5 years, net 0.19 | cost eats it |
| Yen weak in Tokyo hours (A3) | ic -.033 | wrong sign |
| Same-clock periodicity, 1h and 4h (B1-B3) | ic .010-.012, p .29-.85, gross 0.1-0.2 | no better than shifted weeks |
| Weekday x session seasonality (B4) | ic .015, p .82 | same |
| Residual to the dollar factor, 30m to 1d (C, 4 lines) | ic .006, -.001, 0, -.012; best p .052 | only 30m in 2012-2013 |
| Day so far to last hour (F1); first to last London half hour (F2) | ic -.006, -.015 | no intraday momentum in majors |
| London session fades in NY afternoon (F3) | ic .024, p .06, net -0.55 | 3/5 years |
| Asian move fades in London (F4) | ic -.004 | nothing |
| Equity-implied minus actual, 30m (D1) | ic .019, p .005, 4/4 years, gross 0.24 | the pair's own reversal gives the same (D5: ic .020) |
| Equity move x beta (D2); US-session gap, 1d (D3) | ic -.004, -.016 | equities do not lead at 30m or 1d |
| Gold-implied minus actual (D4) | ic .014, p .004, gross 0.20 | same as own reversal (R: ic .013) |
| Big-figure cross, follow, 1h and 4h (E1, E2) | ic .001, -.016 | nothing |
| Big move without news, fade 4h (G1) | ic -.053 | wrong sign |
| Big move without news, follow 1d (G8) | ic .036, p .028, 3/5 years, net 0.36 | tried after G1 failed; not a prior idea |
| Big news move, follow 4h (G2) | ic .116, p .10, 3/5 years | unstable |
| Weekend gap 4d (H2); Friday to Monday 03:00 move (H4) | ic .030 p .18; ic .075 p .004, net 0.62 | weaker forms of finalist 3 |
| Friday unwind of the week's move (I1) | ic .014, p .28 | nothing |
| Asian range break, weight on narrow ranges (J) | ic -.010 | nothing |
| Variance-ratio conditioned 1h move (K) | ic -.005 | nothing |
| 10y yield change to USDJPY next day (L1); gap version (L2) | ic .029 p .18; ic -.005 | too weak |
| Risk-off US day, yen keeps rising (M) | ic -.064 | wrong sign |
| Broad dollar day continues (N) | ic -.020 | wrong sign |

Limits: EMA/RSI overlap of finalist 5 was judged, not measured. Event, weekend and pair outcomes are correlated, so n overstates the evidence for 3 and 4.
