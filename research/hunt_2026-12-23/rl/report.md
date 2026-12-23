# Is reinforcement learning suitable here? FX, gold, indices, within the day and the week

Script: `rl.py PANEL [--daily DIR] --job day|week|bandit|exits [--data real|placebo|fast|slow]`; `rl.py PANEL --job table` prints every table below from `ledger.jsonl`
(1,478 lines: every seed and test part that was scored; the 26 lines with ic 0.5 are single-seed sanity runs). Data: blind panel up to 2016 only.

**Answer: not for direction. On real data no RL method earns money after costs, and none is reliably better than its supervised twin. With a planted signal of realistic size
(ic 0.05 on the day's return) nothing trained on 26 inputs and 3 years recovers it, RL or supervised. RL-type methods add something only where the rule is about WHEN to trade,
not WHAT will happen: costs, holding, exits. There the useful part is dynamic programming on known costs, not sampled exploration.**

## 1. Literature: what made it work there
| source | setting | conditions |
|---|---|---|
| Moody and Saffell 2001 (abstract and secondary sources only; the full text was not reachable) | direct recurrent RL, differential Sharpe | report direct RL better than Q-learning; costs inside the reward |
| Borrageiro et al. 2021 | direct RL, 36 FX pairs, daily, 2010-2021 | IR 0.52 against 0.40 for plain momentum; one run, no seeds; says that Gold 2003 found mixed results by currency and linear better than neural |
| Deng et al. 2016/2017 (abstract only) | deep direct RL, stock and commodity futures | no result figures could be checked |
| Zhang, Zohren, Roberts 2020 | DQN, PG, A2C on 50 futures, DAILY, 2011-2019 | portfolio Sharpe 1.29 / 0.75 / 1.05 against 0.44 for the sign of past return; FX only 0.26-0.55; no seeds and no supervised twin reported |
| Lim, Zohren, Roberts 2019 | direct Sharpe optimisation, 88 futures, daily, 1990-2015 | LSTM 2.80 against 0.67 with a squared-error loss before costs, but linear 1.09 against 1.04; the advantage is gone at about 2-3 bp of cost without a turnover penalty |
| critiques: Gort et al. 2022, Henderson et al. 2018, a 2023 paper on RL for trade execution | | false positives from choosing among backtests; large effects of the seed; overfitting when there are few independent contexts |

Common conditions: many markets (36-88), daily steps or slower, long samples, volatility scaling, a strong known effect (trend), costs small against the holding time.
Here: 6 correlated markets, 2-4 years of training, 30-minute steps, one round trip costs 0.01-0.035 daily sigmas while a 30-minute move is about 0.14.

## 2. Set-up (one configuration for each method, fixed before scoring)
- Position in [-1, 1] times one daily volatility. day: decision every 30 minutes from 18:00 (indices 03:00) to 15:30, flat at 16:00 New York rather than 17:00, to avoid the
  rollover spread. week: every 4 hours, Sunday 20:00 to Friday 16:00, 0.6 bp a night. Fill at the quote one minute later, half the real spread plus commission on every change.
  Bid = ask in 2012-2013 is replaced by 1.5 / 1.0 / 0.8 bp (S&P / Dow / DAX), used as a floor in every year.
- 26 inputs: 8 past returns, move since 17:00, 2 range positions, 2 volatility ratios, VIX level and change, S&P and EURUSD last hour, clock, weekday, symbol; plus cost and time left.
  Checked causal: cutting the later rows changes nothing.
- A direct: backpropagation through net PnL minus 0.05 x variance, previous position as state, linear or 32-unit net. B: double DQN, PPO, and FQI (fitted Q that scores all three
  actions at each step, since our orders do not move the price, and uses the exact cost). H: ridge forecast, then a small direct-RL trading rule. Twins: ridge or MLP forecast
  over 4 hours and to the end, entry only when the forecast exceeds the round trip.
- Walk-forward by year, one week of embargo, 5 seeds. Sharpe over 2014-2016 has a standard error of about 0.58 from the sample alone, more than any seed spread.

## 3. Real data, net Sharpe 2014-2016 (mean of 5 seeds, sd between seeds)
| method | day net | gross | turnover/day | placebo net | US indices 2015-16 | week net | gross | placebo net |
|---|---|---|---|---|---|---|---|---|
| A direct linear | -0.98 (0.04) | -0.04 | 0.4 | -1.10 (0.31) | -0.62 | +0.02 (0.08) | +0.65 | -0.42 (0.40) |
| A direct MLP | -1.04 (0.14) | +0.31 | 0.9 | -1.32 (0.32) | -0.80 | +0.02 (0.09) | +0.72 | -0.35 (0.44) |
| B DQN | -2.63 (0.25) | -0.39 | 5.9 | -1.26 (0.13) | -1.32 | -0.43 (0.08) | +0.13 | -0.39 (0.26) |
| B PPO | -0.05 (0.53) | +0.26 | 0.2 | -0.42 (0.54) | -0.02 | -0.23 (0.36) | +0.55 | -0.74 (0.46) |
| B FQI | -0.27 (0.34) | +0.29 | 1.1 | -0.28 (0.39) | +0.36 | -0.38 (0.21) | +0.33 | -0.40 (0.56) |
| H ridge, then direct | -2.22 (0.37) | +0.32 | 0.0 | -2.00 (0.58) | -0.99 | -0.92 (0.09) | -0.35 | -0.70 (0.20) |
| twin: ridge + band | -0.67 (0) | +0.41 | 3.0 | -1.23 (0.38) | -0.70 | -0.64 (0) | -0.18 | -0.52 (0.22) |
| twin: MLP + band | -0.94 (0.09) | +0.33 | 3.6 | -1.27 (0.29) | -0.94 | -0.39 (0.18) | +0.22 | -0.52 (0.53) |

- The placebo spread also contains a new shuffle for each seed, so it is wider than the seed spread on real data.
- PPO looks best only because it hardly trades (mean position 0.04); its seeds run from -0.53 to +0.80. H holds almost nothing (PnL -0.1 daily sigmas a year): its Sharpe is
  the cost of tiny trades, not a large loss. DQN overtrades.
- RL minus twin, week-block bootstrap, 90% interval: day A MLP -0.10 [-0.69, 0.45], PPO +0.89 [-0.02, 1.89], FQI +0.67 [-0.11, 1.52], DQN -1.68 [-2.58, -0.68], H -1.55
  [-2.45, -0.73]; week A linear +0.66 [-0.05, 1.53], A MLP +0.41 [-0.10, 0.97]. No interval is clearly above zero. Where RL looks better it trades less or smaller.
- Weekly A: +0.8 / +0.5 in 2015 but -0.7 / -0.6 in 2016.

C, bandit (08:00 to 16:00, momentum, reversal or flat; context = size of the move, volatility ratios, VIX, symbol): Thompson sampling -0.42 (0.76), ridge twin -0.68, placebo
-0.47 (0.80) and -0.29 (0.57). Nothing. (Mean of yearly Sharpes.)

D, exits (entries 03:00 and 10:00 in the direction of the last 24 hours, limit 6 hours), net per trade in 0.001 daily sigmas, about 0.07 bp each:
| rule | real | hold 6 h | same holding times dealt at random | t against hold | gain over random, real / placebo | net Sharpe |
|---|---|---|---|---|---|---|
| policy gradient (exact) | -4.7 | -16.4 | -18.9 | 1.1 | +14.2 / +4.4 (2.8) | -0.42 (0.07) |
| fitted Q | -6.8 | -16.4 | -17.0 | 1.3 | +10.2 / +3.8 (1.2) | -0.51 (0.15) |
| twin: MLP forecast of the rest | -5.6 | -16.4 | -19.6 | 1.0 | +14.0 / +1.2 (2.1) | -0.50 (0.10) |
| twin: ridge | -10.8 | -16.4 | -18.9 | 0.5 | +8.1 / +2.9 (2.7) | -1.00 |
| stop loss at half a sigma | -16.8 | -16.4 | -17.5 | -0.05 | +0.7 / -0.5 (3.5) | -1.22 |

Learned exits beat holding in all three years, by a little under 1 bp a trade, but t is near 1, the placebo gains 6-8 against holding as well, and the trades still lose. The gain over random
exits is larger than in the placebo: the only hint of real content in this study, and the MLP twin has it too. A plain stop loss adds nothing.

## 4. Learnability: planted signal, train 2011-11 to 2014, test 2015-2016, expected net PnL as a share of the optimum (dynamic programming with the model known)
Base returns are shuffled weeks with a random sign. slow: one value a day, ic on the day's return (what a good daily feature looks like). fast: half-life 4 hours, ic on the
30-minute return (far stronger: the optimum has Sharpe 2.2 / 7.0 / 15). Brackets: sd over 5 seeds, each with a new signal. Negative = loses money although a signal exists.
| method | slow 0.02 | slow 0.05 | slow 0.10 | fast 0.02 | fast 0.05 | fast 0.10 |
|---|---|---|---|---|---|---|
| attainable net Sharpe | 0.4 | 1.0 | 2.2 | 2.2 | 7.0 | 15.4 |
| A direct linear | <-100% | -11% (12) | 36% (9) | -9% (4) | 67% (2) | 80% (1) |
| A direct MLP | <-100% | -32% (22) | 39% (16) | 2% (10) | 75% (3) | 90% (1) |
| B DQN | <-100% | -70% (23) | 46% (9) | 30% (11) | 82% (2) | 92% (1) |
| B PPO | -5% (5) | -1% (1) | -1% (1) | 0% (0) | 35% (33) | 90% (2) |
| B FQI | <-100% | 7% (20) | 47% (8) | **60% (5)** | **86% (2)** | **96% (1)** |
| H ridge, then direct | -27% (22) | -5% (5) | 7% (15) | 0% (3) | 82% (3) | 94% (1) |
| twin ridge + band | <-100% | -36% (34) | **58% (15)** | 36% (10) | 83% (3) | 94% (1) |
| twin MLP + band | <-100% | -50% (35) | 52% (13) | 28% (15) | 79% (4) | 92% (1) |
| told the column: ridge | <-100% | 60% (49) | 93% (8) | 71% (11) | 90% (2) | 95% (0) |
| told the column: FQI | -15% (16) | 31% (14) | 57% (4) | 79% (3) | 90% (2) | 97% (0) |
| told the column: direct MLP | -44% (39) | 16% (12) | 60% (9) | 15% (19) | 85% (1) | 94% (1) |
| told the column: PPO | 0% (0) | 0% (0) | -1% (32) | 13% (19) | 81% (21) | 97% (1) |

- Sanity: at ic 0.5 every day method recovers 86-100%, so the failures above are lack of information, not broken code.
- Four times the sample (about 12.5 years, 3 seeds), slow 0.05: ridge 38% (13), MLP 19% (21), FQI 18% (24), direct MLP 7% (9), PPO 0%, DQN -20% (36).
- Week, slow signal (ic on the week's return): at 0.05 every method is negative; at 0.10 DQN 28% (18), the others between -24% and +8%.
- Bandit: ic 0.05 Thompson 3% (12), ridge rule 63% (19); ic 0.10 69% and 91%. Learning only from the arm that was played wastes data that a backtest gives for free.
- Exits: fast 0.02 / 0.05 / 0.10 policy gradient 63 / 85 / 94%, fitted Q 45 / 72 / 84%, ridge 57 / 75 / 83%; slow 0.05 / 0.10 policy gradient 35 / 61%, ridge 41 / 58%.

## 5. Where RL fits
- Direction from raw features: no. PPO and DQN need a signal several times stronger than ours. Fewer, tested inputs help more than any change of learner.
- Regime switching by bandit: no, use the ridge rule. A bandit is for live choices whose alternatives cannot be observed.
- Sizing: no gain shown. A direct reward is at best equal to a forecast plus a cost band.
- When to trade, given a forecast that lasts for hours: yes, as fitted Q or dynamic programming with exact costs. Weak fast signal: 60% against 36%, with half the turnover.
- Exits: worth one more test, only on entries that already have an edge. Policy gradient is slightly better than forecasts when a fast signal exists; on real data unproven.
- Execution (limit or market order, slicing): the best case in the literature, NOT measured here: it needs order-book or tick data and our own fills.

## 6. Limits
One configuration for each method and small networks; no LSTM or transformer. PPO may be under-trained (8 passes); more passes were not tried, to avoid tuning. No Asian hours for
indices, no 16:00-18:00 trading. Planted signals are linear, which favours ridge. Test years are only three. During the run a bug was fixed (a PPO minibatch of one sample gave
NaN and stopped the job; minibatches under 64 are now skipped, and the PPO rows from before were kept), and the weekly optimum was recomputed because it ignored the night cost.
