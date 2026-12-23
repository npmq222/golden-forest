# Deep sequence models for direction and volatility (test years 2014-2016)

Verdict. Direction: not suitable at this sample size. No network beats ridge at any holding time, and none has a positive net result that is distinguishable from zero.
Volatility: suitable. All networks beat the linear HAR models clearly; a GRU is the best single model, and a tabular MLP gets about two thirds of the gain.

## Set-up
- Blind panel only. 304,960 decisions, every 30 minutes 02:00-15:30 New York, 9 symbols (4 FX, gold, 3 US indices, DAX). About 64,000 a test year. These overlap and are correlated across symbols.
- Sequence: 96 bars of 15 minutes: own return, realised variance, range, missing flag, returns of EURUSD, USDJPY, XAUUSD, USA500, clock. Sequence models also get returns over 2/5/20 days,
  HAR terms, the usual volatility of the coming clock window (20 days), weekday, and a symbol embedding. Ridge and MLP get the same information as lag blocks (53 columns).
- Targets: `feature_lab.outcomes` z for 60, 240 minutes and 1 day, one network with three heads, per-symbol training mean removed. Volatility: log realised variance of the next 240 minutes over `sig`.
- Walk-forward with a 7-day embargo. The last 15% of the training rows stop the training and choose the ridge penalty; no refit. Training rows: 91,736 / 143,383 / 198,081.
- One configuration each: MLP 2x64 (8k parameters), GRU 48 (14k), TCN 6 blocks (30k), patch transformer d=48, 3 layers, 23 tokens (71k), the same with masked-patch pre-training (1,000 steps).
- Subsampling: an "epoch" is 32,768 random rows, at most 20 epochs, patience 4. Most direction fits stopped after 5-10 epochs, so they saw 1-3 passes of the data.
- Before any test score I reduced batch 512 to 256 and simplified dropout and the TCN for speed. I had seen one ridge fit and one MLP validation curve by then.
- `causal` passes: inputs do not change when later data is removed.

## 1. Direction (3 seeds averaged; score by `feature_lab.score`, 2014-2016)
ic / p / net bp of all trades / net bp of the strongest decile

| model | 60 min | 240 min | 1 day |
|---|---|---|---|
| ridge | .013 / .007 / -1.5 / -1.2 | .017 / .027 / -1.5 / -0.3 | .013 / .18 / -1.0 / +3.3 |
| MLP | .012 / .014 / -1.6 / -1.5 | .023 / .014 / -1.3 / 0.0 | .027 / .027 / -1.3 / +1.7 |
| GRU | .012 / .014 / -1.7 / -1.8 | .017 / .14 / -1.7 / -1.2 | .018 / .068 / -1.7 / +2.1 |
| TCN | .006 / .18 / -1.7 / -1.7 | .008 / .42 / -1.6 / -1.5 | .009 / .17 / -1.9 / +0.9 |
| transformer | .011 / .027 / -1.7 / -1.7 | .016 / .11 / -1.4 / -1.4 | .012 / .095 / -2.0 / -0.8 |
| transformer, pre-trained | .004 / .63 / -1.8 / -1.7 | .004 / .56 / -1.7 / -1.2 | .019 / .054 / -2.0 / +0.3 |
| last-hour reversal | .002 / .24 / -1.8 / -1.7 | -.005 / .80 / -1.7 / -1.8 | -.005 / .79 / -3.0 / -3.0 |
| last-day momentum | .003 / .25 / -1.8 / -1.4 | .008 / .25 / -1.8 / -0.3 | .004 / .42 / -4.2 / +1.5 |

- Error of the decile net (whole weeks redrawn): about 0.3 bp at 60 minutes, 1 bp at 240 minutes, 3-6 bp at 1 day. The positive 1-day numbers are noise-sized.
- The decile cut uses the |prediction| distribution of the whole test year (selection only, not direction).
- ic minus ridge, same weeks: the largest gain is MLP at 1 day, +.0145 with error .0125. Transformer: -.002, -.002, -.001 (errors .007, .013, .016). Averaging a network with ridge
  adds at most .009 (MLP, 1 day, error .006, 1.5 errors; the best of 15 such comparisons).
- Validation loss stayed within 1% of predicting nothing in every fit, and often above it.
- 2014 is weak for every model (ic -.018 to .018); 2015 carries most of the 60- and 240-minute result.
- Seeds disagree: GRU at 60 minutes .000 / .016 / .010, transformer at 1 day .010 / .022 / -.006.
- 18 model-by-holding scores were looked at, besides baselines: single p values of .01-.03 are weak evidence.

## 2. Learnability: a known signal added to the real 60-minute target (train to 2015, test 2016)
Recovery = correlation of the prediction with the planted signal; 1 is perfect. Effective ic = recovery x planted ic.

| planted signal | ic | ridge | MLP | GRU | TCN | transformer | pre-trained |
|---|---|---|---|---|---|---|---|
| linear (fast minus slow mean return) | .02 | .37 | .11 | .22 | | .08 | |
| | .05 | .77 | .57 | .58 | .52 | .30 | .31 |
| | .10 | .91 | .81 | .81 | | .68 | |
| sequence pattern | .02 | .08 | -.01 | .02 | | .03 | |
| | .05 | .13 | .02 | .04 | .04 | .04 | .05 |
| | .10 | .17 | .08 | .09 | .06 | .07 | .08 |
| | .50 | .20 | .26 | .61 | .61 | .47 | .48 |
| smooth interaction | .02 | .25 | .11 | .11 | | .13 | |
| | .05 | .40 | .27 | .21 | | .22 | |
| | .10 | .48 | .42 | .40 | | .35 | |
| | .50 | .51 | .69 | .85 | | .86 | |

- Sequence pattern: the sign of the largest 15-minute bar of the last 8 hours, followed when volatility has risen since, faded when it has fallen.
- Smooth interaction: 4-hour return times change of volatility. I added it after seeing the first pattern fail, to make sure that the failure was not only due to a hard pattern. It is partly linear: ridge can reach a correlation of about .5.
- The networks CAN represent both patterns (ic .50 rows). They cannot find them at realistic strength: with ic .05 a pattern yields an effective ic of about .002 (sequence) or .011 (smooth).
- At ic .02-.10 ridge recovers more than every network, even of the partly non-linear signals. The transformer is the least efficient on linear signals.
- The same signal given as one hand-made feature is recovered fully by construction. That is the argument for feature hunting plus a linear or small model.
- Seeds: 2 for MLP, GRU and transformer on the first two signals; 1 for TCN, the pre-trained transformer and all smooth-interaction runs. One test year.

## 3. Volatility: log realised variance of the next 240 minutes
| model | R2 | 2014 / 2015 / 2016 | squared error against per-symbol HAR | weekly t |
|---|---|---|---|---|
| HAR, pooled | .534 | .49 / .52 / .59 | 7.2% worse | -5.4 |
| HAR per symbol with half-hour dummies | .565 | .52 / .55 / .62 | reference | |
| ridge, all columns, pooled | .544 | .50 / .54 / .60 | not paired | |
| MLP | .593 | .56 / .58 / .64 | 6.5% better | 6.8 |
| GRU | .606 | .58 / .58 / .66 | 9.5% better | 10.0 |
| transformer | .603 | .57 / .59 / .65 | 8.6% better | 8.7 |
| TCN (1 seed) | .600 | .57 / .58 / .65 | not paired | |
| pre-trained transformer (1 seed) | .596 | .56 / .58 / .65 | not paired | |
| GRU + per-symbol HAR, average | .604 | .57 / .59 / .65 | 8.9% better, in 95% of weeks | 17.4 |
| MLP + GRU, average | .608 | .58 / .59 / .66 | 10.0% better | 11.6 |

- The per-symbol HAR was added after I saw the networks win by 13-16% against the pooled HAR; it removes over a third of that lead, not all of it.
- Against the MLP the GRU is 3.2% better (t 3.8) and the transformer 2.3% (t 2.9): the order of the bars adds a little; most of the gain is non-linearity.
- Not tested: gradient-boosted trees on the same columns, VIX or the event calendar as inputs. A volatility forecast does not give direction; its use is position size, stops and filters.

## Why
Direction has an ic near .01-.02; the validation loss then moves by a few parts in ten thousand, less than the noise between epochs, so early stopping and the weights follow noise.
Volatility has R2 above .5, so the same networks and the same rows are enough to learn its shape.

## Limits
- The longest holding time is 1 day: 2-5 days was not tested. There are even fewer independent outcomes there, so I expect it to be harder, but this is not measured.
- One small configuration for each model, CPU, about 4 years of data, 9 symbols. Much more data (many more symbols, or tick data) is a different question. Reinforcement learning was not part of this test.
- US index data before 2015 is incomplete (see the brief).

## Run on 2017-2019
Commands are in the docstring of `deep.py` (panel folder as argument). For direction: ridge, MLP, transformer. For volatility: hars, MLP, GRU. Memory was about 880 MB here (two fits side by
side); I estimate 1.4 GB on the longer panel. `ledger.jsonl` has 115 lines (24 direction, 18 comparisons with ridge, 21 volatility, 52 planted); `direction.jsonl` has seeds and deciles, `runs.jsonl` all fits.
