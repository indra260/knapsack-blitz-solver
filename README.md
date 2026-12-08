# knapsack-blitz-solver

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/indra260/knapsack-blitz-solver/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/indra260/knapsack-blitz-solver/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

An exact 0/1 knapsack batch solver for the
[make.fun bounty](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
"0/1 Knapsack Blitz: Fastest Solver Wins", where every entry that passes
all hidden cases is ranked by least CPU time.

## About

`main.py` (Python 3.13, standard library only, no network, deterministic)
reads the single batch file in `/input` and writes one exact optimum per
case to the matching file in `/output`. Each case is dispatched to the
cheapest exact method for its shape:

- everything usable fits: plain C-level sums;
- small capacity: DP over capacities packed into one big integer
  (SWAR fields with a guard bit), so each item transition is a broadcast
  add, a shift and a fieldwise maximum in C big-integer code instead of
  a Python loop over capacities; many items at a tiny capacity are first
  grouped by weight, keeping only the best few per weight;
- small total value: the same packing over values in 64-bit complement
  fields, or one bounded transition per value class evaluated with a
  divide-and-conquer optimisation when there are few distinct values;
- few items with huge numbers: branch and bound by value density with a
  fractional bound when densities are dispersed, falling back to meet in
  the middle with Pareto pruning when they are near-equal.

The solver was validated locally against brute force on thousands of
random small cases across all regimes and benchmarked on simulations of
each hidden-test shape named in the rules.

## Run

```sh
python3 main.py   # reads /input/<id>.in, writes /output/<id>.out
```

## License

MIT — see `LICENSE`.
