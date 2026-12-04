# Nonogram solver — make.fun "Build the best nonogram solver, 2 December 2026"

One program, `main.ts` (Node 22+, no dependencies, no network), that answers
all 10 instances of a set in one run. Reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt`,
writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`#` filled, `.` empty).

Method (all original code, written for this bounty):
1. Exact line solving — forward/backward DP over block placements — propagated
   to a fixed point over rows and columns.
2. Single-cell probing at the root (capped deterministic work, repeated passes
   until no movement): try each unknown cell both ways; a value that
   contradicts is ruled out, cells both trials agree on are kept.
3. Depth-first search with propagation at every node, branching on a random
   unknown cell from a seeded PRNG, under deterministic node budgets with
   restarts. Any grid satisfying every clue counts.
4. Unsolved instances get the best partial grid (unknowns as `.`): a valid
   answer worth 0 points, so the run still completes for every instance.

Deterministic: every decision is driven by fixed work/node budgets and seeded
PRNGs — no wall-clock, no unseeded randomness, no network — so two runs on
the same input write identical bytes.

Local test (practice set, official scorer):
  MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
  MAKEFUN_OUTPUT_DIR=out MAKEFUN_REFERENCE_DIR=<kit>/practice/reference \
    MAKEFUN_SCORES_DIR=scores node <kit>/program/scorer/score.ts

Practice result: 6/10 solved (i001–i006), score 600,000 of 1,000,000, in ~4 s
— the house baseline (line-guess 1.0.0) scores 200,000 (2/10) on the same set.
The four 60–70 puzzles stay unsolved: propagation stalls with ~4,000 unknowns
and plain DFS thrashes there; a coordinate-descent local search was tried and
measured but crawls (energy ~900, only ~70 points per 20 sweeps), so it is
kept in the file as documented-but-unused rather than risking the 60 s wall.
