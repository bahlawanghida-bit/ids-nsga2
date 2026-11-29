# GA design choices and their justification

Answers to the lecturer's nine points. All facts below were checked against `src/problem.py` and the operator
objects pymoo 0.6.2 actually builds (printed on 2026-11-26), not just the pymoo documentation.

Status key: **Done** = in the code and results. Points 6, 8 and 9 were answered with post-hoc runs on 2026-11-26
(`src/sensitivity.py`, validation set only, 3 seeds per setting, all numbers in `notes/log.md`).

---

## 1. Encoding · Done

**Type: mixed.** One chromosome holds several kinds of decision variables (46 genes):

| Genes | Type | Decoded meaning |
|---|---|---|
| `f0` … `f41` | binary | 1 = the detector uses this original UNSW-NB15 feature, 0 = it ignores it. One gene switches the feature's whole one-hot group (e.g. `proto` = 133 columns). |
| `max_depth` | integer, 2–30 | how deep the decision tree may grow |
| `min_leaf` | integer, 1–50 | fewest training rows allowed in a leaf (`min_samples_leaf`) |
| `criterion` | categorical {gini, entropy} | the split-quality measure |
| `normal_weight` | integer, 1–50 | class weight of normal traffic, `class_weight={0: w, 1: 1}`; a higher weight makes false alarms costlier |

Method A and the single-objective GA use only the 42 binary genes (default tree settings).

**Why this design**

- **Binary for features** because the decision is truly yes/no. It is the standard wrapper encoding for feature selection.
- **One gene per original feature, not per one-hot column.** With 194 genes the search could keep half of `proto`'s
  columns, which is meaningless and does not save the cost of measuring that feature. Grouping also shrinks the
  search space from 2¹⁹⁴ to 2⁴².
- **Native integers, not binary-coded integers.** Coding `max_depth` in bits creates Hamming cliffs (15 → 16 is
  01111 → 10000, five flips for one step) and invalid codes outside 2–30. Integer genes stay inside their bounds and
  a small mutation is a small change in the tree.
- **A categorical gene for `criterion`**, because gini and entropy have no order; coding it as 0/1 and doing
  arithmetic on it would be meaningless.
- **One chromosome for features + settings** is the point of the study (method C, "joint"). The alternative, two
  separate searches, is exactly method B, and C beat it on all 10 seeds.
- **`normal_weight` was added after a probe** (slide 15): weight alone lowered validation FPR from 9.34 % but never
  reached 1 %, so it must be searched together with the features and settings.

## 2. Fitness function · Done

**Three objectives, all minimized** (pymoo minimizes everything):

| Objective | Formula | Why |
|---|---|---|
| f₁ error | **1 − F1** on the validation set | F1 balances precision and recall; accuracy would be misleading because classes are unbalanced (68 % attacks) |
| f₂ size | number of feature genes = 1 | fewer features = less to measure per flow |
| f₃ time | ms per connection to predict the validation set (fastest of 3 repeats) | lightweight, edge-friendly detector |

**Max → min conversion: the C − f form, with C = 1.** F1 is to be maximized, so we minimize 1 − F1 (the error).
- Not 1/f: undefined at F1 = 0 (a detect-nothing tree) and it distorts the scale, so equal F1 gains count unequally.
- Not −f: would also work, but 1 − F1 keeps the objective in [0, 1] as a readable "error" and gives a
  natural worst point for the hypervolume reference.

**Why multi-objective instead of one weighted fitness?** The goals conflict, and fixed weights hide the trade-off.
The single-objective GA baseline uses exactly such a weighted fitness,
`0.6·(1 − F1) + 0.2·(features / 42) + 0.2·(time / time_all_features)`, so the difference is measured, not assumed.

**Constraints: no penalty. Infeasible solutions are allowed but always lose (constraint-domination, Deb's
feasibility rules).**
- g₁: FPR − 0.01 ≤ 0 (FPR ≤ 1 % on validation)
- g₂: 1 − (number of features) ≤ 0 (at least one feature; an empty chromosome gets the worst objective values)

Comparison rules: feasible beats infeasible; two infeasible → smaller violation wins; two feasible → normal
rank and crowding. **Why not a penalty?** A penalty needs a weight, and a wrong weight either lets 5 %-FPR detectors
win or makes all early candidates look equally bad. **Why not keep every solution feasible?** There is no repair
operator that guarantees FPR ≤ 1 % without retraining, and early on almost no candidate is feasible (default tree:
9.3 %), so the search needs infeasible solutions to learn the direction of the boundary.
In the GA baseline the same rule applies: survival sorts by constraint violation first, then fitness.

## 3. Selection · Done (slide 17 corrected)

> ⚠ **Slide 17 says "Tournament selection". That is not what ran.** Passing `MixedVariableMating(...)` replaces
> NSGA-II's default mating, and its default parent selection is **`RandomSelection`**. The NSGA-II binary
> crowded tournament was never used. Fixed on 2026-11-26: slide 17 now says "Random parents, crossover,
> mutation" and the notes for slides 13 and 17 explain it. The report, README and code walkthrough never claimed tournament.

**What actually ran**
- **Parent selection: uniform random**, no roulette wheel, no tournament. Every survivor has the same chance to be a parent.
- **Selection pressure comes from survival** (environmental selection): parents + children are ranked by
  non-dominated front, then by crowding distance, and only the best 50 survive (see point 5).

**How to justify it honestly**
- It is pymoo's default for mixed-variable problems, which our chromosome needs; it was not a tuned choice.
- With (μ + λ) rank-and-crowding survival, every parent is already one of the best 50 of 100 candidates, so
  selection pressure is still strong; random mating mainly adds diversity.
- Fitness-proportionate (roulette) selection would not fit anyway: with three objectives there is no single
  fitness value to make proportional, and with a scalar fitness it is sensitive to scaling.
- **Evidence (point 8):** switching to binary tournament changed the final hypervolume by only −0.005
  (1.101 ± 0.021 vs 1.106 ± 0.017, 3 seeds), well inside the seed-to-seed spread. Random selection did not hurt.

## 4. Crossover · Done

**Neither single- nor multi-point: uniform crossover**, applied per gene type, with probability 0.9 per parent pair:

| Genes | Operator |
|---|---|
| 42 feature bits | **uniform crossover (UX)**: each gene comes from parent 1 or parent 2 with probability 0.5 |
| `criterion` | uniform crossover |
| 3 integer genes | **SBX** (simulated binary crossover), η = 15, then rounded to integers inside the bounds |

**Why uniform rather than single-point?** Single-point crossover assumes neighbouring genes belong together
(linkage). Our feature order is arbitrary (the column order of the CSV), so `sbytes` next to `dbytes` means
nothing, and single-point would keep the first and last genes apart far more often than others (positional
bias). Uniform crossover treats every feature independently, so any combination of features can be built.
SBX for the integers produces children near the parents, like a single-point cut does for bits, which suits
ordered values such as depth.

**How the crossover "points" are chosen: randomly**, independently for every gene (a fresh 50/50 coin per gene),
not deliberately. *(Slide 13 shows single-point crossover only to explain the idea; say so if asked.)*

## 5. Insertion (replacement) · Done

**Partial replacement with elitism, a (μ + λ) scheme.** Each generation:
1. 50 parents produce 50 children (duplicates of existing solutions are removed and re-generated).
2. Parents and children are merged into 100.
3. The best 50 by front rank, then crowding distance, survive.

So no full (generational) replacement and no explicit cloning step: the best solutions are kept because they
compete with the children, which is elitism. **Why:** elitism guarantees the best front never gets worse
(Deb et al. 2002 showed it speeds convergence), and duplicate elimination means no evaluation of the
5,000 budget is wasted on a copy.

## 6. Mutation · Done (post-hoc runs)

**What the main runs used (pymoo defaults):**

| Genes | Operator | Rate |
|---|---|---|
| 42 feature bits | bit-flip | each bit flips with probability **1/42 ≈ 0.024** (about one flip per child) |
| 3 integer genes | polynomial mutation, η = 20, rounded | each gene with probability 1/3 |
| `criterion` | random reset | re-drawn with probability 0.5 |

**Why 1/L:** the classic recommendation for bit strings (one expected flip per child): enough to keep exploring,
small enough not to destroy good parents.

**Rates tried:** 0.001, 1/42 ≈ 0.024, 0.1, 0.3 per bit, on the single-objective GA (one fitness number, so
"local optimum" is well defined) and on method C. Figure `figures/sens_mutation_GA.png`.

| GA, bit-flip rate | Final best fitness (lower = better) | What happens |
|---|---|---|
| 0.001 (too small) | 0.0934 ± 0.0054 | all 50 chromosomes become **identical** by generation 30–50: average = best, the search is **stuck** |
| **1/42 (default)** | **0.0879 ± 0.0020** | converges later (gen 47–74) and ends best; found the best value of any run, 0.0866 |
| 0.1 | 0.0944 ± 0.0046 | never converges, still improving slowly at gen 100 |
| 0.3 (too big) | 0.1499 ± 0.0028 | every child is nearly random: like random search, far worse |

**How to present the lecturer's demo honestly:** the tiny rate makes the population collapse early into copies of
one chromosome and stop improving (stuck in a local optimum); the moderate rate keeps diversity longer and reaches
a better optimum, the best found in any run. We cannot prove it is the *global* optimum (2⁴² feature subsets
cannot all be tried). The tiny rate was worse on 2 of 3 seeds; on seed 2 it was lucky (0.0875 vs 0.0901).

**On method C** the picture differs: p_bit 0.001 was slightly *better* (HV 1.145 vs 1.106), 0.1 and 0.3 much worse
(0.935, 0.649). C still mutates its 4 setting genes and removes duplicates, so it does not get stuck as easily;
too much mutation is the real danger.

## 7. Stopping criterion · Done

**Fixed number of generations: 100** (population 50 → exactly 5,000 evaluations per run).

**Why:** the study compares methods, so every method must get **the same budget**. A convergence rule
(|avg_t − avg_{t−1}| < ε, best ≈ average, low spread) would stop each method at a different time, and the comparison
would mix "better search" with "longer search". In a multi-objective search, "best ≈ average" is also the wrong
signal: crowding distance keeps the population spread on purpose.
**Evidence that 100 was enough:** C's mean hypervolume rose 0.164 → 0.551 → 1.035 → 1.123 (gen 1, 10, 50, 100),
and gained only 1.06 → 1.12 over the last 2,000 evaluations.
**If a convergence rule had been used** (post-hoc check): |HV_t − HV_{t−1}| < 0.01 for 10 generations in a row would
have stopped at generations 45–55; ε = 0.005 at 50–87; ε = 0.001 never within 100. Doubling to 200 generations
added +0.055 hypervolume (1.162 vs 1.106): small but real, a possible future-work note.

## 8. Sensitivity analysis · Done (post-hoc runs)

One parameter changed at a time from method C's main setting, 3 seeds each, final hypervolume on validation
(same normalization as the main study). Figure `figures/sens_oat_C.png`; table `results/sensitivity_table.csv`.
No outside baseline is needed: the GA is compared against itself, as the lecturer suggested.

| Parameter | Setting | Hypervolume | vs main setting |
|---|---|---|---|
| **main setting** | random selection, p_bit 1/42, p_cx 0.9, (μ+λ), pop 50, 100 gen | **1.106 ± 0.017** | — |
| selection | binary tournament | 1.101 ± 0.021 | −0.005 (no difference) |
| crossover probability | 0.5 / 1.0 | 1.099 / 1.116 | −0.008 / +0.009 (no difference) |
| mutation rate | 0.001 / 0.1 / 0.3 | 1.145 / 0.935 / 0.649 | +0.039 / −0.172 / −0.457 |
| insertion | full replacement, **no elitism** | 0.188 ± 0.069 | **−0.919 (collapse)** |
| population (same budget) | 20 × 250 / 100 × 50 | 1.034 / 1.080 | −0.073 / −0.026 |
| generations | 50 / 200 | 1.053 / 1.162 | −0.053 / +0.055 |

**Reading:** elitism is essential; mutation rate is the most sensitive parameter (too high destroys good solutions);
selection method and crossover probability barely matter; population 50 is a good middle. More generations help a
little. **None of this changes the main result:** A, B, C and the GA all used the same operators.
*Robustness:* the laptop switched from battery to charger during the first runs; all runs were redone on charger
power, and a hypervolume without the time axis ranks the 12 settings the same way (Spearman ρ = 0.97).

## 9. Performance graphs (average and best per generation) · Done (post-hoc runs)

- **Single-objective GA** (`figures/sens_perf_GA.png`): best and average fitness per generation. The average
  follows the best down and meets it around generation 50–75: the population has converged.
- **Method C** (`figures/sens_perf_C.png`): best F1 rises 0.76 → 0.80 and the hypervolume rises steadily. The
  *average* F1 falls (0.71 → 0.52). That is expected in a multi-objective search, not a fault: the third panel shows
  the average detector shrinking from 21 to 5.6 features, because the population spreads along the whole front,
  including small, fast, less accurate detectors.

All of these are post hoc, exploratory (3 seeds, no significance tests), validation set only, and labelled so in the
log and report.
