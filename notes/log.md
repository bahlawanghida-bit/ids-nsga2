# Research log: ids-nsga2

Write one entry per day, at the end of each work session. The report is written from this file,
so copy numbers from the screen, never from memory.

Template (copy for each day):

## YYYY-MM-DD · Day N
Did:        
Numbers:    
Decisions:  
Problems:   
Next:       

---

## 2026-11-08 · Day 1
Did:        created project folder (data/raw, src, results, figures, report, notes); created .venv; installed packages; saved requirements.txt; added .gitignore; ran src/check_pymoo.py; downloaded UNSW-NB15 train/test CSVs
Numbers:    Python 3.13.13 · pymoo 0.6.2 · scikit-learn 1.9.1 · Optuna 5.0.0 · pandas 3.1.1
            ZDT1 check (NSGA-II, pop 50, 100 gen, seed 1): 50 non-dominated points
            train shape (175341, 45), attack share 68.1% · test shape (82332, 45), attack share 55.1%
            (official CSVs from research.unsw.edu.au, in data/raw; test set now locked until Day 9)
Decisions:  
Problems:   
Next:       

---

## 2026-11-09 · Day 2
Did:        2.1 loaded train/test from data/raw, inspected columns, class balance, attack_cat (src/explore.py)
            2.2 ran the five health checks (src/health_checks.py)
            fixed paths (scripts now build them from __file__); added .vscode/settings.json so VS Code uses .venv
Numbers:    train 175,341 rows (68.1% attack) · test 82,332 (55.1%) · Worms only 130 rows
            categorical values: proto 133 / service 13 / state 9 (train)
            id-only tree F1 = 0.967 -> id leaks the label
            attack_cat fully determines label -> label leak
            74,072 duplicate rows on 42 features + label (42.2% of train)
            229 groups of identical rows with conflicting labels
            state ACC, CLO appear only in test (proto, service: none)
Decisions:  drop id and attack_cat (leaks)
            Decision 1 (duplicates): pending, step 2.3
Problems:   relative path data/... failed when run from src/ -> Path(__file__)-based paths
            VS Code ran global Python 3.13 (no scikit-learn) instead of .venv -> settings.json + run from (.venv) terminal
Next:       2.3 decide on duplicates, then 2.4 encode/split/scale

---

## 2026-11-23 · Day 2 (continued)
Did:        2.3 Decision 1 (duplicates); 2.4 encode, split, scale, sample; 2.5 saved data/prepared.pkl (src/prepare.py)
            2.6 normal_weight probe on validation (src/probe_weight.py); Decision 2
            removed paper PDFs from git history, added papers/ to .gitignore; public GitHub repo ids-nsga2 created
Numbers:    after removing duplicates: 101,269 training rows, attack share 0.488
            194 columns after one-hot (proto 133 / service 13 / state 9 + 39 numeric); 42 gene groups, every column in exactly one
            X_tr 81,015 · X_val 20,254 · X_fit 20,000 · X_test 82,332 (194 columns each)
            attack share y_tr 0.4876 · y_val 0.4876 · y_fit 0.4876 -> stratification worked
            scaled range X_tr [0, 1] · X_val max 1.18 · X_test max 1.93 -> scaler fit on X_tr only
            5 test rows have state ACC/CLO (unseen in train) -> all-zero state columns
            prepared.pkl 318 MB (not in git)
            default tree, all features, validation: F1 0.8969 · FPR 0.0934 · recall 0.8928 (969 false alarms of 10,378 normal)
            probe (max_depth 12, min_leaf 10), normal weight w:
              w=1  FPR 0.1177  F1 0.9084 | w=5  FPR 0.0286  F1 0.8377
              w=20 FPR 0.0121  F1 0.7919 | w=50 FPR 0.0109  F1 0.7771
Decisions:  Decision 1: removed 74,072 exact duplicates from the training file BEFORE splitting, so validation
            measures rows the tree has not memorized; official test file left unchanged.
            229 conflicting groups remain (one row per label is kept) -> mention as unavoidable errors in the report
            Decision 2: add normal_weight gene (class weight of normal traffic, 1-50) to methods B and C, because
            FPR <= 1% is out of reach with default settings (9.3%) and with the weight alone (best 1.09% at w=50);
            method A unchanged (features only, default tree, no FPR limit)
            paper PDFs kept out of the public repo (copyright)
Problems:   git filter-branch also deleted papers/ from disk -> restored from backup (hashes checked)
            GitHub connection unreliable -> repo create and push needed retries
            git push run from AI-Research instead of ids-nsga2 -> "not a git repository"; run git inside ids-nsga2
Next:       send Dr. May the two-sentence update; Day 3 step 3.1: write score() in src/scoring.py

---

## 2026-11-24 · Days 3–6 (implementation, before the main runs)
Did:        3.1 score() in src/scoring.py (X arrays loaded as float32: trees cast to float32 anyway, results identical)
            3.2 filter baselines (src/baselines.py) -> results/baselines_val.csv, figures/baselines_f1_vs_k.png
            4.1–4.4, 5, 6.1–6.4 IDSProblem, FrontLog, run_nsga2, GA baseline, method B (src/problem.py), runner (src/experiments.py)
            correctness tests (src/sanity_checks.py) and a dry run with tiny budgets: all passed
Numbers:    score() on all 42 features, default tree (validation): F1 0.8969 · FPR 0.0934 (= Day 2)
            one evaluation ~0.20 s on this laptop -> one 5,000-evaluation run ~17 min
            baselines (validation): best chi2 F1 0.8951 (k=25, FPR 0.0928) · best MI F1 0.8978 (k=30, FPR 0.0889)
            no baseline meets FPR <= 1% (lowest 0.0889)
            Test 1: IDSProblem, all genes on, tune=False: F1 0.896857 = baseline exactly
            Test 2: no features -> F [1, 0, 1e6], G [1, 1] (violated)
            tiny C run (pop 10, 3 gen): feasible front, settings inside their ranges, lowest FPR 0.0078
            dry run: every method used exactly its budget (30 = 10 x 3)
Decisions:  B's Optuna step gets the FPR limit as a constraint (trial.set_constraint), so the sequential competitor
            is not handicapped against C; the deck's code tuned without it. Scoring is still the same IDSProblem.
            budget fixed at 5,000 evaluations for every method, whatever the convergence plot shows (equal budgets)
            machine: AMD Ryzen 5 5600H (6 cores / 12 threads), 15.3 GB RAM, Windows 11 Home; 4 runs in parallel
Problems:   Optuna 5.0 deprecates constraints_func -> trial.set_constraint
            same seed can give a slightly different front: time is an objective and timing is noisy (limitation)

### Analysis rules, fixed BEFORE any main result exists
Feasible run:  at least one final solution with validation FPR <= 1%.
Hypervolume:   B and C final fronts in (1 - F1, features, ms); ONE min-max normalization over all B and C fronts
               together; reference point 1.1 on each axis; an empty front has hypervolume 0.
Test (RQ1):    Mann-Whitney U, one-sided (C > B), alpha 0.05; effect size A12 = U / (10 x 10). One test, no Holm.
RQ2:           C's hypervolume per generation (same normalization), mean +- 1 std over 10 runs; B's final mean
               hypervolume as a line; first generation where C's mean reaches it (x 50 = evaluations).
Selection:     per run, from the validation front only: the knee (solutions with F1 >= 0.5, each objective scaled
               to 0-1 over that front, smallest distance to the ideal corner) and the best-F1 solution.
               A: its own knee and best-F1 · GA: its single best · chi2 and MI: best k by validation F1 · all-features tree.
Test set:      each chosen detector is refit on X_tr, y_tr and evaluated ONCE on X_test; time = median of 10
               predictions of the whole test set, one process, per connection.
Figures:       Figure 1 uses, for B and C, the run whose hypervolume is closest to that method's median.

---

## 2026-11-24 · Days 7–9 (runs, analysis, test set)
Did:        7   40 runs (A, B, C, GA x seeds 1-10), 4 processes in parallel, 00:10-00:57 (47 min wall, 186 min of runs)
            8   src/analysis.py -> results/table2_hypervolume.csv, analysis.json, rq3_settings_spearman.csv,
                feature_frequency_front_C.csv, figures/fig1_fronts.png, fig2_convergence.png, fig3_settings_front_C.png
            9   src/final_eval.py, run ONCE -> results/table1_test.csv, test_eval_runs.csv, val_test_gap.csv
Numbers:    every run used exactly 5,000 evaluations; mean minutes per run A 4.9 · B 4.8 · C 5.1 · GA 3.8
            feasible runs (pre-registered rule): A 7/10 · GA 0/10 · B 10/10 · C 10/10
            feasible runs with F1 >= 0.5 (post hoc): A 0/10 · GA 0/10 · B 10/10 · C 10/10
            GA lowest FPR reached 0.2096
            hypervolume (validation): B 0.9532 +- 0.0401 (median 0.9599) · C 1.1234 +- 0.0163 (median 1.1271)
            RQ1: C's hypervolume was higher than B's in 10 of 10 runs (one-sided Mann-Whitney U = 100, p = 0.0001, A12 = 1.00)
            sensitivity, fronts without F1 < 0.5 (post hoc): C > B in 10 of 10, p = 0.0001, A12 = 1.00 (C 1.0626, B 0.8449)
            RQ2: C's mean hypervolume reaches B's final mean (0.953) at generation 38 = 1,900 of 5,000 evaluations
                 (C mean HV: gen 1 0.164 · gen 10 0.551 · gen 50 1.035 · gen 100 1.123)
            RQ3 Spearman along front C (326 solutions, F1 >= 0.5): max_depth vs ms +0.88, vs F1 +0.48, vs FPR +0.31;
                 min_leaf and normal_weight |rho| <= 0.14
            features front C keeps most: sbytes 77% · dbytes 64% · sttl 55% · ct_dst_src_ltm 43% · smean 42% · dmean 40%
            median-hypervolume runs (Figure 1): B seed 9 · C seed 2
            TEST SET (once; refit on X_tr; mean +- std over 10 runs):
              C knee     F1 0.8727 +- 0.0481 · FPR 0.0229 +- 0.0130 · 4.8 features · 0.040 us · FPR<=1% on test 2/10
              C best F1  F1 0.9182 +- 0.0074 · FPR 0.0274 +- 0.0086 · 11.8 features · 0.057 us · 0/10
              B knee     F1 0.7448 +- 0.1567 · FPR 0.0253 +- 0.0123 · 7.2 features · 0.048 us · 1/10
              B best F1  F1 0.8917 +- 0.0494 · FPR 0.0255 +- 0.0072 · 11.7 features · 0.055 us · 0/10
              A knee     F1 0.8403 · FPR 0.4505 · A best F1 F1 0.8804 · FPR 0.2622
              GA best    F1 0.8358 · FPR 0.4678 · 1 feature
              chi2 k=25  F1 0.8883 · FPR 0.2427 | MI k=30 F1 0.8869 · FPR 0.2425 | all 42 features F1 0.8868 · FPR 0.2458 · 0.277 us
            validation -> test FPR ratio (median): 2.1-3.3x for every method (distribution shift)
Decisions:  post hoc, reported as such: A's only "feasible" solutions were detect-nothing trees (F1 0-0.20), so
            feasibility is also reported for usable detectors (F1 >= 0.5, the selection rule's threshold), plus a
            sensitivity check of the hypervolume test without F1 < 0.5 solutions. The pre-registered numbers are kept.
Problems:   none in the runs; test set used exactly once
Next:       report Sections 6-9 from these numbers; send Dr. May the update

---

## 2026-11-25 · Days 12–13 (checks and package)
Did:        report drafted in Claude Docs (all sections, Tables 1-3, Figures 1-4, equations, references)
            12.2 every number in the report recomputed from the result files and raw data (81 checks)
            13.1 reproducibility check: fresh clone from GitHub, new venv, pip install -r requirements.txt,
                 every script in README order with tiny budgets
            13.4 package: Submission_Ghida_Bahlawan/ with Code_Ghida_Bahlawan.zip and the report PDF (draft)
Numbers:    number check: 81 of 81 match after fixes (6 Table 3 cells were rounded twice from the 4-decimal table;
            now rounded once from test_eval_runs.csv)
            repro check: pip install OK, 7 of 7 scripts exit 0, all outputs present;
            prepared.pkl arrays identical to the original; baseline F1, FPR, precision, recall identical
            code zip: 36 files, 517 KB, no data, .venv, papers or .pkl
            report PDF: 16 pages (A4)
Problems:   the PDF export printed equations as raw LaTeX -> rendered them as images (figures/equations/)
Next:       verify Section 2 against the papers; complete two references; write the AI-use statement;
            trim to the course's page limit; presentation slides; final PDF export

---

## 2026-11-26 · Post hoc: GA design questions and parameter sensitivity (written BEFORE these results)
Why:        Dr. May will ask about encoding, fitness, selection, crossover, insertion, mutation, stopping,
            sensitivity, and best/average-per-generation graphs. Answers: notes/ga_design_answers.md.
Found:      the runs used pymoo's MixedVariableMating, whose parent selection is RandomSelection (not NSGA-II's
            binary tournament); crossover = uniform (bits, criterion) + SBX eta 15 (integers), prob 0.9;
            mutation = bit-flip 1/42 per bit, PM eta 20 (integers), random reset 0.5 (criterion);
            survival = (mu+lambda) rank + crowding. Same operators for A, B step 1, C and GA -> comparison stays fair.
            Slide 17 said "Tournament selection" -> corrected; slide 13/17 notes updated. Main results unchanged.
Design:     src/sensitivity.py, validation only, test set not loaded. Seeds 1-3. One parameter at a time from C's
            main setting: tournament selection; p_bit 0.001 / 0.1 / 0.3; p_cx 0.5 / 1.0; no elitism (full
            replacement); pop 20 x 250 and 100 x 50 (same 5,000 evals); 50 and 200 generations.
            Single-objective GA with p_bit 0.001 / 1/42 / 0.1 / 0.3, duplicate elimination off (so only mutation
            keeps diversity) for the local-optimum demonstration.
            Measures: final HV of the population's feasible front with the MAIN STUDY's normalization (C_base is
            comparable to 1.123), plus archive HV, best/average F1, distinct chromosomes. No significance tests
            (3 seeds); exploratory only. The main conclusions are not revised by these runs.
            Analysis: src/sensitivity_analysis.py -> results/sensitivity_*.csv, results/sensitivity.json,
            figures/sens_*.png
Problems:   (2026-11-26 ~7:05) seed-1 runs (12 finished + 4 running) ran on battery; the laptop was plugged in
            at ~7:05, so later runs measure inference time on AC power. 4 extra workers were started at 7:02
            and stopped within ~3 min (no run finished; their 4 claims deleted and rerun by the 4 original workers).
            Check added BEFORE seeing the full results: a 2-objective hypervolume (error, features; no time) per
            run. If 3-objective and 2-objective HV rank the settings the same, the power change did not matter.
Decision:   (7:35) rerun on AC power every run that started on battery or during the 7:02-7:05 overlap:
            all 16 seed-1 runs + C_base/C_gen200/C_tournament seed 2 (19 runs). Old files kept, not deleted, in
            results/sensitivity_battery/ and not used in the analysis. Reruns start after the current 4 workers
            finish, again 4 at a time.
Results:    (8:44) 48 of 48 runs, all started on AC power after 7:06, every run used its full budget.
            src/sensitivity_analysis.py -> results/sensitivity_table.csv, sensitivity_ga.csv, sensitivity.json,
            figures/sens_perf_C.png, sens_perf_GA.png, sens_mutation_GA.png, sens_oat_C.png
            Method C, final HV of the population's feasible front (main-study normalization), mean +- std, 3 seeds:
              main setting 1.106 +- 0.017 (main study, 10 seeds: 1.123)
              tournament selection 1.101 +- 0.021 (-0.005) · crossover p 0.5 1.099 +- 0.017 (-0.008) · p 1.0 1.116 +- 0.033 (+0.009)
              p_bit 0.001 1.145 +- 0.013 (+0.039) · p_bit 0.1 0.935 +- 0.024 (-0.172) · p_bit 0.3 0.649 +- 0.023 (-0.457)
              no elitism (full replacement) 0.188 +- 0.069 (-0.919)
              pop 20 x 250 1.034 +- 0.047 (-0.073) · pop 100 x 50 1.080 +- 0.004 (-0.026)
              50 generations 1.053 +- 0.011 (-0.053) · 200 generations 1.162 +- 0.007 (+0.055)
            power check: 3-objective and time-free (error, features) HV rank the 12 settings alike, Spearman rho 0.97
            C main setting per generation: best feasible F1 0.76 -> 0.80; population average F1 0.71 -> 0.52 while
              average features per detector 21 -> 5.6 (the population spreads toward small detectors)
            stopping rule check: |HV_t - HV_t-1| < 0.01 for 10 generations would stop at gen 55 / 45 / 50;
              < 0.005 at 76 / 87 / 50; < 0.001 never within 100
            single-objective GA (weighted fitness, lower = better; duplicate elimination off), final best mean +- std:
              p_bit 0.001 0.0934 +- 0.0054, population collapses to 1 chromosome at gen 30 / 50 / 36
              p_bit 1/42  0.0879 +- 0.0020, collapses at gen 73 / 74 / 47; best of any run 0.0866 (1/42, seed 1)
              p_bit 0.1   0.0944 +- 0.0046, never collapses (45 of 50 distinct at the end)
              p_bit 0.3   0.1499 +- 0.0028, 50 of 50 distinct, behaves like random search
              per seed, 0.001 vs 1/42: worse on seeds 1 and 3 (0.0946 vs 0.0866, 0.0981 vs 0.0869), better on seed 2
              (0.0875 vs 0.0901)
Reading:    exploratory (3 seeds, no tests). Random vs tournament selection and crossover probability make no
            visible difference; elitism is essential; mutation is the most sensitive parameter: high rates hurt badly.
            For C, p_bit 0.001 was slightly better than the 1/42 default (bit mutation matters less when 4 setting
            genes also mutate and duplicates are eliminated). In the GA, too little mutation converges early and
            on average ends worse; too much never converges. The main study's conclusions are unchanged: all methods
            used the same operators.
Report:     (2026-11-26) Claude Docs report updated: Section 5.4 settings table gained parent selection, crossover,
            mutation, survival and stopping rows; new Section 6.5 "GA parameter sensitivity (post hoc)" with Table 4
            and Figures 5 (figures/sens_mutation_GA.png) and 6 (figures/sens_perf_C.png); Section 6 intro and the
            Limitations "Post hoc analysis" bullet point to it. Abstract and conclusion unchanged.
Deck:       Presentation_25min: slide 20 GA design choices, slide 35 GA tuning results, backup slides 39-41;
            speaker notes trimmed to ~2,660 spoken words (~21-22 min with pauses).
Deck:       (later) sensitivity moved from backup into the talk, simplified: slide 35 "Which GA settings matter?"
            (7-bar chart), 36 "Mutation: too little, too much, just right", 37 "Best vs average, and when to stop";
            old backup slides 39-41 removed. 40 slides; ~2,750 spoken words (~19.6-21.1 min + pauses).

---

## 2026-11-29 · Extension: multi-dataset study (branch multi-dataset)
Did:        created branch multi-dataset in its own folder, ids-nsga2-multidataset/ (a git worktree); the folder
            ids-nsga2/ stays on master with the submitted study unchanged; found the four UQ NetFlow v3 datasets
            (53 shared features, CSV, licence "Permitted Re-Use with Commercial Use Restriction", cite Luay et al.
            2025, arXiv:2503.04404); downloading to data/raw/netflow_v3/
Numbers:    flows (UQ page): NF-UNSW-NB15-v3 2,365,424 (5.4% attack) · NF-ToN-IoT-v3 27,520,260 (39.0%) ·
              NF-BoT-IoT-v3 16,993,808 (99.7%, 51,989 benign) · NF-CICIDS2018-v3 20,115,529 (12.9%)
            NF-UNSW-NB15-v3.zip 110,825,147 bytes
Decisions:  design: per-dataset scoring with a worst-case F1 objective ("robust"), compared with per-dataset
              "specialist" and "pooled" runs, plus leave-one-dataset-out transfer tests
            other IoT datasets (CICIoT2023, Edge-IIoTset, IoT-23) left out: no NetFlow v3 version (future work)
            FPR goal is <= 1% on the TEST set, not only validation. Reason: in the submitted study the
              validation -> test FPR ratio was 2.1-3.3x for every method, including the unoptimized all-features
              tree (9.3% -> 24.6%), so the gap was distribution shift, not optimizer overfitting
            split each dataset by time (flow start timestamp): oldest 60% train, next 20% validation, newest 20% test,
              so validation already contains temporal drift during the search
            FPR constraint: 95% upper confidence bound of validation FPR <= 1% on every dataset (not a hand-picked
              lower limit, which could only be justified by looking at the test set)
            success criterion: number of seeds with test FPR <= 1% on each dataset (submitted study: C knee 2/10);
              leave-one-dataset-out FPR is reported separately and not part of this criterion
            framing: this is a continuation of the submitted study, not a new one: same methods (A, B, C, GA),
              same budget (5,000 evaluations), same seeds (1-10), same tree genes; only the data and the
              choices the new data forces are new
            tree genes: keep the same four (max_depth 2-30, min_samples_leaf 1-50, criterion, normal_weight 1-50)
            normal_weight: balanced-then-multiply. Class weights are first set so normal and attack rows carry
              equal total weight within each dataset's training sample, then the normal side is multiplied by
              the gene w (1-50): weight_normal = w * n_attack / n_normal, weight_attack = 1. Reason: a raw weight
              means different things on datasets with 5% vs 99.7% attacks, so no shared value could exist and
              it could not be applied to an unseen dataset. On the original UNSW-NB15 sample (attack share
              0.4876) this equals the earlier raw definition times 0.95
Did (E.1):  src/convert_netflow.py streams each CSV out of its zip into data/raw/netflow_v3/<name>.parquet (zstd),
            checks the SHA-1 against the dataset's manifest-sha1.txt; zips kept as the original copies; pyarrow 26.0.1
            added to requirements.txt. Each file: 55 columns = 53 features + Label (0/1) + Attack (class name)
Numbers:    NF-UNSW-NB15-v3  2,365,424 rows, attack share 0.0540, SHA-1 OK, CSV 577 MB, zip 111 MB, parquet 112 MB
            NF-ToN-IoT-v3   27,520,260 rows, attack share 0.3898, SHA-1 OK, CSV 5,303 MB, zip 417 MB, parquet 472 MB
            NF-BoT-IoT-v3   16,933,808 rows, attack share 0.9969, SHA-1 OK, CSV 3,818 MB, zip 73 MB, parquet 74 MB
            NF-CICIDS2018-v3 20,115,529 rows, attack share 0.1293, SHA-1 OK, CSV 4,223 MB, zip 780 MB, parquet 841 MB
            all four row counts match the UQ page (BoT-IoT: see Problems)
Problems:   UQ page gives NF-BoT-IoT-v3 as 16,993,808 flows, but its own attack + benign counts sum to
            16,881,819 + 51,989 = 16,933,808, which matches the file: the page total has a typo
Next:       health checks on all four Parquet files; fix which columns are dropped before any run

---

## 2026-11-29 · Extension: health checks (step E.2)
Did:        src/health_checks_netflow.py on all four Parquet files; full output in results/health_checks_netflow.txt.
            Candidate features = 53 minus 2 IP addresses minus 2 timestamps = 49. Leak test: depth-3 tree on ONE
            column, fit on 200k random rows, balanced accuracy on another 200k (IPs: majority label per address)
Numbers:    1. Attack == 'Benign' exactly when Label == 0 in all four (0 mismatches): label leak
            2. bad values only in SRC_TO_DST_SECOND_BYTES / DST_TO_SRC_SECOND_BYTES (bytes per second, so
               division by a zero duration): UNSW inf 59,068 / 122,493, NaN 63,425; BoT-IoT inf 664,755 /
               1,052,105, NaN 387,350; CIC and ToN none
            3. duplicates on 49 features + label: UNSW 226,740 (9.6%) · ToN 12,667,328 (46.0%) ·
               BoT 245,050 (1.4%) · CIC 2,660,318 (13.2%)
            4. conflicting patterns (same 49 features, both labels), rows covered: UNSW 0 · ToN 731,973 (2.66%) ·
               BoT 4,652 (0.03%) · CIC 62,380 (0.31%)
            5. single-column balanced accuracy: IP addresses up to 1.000 (UNSW), 0.963 (CIC dst), 0.834 (ToN dst),
               0.596 (BoT src); UNSW MIN_TTL / MAX_TTL 0.999 (testbed artifact, as sttl in the original data);
               flow start time 0.501 UNSW, 0.507 BoT, 0.694 CIC, 0.694 ToN
            6. plain 60/20/20 split on flow start time:
               UNSW  train 3.0% attack, valid 9.3%, test 8.8%; all 10 classes in every part
               ToN   valid has password, xss not in train; test has Backdoor, mitm, ransomware, xss not in train
               BoT   valid spans 33 minutes with 531 benign rows; test 1,372 benign; Theft only in test
               CIC   valid attack share 2.1% (4 classes); test has Bot, Infilteration not in train
Problems:   the pre-registered plain time split puts whole attack types only in validation/test (ToN, CIC,
            BoT), and leaves BoT-IoT validation with 531 benign flows: too few for a 95% bound at 1%
            (0 false alarms -> upper bound ~0.56%; 2 false alarms -> ~1.2%). No model has been trained yet,
            so the split can still be amended without looking at any result
Decisions:  AMENDMENT to the pre-registered split (made after the health checks, before any model was trained
            or any result seen): per-class time split. Within each class (benign and each attack type, from the
            Attack column), rows are ordered by FLOW_START_MILLISECONDS and cut 60 / 20 / 20 into train /
            validation / test. Reason: the plain time split put whole attack types only in validation or test
            (ToN 5 types, CIC 2, BoT 1) and left BoT-IoT validation with 531 benign flows. Benign traffic is still
            split by time, so the FPR constraint still sees temporal drift; expected BoT-IoT benign rows ~10,400
            in validation and in test. Limitation to report: attacks are not a fully 'future' test
Next:       decide: inf/NaN handling, duplicates, TTL; then the prepare step

---

## 2026-11-30 · Extension: data decisions and prepare step (step E.3)
Decisions:  (all made before any model was trained)
            bad values: inf / NaN in SRC_TO_DST_SECOND_BYTES and DST_TO_SRC_SECOND_BYTES -> -1 (zero-duration
              marker; -1 never occurs naturally, so a tree can still split on it)
            duplicates: removed from train + validation on 47 features + label, keeping the earliest (train before
              validation, then by start time), so no validation row repeats a train row; test untouched
              (same rule as Day 2 Decision 1)
            drop MIN_TTL and MAX_TTL (UNSW single-column balanced accuracy 0.999: testbed artifact)
            -> 47 feature genes: 53 minus 2 IPs, 2 timestamps, 2 TTL
            no scaling: features stay in raw units, because the pooled method trains one tree on all datasets and
              a per-dataset scaler would give the same raw value different meanings; trees do not need scaling
            samples per dataset (seed 0): fit 20,000 rows from train, validation 50,000 rows from validation,
              stratified on the label with at least 5,000 / 20,000 benign rows (or all there are)
            test rows are not stored in the prepared file: data/splits_netflow/<name>.npy marks every row
              (0 train, 1 validation, 2 test, -1 removed duplicate) and only final_eval reads test rows
Did:        src/prepare_netflow.py -> data/prepared_netflow.pkl (110 MB) and data/splits_netflow/<name>.npy;
            full output in results/prepare_netflow.txt
Numbers:    duplicates removed from train + validation: UNSW 161,495 (8.5%) · ToN 9,367,302 (42.5%) ·
              BoT 208,579 (1.5%) · CIC 2,075,392 (12.9%)
            rows (attack share, benign) after cleaning:
              UNSW train 1,317,657 (0.0529, 1,248,008) · valid 413,182 (0.0545, 390,680) · test 473,090 (0.0540)
              ToN  train 10,567,225 (0.3841, 6,507,905) · valid 2,081,676 (0.7087, 606,302) · test 5,504,057 (0.3898)
              BoT  train 9,993,440 (0.9971, 28,972) · valid 3,345,026 (0.9977, 7,837) · test 3,386,763 (0.9969, 10,398)
              CIC  train 10,641,141 (0.1002, 9,574,618) · valid 3,375,886 (0.1032, 3,027,619) · test 4,023,110 (0.1293)
            samples (rows, benign, attack share): fit UNSW 20,000 / 18,943 / 0.0529 · ToN 20,000 / 12,317 / 0.3841 ·
              BoT 20,000 / 5,000 / 0.7500 · CIC 20,000 / 17,995 / 0.1003
              val UNSW 50,000 / 47,277 / 0.0545 · ToN 50,000 / 20,000 / 0.6000 · BoT 50,000 / 7,837 / 0.8433 ·
              CIC 50,000 / 44,842 / 0.1032
            the benign minimum changed the class mix of BoT (fit and val) and ToN (val: natural benign share 29%
              after dedup, raised to 40%); UNSW and CIC samples keep their natural mix
Problems:   CIC-IDS2018: every train/validation row of DoS_attacks-SlowHTTPTest (84,440) and every validation row
            of FTP-BruteForce was removed as a duplicate: the two classes produce identical flows (a known CIC-2018
            labelling issue), so the pattern stays in train under the other name; same binary label, so binary
            detection is unaffected. Brute_Force_-XSS keeps 1 train row. BoT-IoT validation keeps 7,837 benign rows
            (2,600 were duplicates of train rows): enough for the 95% bound (e.g. 0.7% measured -> ~0.9% bound)
Next:       adapt scoring/problem to several datasets (worst-case F1, FPR bound per dataset); time one evaluation

---

## 2026-11-30 · Extension: multi-dataset problem (step E.4)
Did:        scoring.py: score() also returns the counts behind the FPR (fp, neg); fpr_upper() = one-sided 95%
            Clopper-Pearson upper bound; load_netflow(). problem.py: IDSProblem, B (sequential) and the GA take one
            dataset (submitted study) or a list of datasets (extension): one tree per dataset, objectives worst-case
            1 - F1, number of features, MEAN time per connection over the datasets; one FPR constraint per dataset.
            Options weighting="balanced" and bound=True switch on the extension's rules; the defaults reproduce the
            submitted study. src/sanity_checks_netflow.py (output in results/sanity_checks_netflow.txt)
Decisions:  time objective = mean over datasets (time is a deployment cost; per-dataset differences are mostly
            timing noise), F1 objective = worst case (pre-registered)
Numbers:    regression: src/sanity_checks.py on the original prepared.pkl unchanged (all-features F1 0.896857 =
              baseline; tiny C lowest FPR 0.0078, as on Day 4)
            balanced weighting, normal row weight at w = 1: UNSW 0.0558 · ToN 0.6238 · BoT 3.0000 · CIC 0.1114
              (total normal weight = total attack weight in every fit sample)
            all 47 features, depth 12, min_leaf 5, gini, w = 3: F1 UNSW 0.9918 · ToN 0.8560 · BoT 0.9231 · CIC 0.9617;
              FPR 0.0008 / 0.1000 / 0.2757 / 0.0047, 95% bound 0.0010 / 0.1036 / 0.2842 / 0.0052
            one 4-dataset evaluation: 1.38 s with 47 features, 0.45 s with 8 -> roughly 40-115 min per run of
              5,000 evaluations; tiny robust C run (pop 10, 3 gen): 5 constraints per solution, 5 feasible
Next:       choose which runs to do (compute budget), then the experiment runner

---

## 2026-11-30 · Extension: run plan and runner (step E.5)
Decisions:  run plan (chosen for the compute budget, before any main run):
              robust          all four datasets                       A, B, C, GA x seeds 1-10   (main comparison)
              specialist-<ds> one dataset alone (4 settings)          C x seeds 1-10
              pooled          the four samples merged, one tree       C x seeds 1-10
              lodo-<ds>       three datasets, <ds> held out (4)       C x seeds 1-10
            -> 40 + 90 = 130 runs, each 5,000 evaluations (B: 80 generations + 1,000 Optuna trials, as before)
            extension rules on every NSGA-II/Optuna run: balanced normal_weight, 95% bound FPR <= 1% per dataset;
              A and GA keep the default tree and no FPR limit, as in the submitted study
            pooled = fit samples and validation samples concatenated (80,000 / 200,000 rows), one FPR constraint on
              the merged validation sample
            same machine and 4 runs in parallel, as in the submitted study (time is an objective)
Did:        src/experiments_netflow.py; results go to results/netflow/<setting>/<method>_seed<seed>.pkl
Numbers:    tiny dry run (pop 10, 3 generations, seed 1, results/netflow_tiny/): all 13 setting/method runs finished,
              each with 30 evaluations and a non-empty front; 2.3 min in total
Next:       fix the analysis rules BEFORE any main result exists, then start the runs

### Extension analysis rules, fixed BEFORE any main result exists (2026-11-30)
Feasible run:  at least one final solution whose 95% FPR upper bound is <= 1% on EVERY dataset of its setting.
Hypervolume:   robust B and C final fronts in (worst-case 1 - F1, features, mean ms); ONE min-max normalization
               over all robust B and C fronts together; reference point 1.1 on each axis; empty front = 0.
RQ1:           robust setting, C vs B hypervolume: Mann-Whitney U, one-sided (C > B), alpha 0.05; effect size
               A12 = U / (10 x 10). One test, no correction.
Convergence:   robust C hypervolume per generation (same normalization), mean +- 1 std over 10 runs; robust B's
               final mean as a line; first generation where C's mean reaches it (x 50 = evaluations).
Selection:     per run, from the validation front only: the knee (solutions with worst-case F1 >= 0.5, each
               objective scaled to 0-1 over that front, smallest distance to the ideal corner) and the best-F1
               solution. A: its own knee and best-F1 · GA: its single best.
Refit:         each chosen detector is refit, per dataset it is tested on, on a 200,000-row sample of that dataset's
               training part (stratified on the label, at least 50,000 benign rows or all there are, seed 0);
               balanced normal_weight uses that sample's class ratio.
Test set:      evaluated ONCE per chosen detector and dataset: F1 and FPR on the whole test part (duplicates kept);
               time = median of 10 predictions of a fixed 100,000-row test sample (seed 0), one process, per
               connection. The 95% bound of the test FPR is reported alongside.
Success:       robust C knee: number of seeds (of 10) with test FPR <= 1% on each dataset (submitted study, single
               dataset: C knee 2/10).
RQ2:           price of robustness, per dataset: test F1 of the robust C knee vs the specialist C knee; median gap
               over seeds and Mann-Whitney U two-sided; 4 tests, Holm correction, alpha 0.05.
RQ3:           robust C knee vs pooled C knee: seeds whose knee has test FPR <= 1% on ALL four datasets (pooled knee
               scored on each dataset's test part separately); Fisher's exact test, one-sided (robust > pooled),
               alpha 0.05.
RQ4:           transfer: the lodo-<ds> C knee, refit on <ds>'s refit sample, tested on <ds>'s test part; test F1 and
               FPR reported next to the specialist-<ds> C knee. Descriptive only, no test; not part of the success
               criterion.
Did:        2026-11-30 12:46 started the 130 runs: 4 workers (src/run_netflow_worker.ps1 1..4) in the app's
            Terminal panel, logs in results/netflow/worker<n>.log; first claims robust A, B, C, GA seed 1
            restart after a crash: delete results/netflow/**/*.claim, then start the 4 workers again
Did:        (while the runs go) src/analysis_netflow.py and src/final_eval_netflow.py, written from the fixed rules;
            both dry-run on results/netflow_tiny (final_eval --dry: validation parts stand in for the test parts,
            200,000-row subsample each); both ran end to end. These dry runs and the check below ran as a 5th
            process next to the 4 workers for a few minutes (slightly noisier timing in the runs going then)
Problems:   dry run, BoT-IoT: the tiny robust C knee had validation FPR 0.04% (bound 0.10%) during the search,
            but after the pre-registered refit (200,000 rows) it had 27.3% FPR on the BoT validation sample
            (refit on 20,000 rows with the search's sampling rule: 0.10%). The 95% bound is a property of the
            tree that was validated; a refit is a different tree. Checked on validation data only, no test data
Decisions:  AMENDMENT to the analysis rules (2026-11-30, before any main result and with no test data seen;
            reason: the dry-run check above, on validation data): NO refit. The 'Refit' rule is replaced by:
            every chosen detector is the exact tree validated during the search: trained on the 20,000-row fit
            sample of each dataset it is tested on (pooled: the four fit samples merged, as in the search), same
            settings, balanced weight from that sample, random_state 0. lodo-<ds>: the configuration trained on
            <ds>'s fit sample (the same data as specialist-<ds>). Reason: the 95% FPR bound is a property of the
            validated tree; a refit on other data is a different tree. Cost (limitation): trees learn from
            20,000 rows per dataset, not 200,000. All other rules unchanged
Numbers:    final_eval_netflow.py --dry on the tiny runs: rebuilt trees reproduce the search's validation F1
              exactly (largest difference 0.00e+00, asserted in the script); tiny robust C knee on a 200,000-row
              BoT validation subsample: FPR 0.0000 (was 0.2731 with the 200,000-row refit)
Next:       wait for the 130 runs; then analysis_netflow.py, then final_eval_netflow.py once
