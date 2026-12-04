# Paper experiments

The paper archive covers China Natural Powder, 325 Mixtures, Baschetti Mars Analog and HZDR Freiberg. The powders use model seeds 0, 1 and 2; Freiberg uses seed 0. Additional sites and methods screened during development are outside this archive.

- Main comparison: clean spectra, 11 methods, one group-disjoint split per benchmark.
- Powder ablation: the six reported clean-spectrum configurations.
- China Natural Powder robustness: clean and simulated white noise at 40, 30 and 20 dB, three noise realizations per seed. The same-weight SPSA comparisons are recorded separately from the clean main benchmark.
- China Natural Powder reduced labels: 32 groups reuse the full-budget clean result. At 24, 16 and 8 groups, three nested draws are averaged within each seed for assay MAE.
- Presence, exact match and Jaccard use a 3% cutoff by default. The score command evaluates clean predictions at 1%, 3% and 5%.

The scoring CSV records each model seed independently. For the paper's MAE tables, average repeated draws within each seed, then take the across-seed mean and sample standard deviation. Figure 6's reduced-label error bands instead use the sample standard deviation across the nine seed–draw cells at reduced budgets. Macro-F1 averages over reference-present classes. Jaccard assigns one to jointly empty assemblages. Numbers are in percent or percentage points as indicated by the CSV headers.

Source dataset attribution and redistribution scope are documented in the experiment archive.

The score command uses the reference arrays supplied with the evidence or recovered independently from each credited dataset. It reports any benchmark with an omitted reference array and skips rescoring that benchmark. Archival metrics for such a benchmark remain available in the experiment bundle.
