# Programs and results of the paper

This folder contains the programs of the simulation studies, the analysis of the real data, the tables, and the figures, together with the results that the paper reports. The programs use the released model in `../src/place_dr`. Only the timing on a graphics card uses random parameters, because the time does not depend on their values. Tables and figures whose number starts with S belong to the supplementary material.

The results are those of version 1.0.0 of the package ([commit bfdad0e](https://github.com/DoudouZhou/place/tree/bfdad0e)). Version 1.1.0 computes the visualization faster. For 118 data sets of Table 2, its coordinates are identical, and its visualization keeps 67.4% of the true neighbors on average, compared with 67.0%.

## Rebuild the tables and figures

```bash
pip install numpy pandas scipy scikit-learn matplotlib numba
python rebuild.py rebuilt
```

This takes about one minute and needs no download. The program copies the programs and the stored results into the new folder `rebuilt`, computes all tables and all numbers in the text, compares them with the files in `results/tex` from which the paper is typeset, and draws the figures into `rebuilt/paper_figures`. The fonts of the figures can differ from those in the paper.

## Run the studies again

`rebuilt` is also the working folder for this purpose. The programs read its location from the environment variable `PLACE_DIR`, and `steps.sh` gives the commands for every study. Its step `tables` then computes the tables and draws the figures from the new results. The programs also need umap-learn and, for some of the other methods, phate and pacmap. Visualizations amplify rounding errors. On another computer, the plots of PLACE, t-SNE, and UMAP can therefore look different, and their results for a single data set can change slightly. The public data sets are not included. [`DATA.md`](DATA.md) lists their sources, and `real_data/download.sh` downloads most of them.

## Which program gives which result

| Result | Program | Files in `results` |
|---|---|---|
| Figure 1, Supplement A (example of the introduction) | `figures/example_groups.py`, `figures/draw_example.py`, `tables/table_example.py`, `simulation/kernel_spectral_axes.py` | `example_rivals.npz`, `example_place.npz`, `further/kernel_spectral_axes.csv` |
| Efficiency of the distances (Section 3.3) | `simulation/efficiency.py` |  |
| Tables 2 and S7 (21 mechanisms, all settings of the methods) | `simulation/mechanisms.py` (task M), `simulation/single_features.py` (the three mechanisms in which the factors affect only the variance, the skewness, or the tails), `simulation/pack.py`, `tables/table_simulation.py` | `rivals_compact.npz`, `place_1.npz`, `further/single_features_*.csv` |
| PCA of a function of each variable (Section 4.3, Supplement E.5) | `simulation/known_feature.py`, `tables/table_numbers.py` | `further/known_feature.csv` |
| Table S9 (twelve further methods) | `simulation/twelve_methods.py`, `simulation/single_features.py`, `tables/table_twelve_methods.py` | `further/graph*.csv`, `further/local*.csv`, `further/rmore*.csv`, `further/exam_*.csv`, `further/single_features_twelve_*.csv` |
| Figure S5 (positions that spell a word) | `figures/word.py`, `figures/draw_word.py` | `word.npz` |
| Reported and recovered proportion (Section 4.2) | `simulation/mechanisms.py` (task M), `tables/table_reported.py`, `tables/table_simulation.py` | `place_1.npz` |
| Table S8 (reported proportion for eight sizes), number of dimensions (Supplement E.3) | stored values only, `tables/table_numbers.py` | `further/calibration.csv`, `further/number_of_dimensions.csv` |
| Figure S3 (reported errors of single observations, and reported proportion for the 46 public data sets) | `simulation/errors_simulated.py`, `tables/table_errors.py`, `simulation/suggested_dimensions.py` (stab), `real_data/further_data_sets.py`, `tables/table_data_sets.py`, `figures/draw_errors.py` | `further/obserr_*.npz`, `further/suggest_stab_*.csv`, `further/further_data_sets.csv` |
| Figure S4 (posterior mean) | `figure_s4` for two groups, `simulation/posterior_mean.py` for PLACE, PCA, and the factor models | `../figure_s4/errors.csv` |
| Figure 2 (two groups that differ in one feature) | `simulation/mechanisms.py` (task F), `figures/draw_signals.py`, `tables/table_simulation.py` | `rivals_compact.npz`, `place_2.npz`, `signals.npz` |
| Table S10 (computed variables) | `simulation/mechanisms.py` (task C), `tables/table_simulation.py` | `rivals_compact.npz`, `place_2.npz` |
| Eight groups, independent noise (Section 4.5) | `simulation/further_settings.py`, `simulation/suggested_dimensions.py` (more), `tables/table_simulation.py` | `more_*.csv`, `place_3.npz`, `further/suggest_more_*.csv` |
| Figure 3, Table S11 (46 public data sets) | 26 data sets: `real_data/stability_real.py`, which adds the variables with `real_computed.py`, and `real_data/real_data.py`, data by `outcomes.py` and `outcome_data.py`. 20 data sets: `real_data/further_data_sets.py`. Then `tables/table_stability.py`, `table_real_data.py`, `table_data_sets.py`, and `figures/draw_stability.py` | `further/stable_*`, `further/suggest_stab_*.csv`, `real/prediction_*.csv`, `further/further_data_sets.csv` |
| Figure 4, Table S12 (seven public data sets with known groups) | `real_data/real_data.py`, `known_groups.py`, `figures/groups_methods.py`, `groups_more_methods.py`, `draw_groups.py`, `tables/table_real_data.py` | `real/public_data_sets_*.csv`, `pub_*.npz` |
| 54 classification data sets (Section 5.2) | `real_data/classification_data_sets.py`, `tables/table_numbers.py` | `further/classification_data_sets.csv` |
| Recordings (Section 5.2) | `real_data/real_data.py`, data by `recordings.py`, `tables/table_real_data.py` | `real/recordings_*.csv` |
| Table 3 (clustering, ordering, tests, and prediction) | `real_data/subsequent_analyses.py`, `tables/table_analyses.py`, after `table_data_sets.py` | `further/analyses_*.csv` |
| Table S5 (computing time) | `timing/times.py` (t-SNE, UMAP), `timing/times_gpu.py`, `timing/times_gpu_visualization.py` (graphics card), `simulation/parts_and_times.py`, `timing/large_n.py`. The table was typed from their output | `final.json`, `further/large_n.json`, `further/times_other_methods.txt`, `further/time_a100.txt` |
| Figure S1 (overview) | `figures/scheme.py` |  |

The repository contains the trained model but not the programs for the training, so Tables S1 to S4, Table S6, and Figure S2 are not included.

The following results are not in the paper. The page [Complete results](https://doudouzhou.github.io/place/results.html) contains their tables.

| Result | Program | Files in `results` |
|---|---|---|
| Noise with a *t* distribution | `simulation/mechanisms.py` (task H), `figures/draw_signals.py` | `rivals_compact.npz`, `place_2.npz`, `tails.npz` |
| The 21 mechanisms with 500 variables | `tables/table_simulation.py` | `rivals_compact.npz`, `place_1.npz` |
| Factors that affect only the standard deviations | `simulation/standard_deviations.py`, `simulation/suggested_dimensions.py` (sd), `tables/table_standard_deviations.py` | `deviations_*.csv`, `further/suggest_sd_*.csv` |
| Principal components or all variables as the input | `simulation/all_variables.py`, `simulation/meta_visualization_input.py`, `real_data/real_all_variables.py`, `tables/table_input.py` | `further/allvars_*.csv`, `further/realall_*.csv`, `further/meta_visualization_input.csv` |
| Books without rare words | `real_data/books.py`, `tables/table_books.py` | `further/books.csv` |
| Prediction for the data sets that were used during the development | `real_data/outcomes_development.py`, `real_data/real_data.py`, `figures/draw_prediction.py`, `tables/table_real_data.py` | `real/prediction_development_*.csv` |
| Reported errors and two halves of the variables of public data sets | `real_data/errors_real.py`, `tables/table_errors.py` | `further/obserr_halves*.npz` |

## Files

* The numbers of the results in the text are macros. `results/tex` contains their definitions, which the programs in `tables` write.
* `results/summary.txt` and `results/summary_real.txt` contain the complete comparisons with every setting of every method.
* `results/real` contains one row for every method, setting, and data set. The files with `prediction_development` belong to the data sets that were used during the development of the method.
* `results/place_*.npz` and `results/rivals_compact.npz` contain the results for every simulated data set in the form that `simulation/pack.py` writes.
