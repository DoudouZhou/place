# Posterior means for two groups (Figure S4)

For two groups that differ in the mean, the variance, or the skewness, this folder estimates the posterior mean of the matrix **T** when the type of the difference and its size are known. The groups of the observations and the directions of the variables have uniform distributions over the balanced assignments.

| File | Content |
|---|---|
| `errors.csv` | Results of the paper: average squared error for every data set and method. The errors of PLACE, PCA, and the factor models are from `../simulation/posterior_mean.py` |
| `summary.csv` | Averages for the 36 settings with two groups |
| `diagnostics.csv` | Numbers of iterations and agreement of the chains for every data set |
| `input_manifest.csv` | Seeds and sums of squares of the 270 simulated data sets, which `inputs.py` generates and compares |
| `skewness_check.csv` | Comparison with a second sampler for the skewness 0.58 |
| `plot_s4.py` | `python plot_s4.py errors.csv OUT` draws the figure |
| `rerun.sh` | Computes the posterior means for two groups again, combines them with the other rows of `errors.csv`, and draws the figure into the folder `rerun`. It needs a compiler for C++17. The variable `WORKERS` gives the number of processes |

## Method

Given the groups of the observations, the directions of the variables are independent except for the balance, and conversely. The sampler in `balanced.cpp` draws each of the two vectors as a block from its conditional distribution with a recursion over the number of positive signs. For the skewness, some combinations of an observation and a variable have likelihood zero under one of the two signs. These constraints are kept exactly, and connected sets of observations and variables change their signs together. Where the chains move slowly, several temperatures are used, and only the chain with the correct posterior enters the result. All chains start at random assignments and do not use the true groups. For the two largest skewness values with 100 variables, `exact_s4.py` sums over all possible assignments.

`diagnostics.csv` contains the largest normalized squared distance between two of the four independent estimates (`max_pair`). `validate.py` and `validate_blocks.py` compare the sampler with a complete enumeration for small examples. Different compilers can change the random paths.
