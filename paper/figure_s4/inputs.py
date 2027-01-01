"""Generates the 270 data sets with two groups and compares them with input_manifest.csv.
python inputs.py [--save]        --save stores all data sets in inputs_270.npz (about 101 MB)"""
import argparse
import numpy as np
import pandas as pd
from s4_likelihood_check import simulate, KINDS, ST


def main(save):
    rows, X = [], {}
    for kind in KINDS:
        for p in (100, 500):
            for j, s in enumerate(ST):
                for rep in range({100: 10, 500: 5}[p]):
                    x, truth, c = simulate(kind, s, rep, p)
                    name, seed = f"{kind}_{p}_{j}_{rep}", str([35, KINDS.index(kind), j, p, rep])
                    rows.append(dict(id=name, type=kind, p=p, strength=s, rep=rep, seed=seed, sum_of_squares=np.sum(x * x)))
                    if save:
                        X[name] = x
    # the last digits can differ between types of processors
    pd.testing.assert_frame_equal(pd.read_csv("input_manifest.csv"), pd.DataFrame(rows), check_exact=False, rtol=1e-9)
    print("The 270 data sets agree with input_manifest.csv.")
    if save:
        np.savez("inputs_270.npz", true_z=truth, **X)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    main(parser.parse_args().save)
