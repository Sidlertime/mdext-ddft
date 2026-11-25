"""Average the trials of one or more collection runs (e.g. chunks of one run split with
--seed_offset) into <out>/collection.###.h5, including the optional force-sampling fields.

Usage: python average_chunks.py --out results/<name>/avg_2000 results/<chunk_run_1> results/<chunk_run_2> ...
"""
import argparse, glob, os
import multiprocessing as mp
import h5py
import numpy as np

FIELDS = ("n", "vz", "fz_int", "kzz")


def load_trial(trial_dir):
    files = sorted(glob.glob(f"{trial_dir}/collection.*.h5"))
    out = {}
    for j, f in enumerate(files):
        with h5py.File(f, "r") as fp:
            for k in FIELDS:
                if k in fp:
                    out.setdefault(k, np.zeros((len(files),) + fp[k].shape))[j] = fp[k][:]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    trials = sorted(t for r in a.runs for t in glob.glob(f"{r}/trials/*"))
    counts = {t: len(glob.glob(f"{t}/collection.*.h5")) for t in trials}
    full = max(counts.values())
    skipped = [t for t, c in counts.items() if c < full]   # unfinished (e.g. interrupted) trials
    trials = [t for t in trials if counts[t] == full]
    if skipped:
        print(f"skipping {len(skipped)} incomplete trial(s): {skipped}")
    n_frames = {full}
    with mp.Pool(a.jobs) as pool:
        acc, n = {}, 0
        for res in pool.imap_unordered(load_trial, trials, chunksize=8):
            for k, v in res.items():
                acc[k] = acc.get(k, 0) + v
            n += 1
    first = sorted(glob.glob(f"{trials[0]}/collection.*.h5"))[0]
    with h5py.File(first, "r") as fp:
        r, V = fp["r"][:], fp["V"][:]
    os.makedirs(a.out, exist_ok=True)
    for i in range(n_frames.pop()):
        with h5py.File(f"{a.out}/collection.{i:03d}.h5", "w") as fp:
            fp["r"], fp["V"] = r, V
            for k, v in acc.items():
                fp[k] = v[i] / n
            fp.attrs["n_trials"] = n
    print(f"averaged {n} trials from {len(a.runs)} runs into {a.out} (fields: {sorted(acc)})")


if __name__ == "__main__":
    main()
