# Flood complex with random landmarks: experiments

Code and results for the experiments of the paper. Each section of the experiments has one
script in `code/`, its results in `results/` and its figures in `figures/`.

| Section | Script | Results | Figures |
|---|---|---|---|
| 6.1 Covering radius of random landmarks | `code/covering.py` | `covering.csv` | `covering_<shape>.pdf` |
| 6.2 Choice of the measure | `code/measure.py` | `measure.csv` | `measure.pdf` |
| 6.3 Homology at quadratic scale | `code/quadratic.py` | `quadratic_<shape>_births.csv`, `quadratic_<shape>_required.csv` | `quadratic_births_<shape>.pdf`, `quadratic_required.pdf`, `quadratic_excess.pdf` |
| 6.4 Comparison with subsampling methods | `code/subsampling.py` | `subsampling_<dataset>_distances.csv`, `subsampling_<dataset>_diagrams.csv` | `subsampling_<dataset>_<metric>.pdf` |

`code/common.py` defines the four shapes (unit circle, ellipse with semi-axes 1 and 0.5, unit
sphere, torus with radii 1 and 0.5), their reach, the uniform samplers and the persistence
helpers. Every script describes in its first lines what it computes and how.

## Environment

Python 3.12 with the packages listed in `requirements.txt`. The Flood complex is computed with
[flooder](https://github.com/plus-rkwitt/flooder), installed from the commit given in
`requirements.txt`:

    pip install -r requirements.txt

All commands below are run from the folder `flood-landmarks`. The option `-B` keeps Python from
writing cache files.

## Reproducing the figures from the stored results

    python -B code/covering.py --plot-only
    python -B code/measure.py --plot-only
    python -B code/quadratic.py figures

`quadratic.py figures` also prints the fitted log-log slopes and the check of Theorem 10 (iii).

## Recomputing the results

    python -B code/covering.py
    python -B code/measure.py
    python -B code/quadratic.py births --shape circle
    python -B code/quadratic.py required --shape circle

with `--shape` among `circle`, `ellipse`, `sphere`, `torus`. Every run overwrites its output
files. All random draws come from `numpy.random.default_rng` with fixed seeds, so a run
reproduces the stored CSV files, up to the rounding noted below.

Flood runs on a GPU when one is available and on the CPU otherwise. The results for the circle,
the ellipse and the sphere were computed on a CPU; those for the torus (120000 points, up to
4096 landmarks) on an NVIDIA Tesla T4 GPU, where the two scripts of the torus took about
1 h 40 min in total. On a test draw, the Flood diagrams computed on the GPU and on the CPU had
the same bars, with endpoints differing by at most 7e-8. The column `flood_seconds` records the
time of each Flood computation.

## Comparison with subsampling methods

`code/subsampling.py` compares Flood with random landmarks with the averages over subsamples of
Chazal et al. (2015), Cao and Monod (2022) and Blumberg et al. (2014), on real data. The
distances between diagrams are in `code/metrics.py`. The data are not included:

- Knot and Lock: `data/knot.ply` and `data/grayloc.ply` of
  [PD-subsample](https://github.com/YueqiCao/PD-subsample);
- magnetometer: the [UCI Daily and Sports Activities](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities)
  data set, extracted.

Reproducing the figures from the stored results:

    python -B code/subsampling.py figures

Recomputing the results:

    python -B code/subsampling.py run --dataset knot --data-dir path/to/PD-subsample/data
    python -B code/subsampling.py run --dataset mag_walking --data-dir path/to/uci

with `--dataset` among `knot`, `lock`, `mag_walking`, `mag_stepper`, `mag_crosstrainer`,
`mag_jumping`. The results were computed on one NVIDIA H100 NVL GPU and 48 CPU cores, one job per
dataset and value of n (option `--n`).

## General position on the circle and the sphere
The samples of the circle and the sphere are moved by less than NU = 1e-9 (code/common.py), uniformly in a ball, so that they are in general position. The quadratic results for the circle and the sphere were computed with this perturbation; covering.csv and measure.csv were computed before it was added, and rerunning them can differ only at the level of this perturbation.
