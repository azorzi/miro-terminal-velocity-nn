# Gas terminal velocity from MIRO/Rosetta data with neural networks

[![tests](https://github.com/azorzi/miro-terminal-velocity-nn/actions/workflows/tests.yml/badge.svg)](https://github.com/azorzi/miro-terminal-velocity-nn/actions/workflows/tests.yml)
[![DOI](https://img.shields.io/badge/DOI-10.1051%2F0004--6361%2F202039427-blue)](https://doi.org/10.1051/0004-6361/202039427)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.8%2B-blue)

Reference implementation of the retrieval described in:

> L. Rezac, **A. Zorzi**, P. Hartogh, O. Pinzón-Rodríguez, D. Marshall, N. Biver,
> D. Bockelée-Morvan, J. Crovisier, W. H. Ip, S. Gulkis, and the MIRO team,
> *Gas terminal velocity from MIRO/Rosetta data using neural network approach*,
> **A&A 648, A21 (2021)**,
> [doi:10.1051/0004-6361/202039427](https://doi.org/10.1051/0004-6361/202039427)

The paper (open access, CC BY 4.0) is included in [`paper/`](paper/).

## What problem this solves

The Microwave Instrument on the Rosetta Orbiter (MIRO) measured two rotational
transitions of water — o-H₂¹⁶O and o-H₂¹⁸O — in the coma of comet
67P/Churyumov-Gerasimenko. The velocity at which gas leaves the nucleus is
encoded in the Doppler shift of those lines.

Reading that shift off directly does not work. For most of the mission the
¹⁶O line is optically thick and its core is **saturated into a flat top**, so
the position of the intensity minimum is not a reliable estimator of the shift.
Classical optimal-estimation retrieval struggles too: it needs a matrix
inversion that becomes unstable when several parameters are only weakly
separable.

The approach here trains a small feed-forward network on ~2200 non-LTE
radiative-transfer simulations, so that it learns the mapping from *line shape*
to terminal velocity — including in the saturated regime — and then applies it
to the full MIRO nadir dataset from August 2014 to July 2016.

Headline results from the paper: retrievals land within 30 m/s of truth for 95%
(¹⁶O) and 96% (¹⁸O) of validation spectra — 30 m/s being about one MIRO spectral
channel, so essentially the calibration limit. The ¹⁸O line gives systematically
higher terminal velocities than ¹⁶O, by ~150 m/s on average near perihelion.

## Try it without any data

The MIRO observations and the non-LTE training set are not redistributed here
(see [`docs/DATA.md`](docs/DATA.md)). The demo instead generates toy saturated,
Doppler-shifted lines, trains the real network architecture on them, and
compares it against the line-minimum estimator:

```bash
pip install -r requirements.txt
python demo/synthetic_demo.py
```

Runs in about 10 seconds on a laptop CPU and writes
`figures/synthetic_demo.png`:

![synthetic demo](figures/synthetic_demo.png)

On this toy problem the network reaches **~37 m/s RMSE against 152 m/s** for the
line-minimum estimator — a 4× improvement, which is the qualitative point the
paper makes on real data. Runs are seeded, so the numbers reproduce exactly;
pass `--seed` to vary them.

The absolute values are not comparable to the published ones. The toy spectra
are deliberately harsher (1 K noise per channel, strongly degenerate flat cores)
and are not physical line profiles, so the demo shows that the method works, not
how well it works on MIRO data.

## Pipeline

```
                    non-LTE synthetic spectra          MIRO monthly netCDF
                    (~2200, both transitions)          (25 months, nadir)
                              |                                |
                              +----------------+---------------+
                                               v
                              scripts/train_inverse_nn.py
                        (50 independent train-and-predict runs)
                                               |
                                               v
                             {year}_{month}_H2O{iso}_samples.txt
                                               |
                                               v
                              scripts/aggregate_samples.py
                              (mean and sigma across runs)
                                               |
                                               v
                              {year}_{month}_H2O{iso}_vexp.txt
                                               |
                        both transitions ------+
                                               v
                            scripts/write_velocity_table.py
                     (pick the better line, assign a quality flag)
                                               |
                                               v
                                   table_data_vexp.txt
```

| Script | Purpose |
|---|---|
| [`scripts/train_inverse_nn.py`](scripts/train_inverse_nn.py) | **Main retrieval.** Trains on synthetic spectra, predicts velocity for measured spectra, one output row per (run, spectrum). |
| [`scripts/aggregate_samples.py`](scripts/aggregate_samples.py) | Collapses the runs into a mean velocity and its uncertainty. |
| [`scripts/write_velocity_table.py`](scripts/write_velocity_table.py) | Merges the two transitions and assigns quality flags 1–3. |
| [`scripts/forward_nn.py`](scripts/forward_nn.py) | Surrogate model in the opposite direction: atmosphere profiles → spectrum. |
| [`scripts/forward_nn_pca.py`](scripts/forward_nn_pca.py) | Same, predicting PCA coefficients instead of all ~320 channels. |
| [`scripts/pca_baseline.py`](scripts/pca_baseline.py) | Non-network cross-check: template shifting in a PCA basis. |
| [`scripts/make_figures.py`](scripts/make_figures.py) | Validation figures. |

Every script takes `--help`. The library code lives in [`miro_nn/`](miro_nn/) —
preprocessing, network definitions, I/O, and the interchangeable
[`backends/`](miro_nn/backends/).

### Running on real data

With data laid out as in [`docs/DATA.md`](docs/DATA.md):

```bash
python scripts/train_inverse_nn.py --isotope 16 --months 2015-Aug
python scripts/aggregate_samples.py --isotope 16 --months 2015-Aug
python scripts/write_velocity_table.py --months 2015-Aug
```

A full month at paper settings is 50 runs × 500 epochs, so budget tens of
minutes per month per transition on CPU. Use `--n-samples 3 --epochs 50` for a
quick check first.

Why the retrieval is repeated 50 times: each run draws a fresh 80/20 split of
the training set and a fresh noise realization, so the spread of predictions for
a given measured spectrum *is* the retrieval uncertainty. Training once and
predicting 50 times would return the same answer 50 times and report zero error.

## Method notes

**Input representation.** Each spectrum is regridded onto a common velocity
axis, restricted to its line core (the channels within a given fraction of
peak-to-peak depth of the minimum), rescaled to `[-1, 0]`, and zeroed outside
that window. Discarding the absolute intensity scale is deliberate: it carries
production rate, not velocity. The core window is always measured on the
noise-free profile and then applied to the noisy one, so noise perturbs values
inside the window without moving the window itself.

**Architecture.** Four layers (input, two hidden ×28, linear output), MSE loss,
Adam — 5,657 parameters. Small on purpose: the input is ~171 channels of a smooth
profile with one degree of freedom that matters, and a larger network mostly
memorizes noise.

**Choosing between the transitions.** The ¹⁸O line is optically thinner and
tracks the Doppler shift more directly, so it is preferred whenever it is
strong enough to be well measured (line area > 4.5 K km/s and not
noise-dominated). Otherwise the ¹⁶O line is used, flagged by its own retrieval
scatter. See `classify()` in
[`scripts/write_velocity_table.py`](scripts/write_velocity_table.py).

## Backends: PyTorch or Keras

The networks are small dense regressors, so nothing about the science depends on
the framework. Both are implemented behind one interface and are interchangeable
per invocation:

```bash
python scripts/train_inverse_nn.py --isotope 16          # PyTorch (default)
python scripts/train_inverse_nn.py --isotope 16 --backend keras
```

`MIRO_NN_BACKEND=keras` sets the default globally. `--device` selects the torch
device (`auto`, `cpu`, `cuda`, `mps`); `auto` resolves to CUDA when present and
CPU otherwise — with a few thousand parameters, Apple's MPS dispatch overhead
outweighs the parallelism, so CPU is genuinely faster here.

To keep the two honestly comparable, the PyTorch backend matches Keras' defaults
rather than accepting PyTorch's: N(0, 0.05) initialization on the first layer and
Glorot uniform after, zero biases, and Adam with `eps=1e-7` instead of `1e-8`.
`tests/test_backends.py` asserts both reach comparable accuracy, so a porting
slip — wrong activation, missing bias, mismatched learning rate — fails the
build. On the demo they land within ~1 m/s of each other, and PyTorch is about
30% faster on CPU.

Model files record their backend by extension: `.pt` for PyTorch, `.keras`/`.h5`
for Keras. `load_model()` infers it, and saving through the wrong extension is
an error rather than a silent corruption.

Keras itself is a standalone multi-backend library (TensorFlow, JAX or PyTorch);
this code uses only the API surface common to Keras 2.11+ and Keras 3.

## Install

```bash
pip install -r requirements.txt          # PyTorch backend
pip install -e '.[keras]'                # add the optional Keras backend
```

`pip install -e .` lets you import `miro_nn` from anywhere; the scripts add the
repository root to `sys.path` themselves, so it is not required.

**Verified on** Python 3.8.5 / macOS with torch 2.2.2 and keras 2.11.0 (both
backends, full suite and demo), and in CI on Python 3.10 and 3.12 with current
torch 2.x and keras 3.12 / TensorFlow 2.21.

## Tests

```bash
python -m unittest discover -s tests -t .
```

48 tests, about 20 seconds with both backends installed.

| File | Covers |
|---|---|
| `tests/test_utils.py` | Numerical helpers: smoothing, core windowing, normalization, integration, I/O. |
| `tests/test_backends.py` | The backend contract, seeding, save/load round trips, and cross-backend accuracy agreement. Backends whose framework is absent are skipped, not failed. |
| `tests/test_pipeline.py` | Generates a miniature stand-in dataset and runs all three production stages end to end, checking every intermediate file format. |

That integration test is also the only automated check on the reconstructed
netCDF reader — see below.

## Caveats worth reading before trusting output

* **The netCDF reader is a reconstruction.** The original `read_miro_avg_netcdf`
  module was private to MPS and was not archived with the scripts, and no `.nc`
  file survived either. [`miro_nn/miro_io.py`](miro_nn/miro_io.py) reimplements
  the interface the pipeline consumes, but the mapping onto netCDF variable
  *names* is guesswork driven by an alias table. Run
  `python -m miro_nn.miro_io yourfile.nc` to dump what your files actually
  contain and extend `VARIABLE_ALIASES` accordingly. It fails loudly rather than
  reading the wrong array.
* **`pca_baseline.py` carries an unexplained constant.** `CHANNEL_OFFSET = 20`
  shifts every result by a fixed amount and has no derivation attached in the
  original code. Re-derive it against a case of known velocity before using that
  baseline quantitatively.
* **No trained models are distributed.** Everything trains from scratch.
* Bugs fixed and behaviour changed relative to the original scripts are itemised
  in [`docs/CHANGES.md`](docs/CHANGES.md) — worth a look if you are comparing
  against published numbers.

## Citing

Please cite the paper (see [`CITATION.cff`](CITATION.cff)). If you use this code
specifically, a link to this repository is appreciated.

## Authorship and license

The analysis was carried out at the Max-Planck-Institut für
Sonnensystemforschung. The scripts are co-authored: the PCA template-shifting
baseline is substantially L. Rezac's work, and the retrieval pipeline was
developed jointly. This repository is a cleaned-up, documented, and tested
version prepared by A. Zorzi.

Code is released under the [MIT License](LICENSE). The paper in `paper/` is
© L. Rezac et al. 2021, published by EDP Sciences under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and redistributed here
under those terms. MIRO data are the property of the instrument team and ESA;
see [`docs/DATA.md`](docs/DATA.md).
