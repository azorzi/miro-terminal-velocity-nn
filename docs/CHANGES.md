# Changes relative to the original scripts

The original analysis scripts (2020, as used for the paper) were reorganised
into this repository in 2026. This file records everything that changed, so that
any difference from published numbers can be traced.

## File mapping

| Original | Now |
|---|---|
| `iter_nn_v4 2.py` | `scripts/train_inverse_nn.py` |
| `sample_nn 2.py` | *removed* — byte-identical to `iter_nn_v4 2.py` apart from the placement of one `fileout.close()` |
| `data_error_NN 2.py` | `scripts/aggregate_samples.py` |
| `write_data_table_NN 2.py` | `scripts/write_velocity_table.py` |
| `big_table_NN.py` | *merged* into `write_velocity_table.py` |
| `plot_samples_NN 2.py` | *merged* into `write_velocity_table.py` |
| `nn_fwd 2.py` | `scripts/forward_nn.py` |
| `nn_pca_fwd 2.py` | `scripts/forward_nn_pca.py` |
| `ppca 2.py` | `scripts/pca_baseline.py` |
| `scatterplot_NN 2.py` | `scripts/make_figures.py` |
| — | `miro_nn/` (library), `demo/`, `tests/`, `docs/` |

`big_table_NN.py`, `plot_samples_NN 2.py` and `write_data_table_NN 2.py` were
three drafts of the same merge-and-flag step at different stages of completion.
`write_data_table_NN 2.py` was the only one with the syntax error fixed, so its
logic is the one that survived; the other two contributed the all-months loop.

## Bugs fixed

These were defects in the original code, not stylistic choices.

1. **Syntax errors.** `big_table_NN.py:63` and `plot_samples_NN 2.py:51` used the
   C operator `&&`, which does not parse in Python. Neither file could run at
   all. Now `and` on scalars.

2. **`NameError` in the table writers.** Both wrote `str(date_dt)`, but the
   variable in scope was `date`. Would have crashed on the first row.

3. **Unbound and stale flag variables.** `big_table_NN.py:63` had no `else`
   branch, so `vexp_print`, `sigma_print` and `flag` were undefined for the first
   spectrum that failed the line-area test, and silently carried the *previous*
   spectrum's values for every one after that. `flag = 3` was unreachable. The
   decision tree is now total and unit-tested (`classify()`).

4. **Missing column separator.** `write_data_table_NN 2.py:77` built its output
   line as `str(date) + '%.3f...'` with no tab, running the timestamp into the
   Δt column. Now separated, and asserted in `tests/test_pipeline.py`.

5. **Train/test scaling inconsistency in the forward models.** `nn_fwd 2.py` and
   `nn_pca_fwd 2.py` normalised the terminal-velocity input feature against the
   velocity range of the *training* set for training data but against the *test*
   set's own range for test data, so the model was fed a differently-scaled
   feature at prediction time. Both splits now use the training range.

6. **Mismatched counters in the PCA forward model.** `nn_pca_fwd 2.py:290` used
   `z_vel[i]` — the *training* velocity array — while looping over test spectra,
   so the reported test-set line-centre errors were meaningless (and would have
   raised `IndexError` had the test set been larger than the training set).
   `velocity_shift()` now compares target against reconstruction directly.

7. **Unreachable figure.** `scatterplot_NN 2.py:145` had a bare `exit(1)` between
   the second and third plotting blocks, so the isotope-difference figure never
   ran. Each figure is now a separate selectable function.

8. **Plot of an emptied array.** `iter_nn_v4 2.py:456` scattered `Y_test` after it
   had been reset to `[]` ~170 lines earlier, silently plotting nothing.

9. **Miscounted percentage.** `iter_nn_v4 2.py:168` printed a raw count out of 5
   spectra labelled as a percentage.

10. **Off-by-one in the diagnostic grid.** `iter_nn_v4 2.py:429` indexed
    `uncorrect[-i]`, which for `i = 0` yields the *first* element and then walks
    backwards, duplicating one entry and skipping another.

## Behaviour changed deliberately

1. **The retrieval retrains on every run by default.** This is the most
   consequential change. `iter_nn_v4 2.py` shipped with its `load` flag set to
   reuse a saved model and its `model.save(...)` call commented out. In that
   configuration the 50 repetitions all predict from one fixed model on fixed
   measured spectra, so they return *identical* values and the sigma computed by
   `data_error_NN 2.py` collapses to zero. The paper states that "the uncertainty
   in NN outputs is estimated by performing 50 complete runs", so the published
   numbers must have come from the retraining configuration. `--mode bootstrap`
   (default) retrains each run; `--mode single` reproduces the shipped
   behaviour, and `aggregate_samples.py` now warns when it sees a single sample.

   As shipped the script also could not bootstrap itself: it required a
   pre-trained `.h5` that the commented-out save call never produced.

2. **`LINE` column added to the merged table.** The original six columns left the
   quoted transition ambiguous — flags 1 and 2 can arise from either branch of
   the decision tree. The other output formats are unchanged.

3. **`write_velocity_table.py` processes all months.** The canonical draft had
   `file_names = ['2015-Mar.nc']` hardcoded on the line after the full list,
   overriding it. Use `--months` to restrict.

4. **Blocking plots removed.** `ppca 2.py` called `plt.show()` inside a
   per-spectrum loop, opening a window that had to be dismissed for every
   spectrum, and `fitpca` did the same for every objective-function evaluation.
   Figures are now written to disk, and the per-spectrum figure is opt-in via
   `--plots`.

5. **Model overwriting is now explicit.** The original carried a comment warning
   that running with the wrong flag would overwrite the trained model. Saving
   refuses to clobber an existing file without `--overwrite`.

6. **Hardcoded parameters became command-line arguments.** Isotope, months,
   paths, epochs, batch size, sample count and noise level were all edited in
   place between runs.

7. **Runs are reproducible.** Nothing was seeded originally, so no run could be
   repeated. `--seed` now goes through `keras.utils.set_random_seed`, which seeds
   the backend generator as well as NumPy's -- seeding NumPy alone is not enough,
   because the initial network weights come from the backend and two runs would
   still train different models.

## PyTorch port (2026)

The framework was made a swappable implementation detail rather than a hard
dependency, with PyTorch as the default.

* `miro_nn/models.py` is now a backend-agnostic facade. The concrete
  implementations live in `miro_nn/backends/torch_backend.py` and
  `keras_backend.py`, selected with `--backend` or `MIRO_NN_BACKEND`. Backend
  modules are imported lazily, so one framework installed is enough.
* The PyTorch backend presents a Keras-shaped interface (`fit`, `predict`,
  `summary`, `save`) so the pipeline scripts are unchanged apart from passing the
  backend through.
* **Keras defaults were matched deliberately**, not left at PyTorch's own, so a
  backend switch does not quietly change the model: N(0, 0.05) initialization on
  the first layer and Glorot uniform after, zero biases, Adam with `eps=1e-7`
  rather than `1e-8`, mean-reduction MSE, and per-epoch batch shuffling.
* `--device` selects the torch device. `auto` resolves to CUDA when available and
  CPU otherwise, deliberately *not* to Apple MPS: at a few thousand parameters
  the per-kernel dispatch overhead there exceeds the gain.
* Model files identify their backend by extension -- `.pt` for PyTorch,
  `.keras`/`.h5` for Keras. `load_model()` infers it; saving through the wrong
  extension raises `TypeError` rather than silently writing a broken file.
* `tests/test_backends.py` (26 tests) pins the contract: interface, output
  shapes, loss actually decreasing, reproducibility under a seed, save/load round
  trips, parameter-count parity, and cross-backend accuracy agreement. On the
  demo the two land within ~1 m/s of each other, with PyTorch about 30% faster
  on CPU.
* Keras moved to an optional extra (`pip install -e '.[keras]'`). CI installs
  both and runs the whole suite plus the demo on each.

## API modernisation

* `scipy.integrate.simps(y, x, even='first')` → `simpson(y, x=x)`. Both the old
  name and the `even` keyword were removed in SciPy 1.14. On the odd-length MIRO
  channel grid the two agree exactly; on an even-length grid they can differ in
  the final interval.
* `from keras.optimizers import SGD`, `from keras.utils import plot_model` —
  both moved in Keras 3. Now `keras.optimizers.Adam` accessed through the
  top-level namespace.
* `Dense(..., input_dim=n)` → an explicit `keras.Input(shape=(n,))` layer.
* Model persistence goes through `keras.models.save_model` / `load_model`,
  which exist in both Keras 2.11 and Keras 3, with `.keras` and legacy `.h5`
  both supported.
* `atpy` removed. It is an abandoned Python-2-era package, and its only use in
  `scatterplot_NN 2.py` was already commented out.
* Unused imports removed throughout: `astropy.modeling`,
  `sklearn.metrics.accuracy_score`, `keras.layers.Flatten`, `Dropout`,
  `regularizers` (imported twice in five files), `math`, `matplotlib.cm`.

## Reconstructed modules

Two modules the scripts imported were private and not archived with them. Both
have been reimplemented against the interface the call sites require. Neither is
verified against real data.

* `read_miro_avg_netcdf.readNCavg` → [`miro_nn/miro_io.py`](../miro_nn/miro_io.py).
  Attribute names and shapes are certain (they are used throughout the original
  scripts); the mapping onto netCDF variable names is guesswork behind an alias
  table. Validated only against the synthetic fixtures.
* `routines_andrea.smooth_box`, `read_miro_2col` →
  [`miro_nn/utils.py`](../miro_nn/utils.py). `smooth_box` is a length-preserving
  boxcar; length preservation is forced by the call sites, which index the
  smoothed array with channel cuts taken from the unsmoothed one.
  `read_miro_2col` was imported by four scripts but never actually called, so its
  behaviour is inferred from the equivalent inline parser in `ppca 2.py`.

## Known issue carried forward

`CHANNEL_OFFSET = 20` in `pca_baseline.py` (originally
`res.x = int(res.x) + 20` in `fitpca`, with `+44` and `+22` in adjacent comments)
adds a fixed channel shift to every fitted velocity and has no derivation in the
original code. It is preserved so results match the original, but it is flagged
in the module docstring and should be re-derived against a case of known velocity
before the baseline is used quantitatively.
