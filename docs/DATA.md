# Data

No observational data is redistributed in this repository. MIRO data belong to
the instrument team and ESA, and the non-LTE training set is the output of a
radiative-transfer code that is not part of this work. This document records
what the scripts expect, precisely enough to reproduce the layout.

## Where to obtain the data

**MIRO observations.** Archived in ESA's Planetary Science Archive:
<https://archives.esac.esa.int/psa/>, under Rosetta → MIRO. The pipeline does not
consume raw PSA products directly — it reads *monthly averages of nadir-geometry
spectra* prepared by the MIRO team (see paper Sect. 2). Reproducing those
averages from PSA level-2 products, or requesting them, requires contacting the
instrument team.

**Non-LTE training spectra.** Computed for the paper with the MPS radiative
transfer code for ~2200 model atmospheres spanning ranges of column density,
kinetic temperature and expansion-velocity profile. Not publicly archived;
contact the authors (rezac@mps.mpg.de).

## Expected layout

Defaults assume the following; every path is overridable on the command line.

```
data/
├── miro/
│   ├── 2014-Aug.nc  ...  2016-Aug.nc      monthly averaged spectra (25 files)
├── fwd_olga_all_16/
│   └── *_*_{velocity_m_s}_*.data          synthetic spectra, 16 line training
├── fwd_olga_all_18/
│   └── *_*_{velocity_m_s}_*.data          synthetic spectra, 18 line training
├── zinpALI*/                              forward-model experiments only
│   ├── *atmosphere.data                   input atmospheric profiles
│   └── *150_.data                          the spectrum each one produces
├── measured_2015-07-10T00_51_51.dat       defines the common velocity grid
└── z2                                      list file for pca_baseline.py
```

## File formats

### Monthly netCDF (`data/miro/{YYYY}-{Mon}.nc`)

Read by `miro_nn.miro_io.readNCavg`. **The variable names below are a
reconstruction** — the original reader was not archived. Run

```bash
python -m miro_nn.miro_io data/miro/2015-Aug.nc
```

to list what your files actually contain, then extend `VARIABLE_ALIASES` in
[`../miro_nn/miro_io.py`](../miro_nn/miro_io.py).

| Attribute | Shape | Meaning |
|---|---|---|
| `x16`, `x18` | `(n_channels,)` | Doppler velocity axis [km/s]. The two transitions have **different** channel grids. |
| `y16`, `y18` | `(n_spectra, n_channels)` | Brightness temperature [K], one row per averaged spectrum. |
| `date_dt` | `(n_spectra,)` | Observation midpoint. ISO-8601 strings, CF character arrays, decoded datetimes and epoch seconds are all accepted. |
| `tdelta` | `(n_spectra,)` | Days from perihelion (2015-08-13), negative before. Computed from `date_dt` if absent. |

The reader requires `y16` and `y18` to have the same number of rows: the
pipeline pairs the two transitions by row index.

### Synthetic training spectra (`*.data`)

One header line, then two whitespace-separated columns — velocity [km/s] and
brightness temperature [K]. Both transitions are concatenated in one file: the
first 320 rows are the 16 line, the remainder the 18 line
(`miro_nn.preprocess.CHANNEL_SPLIT`).

The true terminal velocity is encoded in the **third underscore-separated field
of the basename**, in m/s, and is negated on read
(`miro_nn.preprocess.velocity_from_filename`). So `spec_syn_750_0001.data` means
−0.750 km/s. Adjust the `field` argument if your naming differs.

### Reference spectrum (`measured_*.dat`)

Two columns, no header. The first 171 rows carry the 16-line velocity grid, the
remainder the 18-line grid. Only the velocity column is used: it defines the
axis that every synthetic and measured spectrum is interpolated onto, so that
the network always sees the same channels.

### Forward-model pairs (`zinpALI*/`)

Used only by `forward_nn.py` and `forward_nn_pca.py`. Each
`*atmosphere.data` has one header line and eight columns:

```
index  ra  rb  db  vr  tk  te  h2o
```

Of these the pipeline uses `vr` (radial velocity), `tk` (kinetic temperature)
and `h2o` (water number density, used as log₁₀); the terminal velocity is taken
as `vr[-1]`. Each atmosphere file is paired with the spectrum file whose name is
identical except that the trailing `atmosphere.data` is replaced by `150_.data`.

Here the velocity in the filename is the **fourth** underscore-separated field,
not the third — the two synthetic sets were generated with different naming
conventions, which is why `velocity_from_filename` takes a `field` argument.

### `z2`

Plain text; the first whitespace-separated field of each line is the path to a
synthetic spectrum in the two-block format read by
`miro_nn.utils.read_miro_2col` (16 block, blank line, 18 block). Used to build
the PCA basis in `pca_baseline.py`.

## Outputs

Written to `output_files/` (and `output_PCA/`) by default.

| File | Columns |
|---|---|
| `{year}_{month}_H2O{iso}_samples.txt` | `SAMPLE  INDEX  VEXP` — one row per (run, spectrum) |
| `{year}_{month}_H2O{iso}_vexp.txt` | `INDEX  VEXP  SIGMA` — averaged over runs |
| `table_data_vexp.txt` | `INDEX  TIME  DELTA_T  VEXP  SIGMA  FLAG  LINE` |
| `PCA_results_{month}_h2o{iso}.txt` | `INDEX  VELOCITY` |

The first two match the original scripts' formats exactly, so existing
intermediate files remain readable. `table_data_vexp.txt` gains a `LINE` column
recording which transition was quoted — see [CHANGES.md](CHANGES.md).

## Testing without data

`tests/fixtures.py` generates a miniature dataset in all of the above formats
from the toy spectrum generator, which is how `tests/test_pipeline.py` exercises
the pipeline end to end. It is a useful template if you need to adapt the
readers to a different layout.
