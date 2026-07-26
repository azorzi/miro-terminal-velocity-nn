"""Generate a miniature stand-in for the MIRO dataset.

Enough of the real directory layout and file formats to drive the whole
pipeline in a few seconds: a monthly netCDF of "measured" spectra, forward-model
training spectra for both transitions, and the reference observation that
defines the common velocity grid. The contents are synthetic (see
``miro_nn.synthetic``), so nothing here reproduces real cometary physics -- the
point is to exercise the plumbing and the file formats.
"""

import os

import numpy as np

from miro_nn import synthetic

# Channel counts. The 16 line occupies the first N_REF_16 rows of the reference
# file and the first CHANNEL_SPLIT rows of each forward-model file.
N_REF_16, N_REF_18 = 171, 120
N_SYN_16, N_SYN_18 = 320, 200
N_NATIVE_16, N_NATIVE_18 = 200, 150


def _axis(n, lo=-3.0, hi=1.0):
    return np.linspace(lo, hi, n)


def write_reference_spectrum(path, rng):
    """The observation whose channel grid everything is regridded onto."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.concatenate([_axis(N_REF_16), _axis(N_REF_18)])
    y = np.concatenate([
        synthetic.synthetic_spectrum(_axis(N_REF_16), -0.6, rng)[1],
        synthetic.synthetic_spectrum(_axis(N_REF_18), -0.6, rng)[1],
    ])
    np.savetxt(path, np.column_stack([x, y]), fmt="%.6f")
    return path


def write_training_spectra(directory, n_files, rng):
    """Forward-model spectra, both transitions concatenated per file.

    The true velocity in m/s goes in the third underscore-separated field of the
    basename, which is where ``preprocess.velocity_from_filename`` looks.
    """
    os.makedirs(directory, exist_ok=True)
    x16, x18 = _axis(N_SYN_16), _axis(N_SYN_18)
    paths = []

    for i in range(n_files):
        v = rng.uniform(*synthetic.VELOCITY_RANGE)
        y = np.concatenate([
            synthetic.synthetic_spectrum(x16, v, rng, noise=0.0)[0],
            synthetic.synthetic_spectrum(x18, v, rng, noise=0.0)[0],
        ])
        path = os.path.join(directory, f"spec_syn_{abs(v) * 1000:.0f}_{i:04d}.data")
        with open(path, "w") as fh:
            fh.write("# velocity[km/s]  Tb[K]\n")
            np.savetxt(fh, np.column_stack([np.concatenate([x16, x18]), y]),
                       fmt="%.6f")
        paths.append(path)
    return paths


def write_monthly_netcdf(path, n_spectra, rng):
    """A month of "measured" spectra in the layout ``readNCavg`` expects."""
    from netCDF4 import Dataset

    os.makedirs(os.path.dirname(path), exist_ok=True)
    x16, x18 = _axis(N_NATIVE_16), _axis(N_NATIVE_18)

    y16 = np.empty((n_spectra, N_NATIVE_16))
    y18 = np.empty((n_spectra, N_NATIVE_18))
    for i in range(n_spectra):
        v = rng.uniform(*synthetic.VELOCITY_RANGE)
        y16[i] = synthetic.synthetic_spectrum(x16, v, rng)[1]
        y18[i] = synthetic.synthetic_spectrum(x18, v, rng)[1]

    dates = np.array(
        [f"2015-08-{1 + i:02d}T12:00:00" for i in range(n_spectra)], dtype="S19"
    )

    with Dataset(path, "w") as ds:
        ds.createDimension("channel16", N_NATIVE_16)
        ds.createDimension("channel18", N_NATIVE_18)
        ds.createDimension("spectrum", n_spectra)
        ds.createDimension("datelen", 19)

        ds.createVariable("x16", "f8", ("channel16",))[:] = x16
        ds.createVariable("x18", "f8", ("channel18",))[:] = x18
        ds.createVariable("y16", "f8", ("spectrum", "channel16"))[:] = y16
        ds.createVariable("y18", "f8", ("spectrum", "channel18"))[:] = y18
        ds.createVariable("date", "S1", ("spectrum", "datelen"))[:] = (
            dates.view("S1").reshape(n_spectra, 19)
        )
    return path


def build(root, n_train=40, n_spectra=8, seed=0):
    """Create a complete miniature dataset under `root`.

    Returns a dict of the paths the scripts need.
    """
    rng = np.random.default_rng(seed)
    return {
        "reference": write_reference_spectrum(
            os.path.join(root, "measured_reference.dat"), rng
        ),
        "train_16": os.path.dirname(
            write_training_spectra(os.path.join(root, "fwd_olga_all_16"), n_train, rng)[0]
        ),
        "train_18": os.path.dirname(
            write_training_spectra(os.path.join(root, "fwd_olga_all_18"), n_train, rng)[0]
        ),
        "miro_dir": os.path.dirname(
            write_monthly_netcdf(os.path.join(root, "miro", "2015-Aug.nc"),
                                 n_spectra, rng)
        ),
    }
