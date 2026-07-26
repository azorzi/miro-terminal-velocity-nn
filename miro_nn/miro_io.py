"""Reader for the monthly averaged MIRO netCDF files.

**Reconstruction notice.** The original reader (``read_miro_avg_netcdf.py``,
class ``readNCavg``) was a private MPS module that was not archived alongside
the analysis scripts, and no ``.nc`` file survived either. This module
reimplements the *interface* the pipeline consumes -- the attribute names and
array shapes below are exactly what the original scripts used -- but the
mapping onto netCDF variable names is a best-effort guess driven by
`VARIABLE_ALIASES`.

If you have the MIRO level-2 files, run::

    python -m miro_nn.miro_io path/to/2015-Aug.nc

to dump the variables actually present, then extend `VARIABLE_ALIASES` (or pass
an explicit mapping) so the names line up. Until then every script that touches
measured data will fail with a clear message rather than silently reading the
wrong array.

MIRO data are archived in ESA's Planetary Science Archive; see docs/DATA.md.
"""

import sys

import numpy as np

from . import PERIHELION

# Candidate netCDF variable names for each attribute the pipeline needs, tried
# in order. Extend these lists to match your own files.
VARIABLE_ALIASES = {
    "x16": ["x16", "vel16", "velocity16", "v16", "doppler_velocity_16"],
    "y16": ["y16", "tb16", "spec16", "spectra16", "brightness_temperature_16"],
    "x18": ["x18", "vel18", "velocity18", "v18", "doppler_velocity_18"],
    "y18": ["y18", "tb18", "spec18", "spectra18", "brightness_temperature_18"],
    "date": ["date", "time", "utc", "datetime", "obs_time"],
    "tdelta": ["tdelta", "delta_t", "dt_perihelion", "days_from_perihelion"],
}


class readNCavg:
    """Monthly average of MIRO nadir spectra.

    Parameters
    ----------
    path : str
        Path to a monthly netCDF file, e.g. ``2015-Aug.nc``.
    aliases : dict, optional
        Overrides for `VARIABLE_ALIASES`.

    Attributes
    ----------
    x16, x18 : ndarray, shape (n_channels,)
        Doppler velocity axis [km/s] for each transition. The 16 and 18 lines
        are recorded on different channel grids.
    y16, y18 : ndarray, shape (n_spectra, n_channels)
        Brightness temperature [K], one row per averaged spectrum.
    date_dt : ndarray of datetime64[s], shape (n_spectra,)
        Observation midpoint of each averaged spectrum.
    tdelta : ndarray, shape (n_spectra,)
        Days relative to perihelion (2015-08-13); negative before. Computed
        from `date_dt` when the file does not store it.
    """

    def __init__(self, path, aliases=None):
        try:
            from netCDF4 import Dataset
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "reading MIRO data requires netCDF4: pip install netCDF4"
            ) from exc

        self.path = str(path)
        lookup = dict(VARIABLE_ALIASES)
        if aliases:
            lookup.update(aliases)

        with Dataset(self.path) as ds:
            present = list(ds.variables)
            get = lambda key: _first_present(ds, lookup[key], key, present, self.path)

            self.x16 = np.asarray(get("x16")[:], dtype=float)
            self.x18 = np.asarray(get("x18")[:], dtype=float)
            self.y16 = np.atleast_2d(np.asarray(get("y16")[:], dtype=float))
            self.y18 = np.atleast_2d(np.asarray(get("y18")[:], dtype=float))
            raw_date = get("date")[:]

            try:
                self.tdelta = np.asarray(get("tdelta")[:], dtype=float)
            except KeyError:
                self.tdelta = None

        self.date_dt = _to_datetime64(raw_date)
        if self.tdelta is None:
            self.tdelta = _days_from_perihelion(self.date_dt)

        self._validate()

    def _validate(self):
        for iso in ("16", "18"):
            x = getattr(self, f"x{iso}")
            y = getattr(self, f"y{iso}")
            if y.shape[1] != x.shape[0]:
                raise ValueError(
                    f"{self.path}: y{iso} has {y.shape[1]} channels but x{iso} "
                    f"has {x.shape[0]}. Check VARIABLE_ALIASES -- the velocity "
                    "axis and spectra may be crossed between transitions."
                )
        if self.y16.shape[0] != self.y18.shape[0]:
            raise ValueError(
                f"{self.path}: {self.y16.shape[0]} spectra for the 16 line but "
                f"{self.y18.shape[0]} for the 18 line. The pipeline pairs them "
                "by row index and requires equal counts."
            )
        if len(self.date_dt) != self.y16.shape[0]:
            raise ValueError(
                f"{self.path}: {len(self.date_dt)} timestamps for "
                f"{self.y16.shape[0]} spectra."
            )

    def __len__(self):
        return self.y16.shape[0]

    def __repr__(self):
        return f"<readNCavg {self.path!r}: {len(self)} spectra>"


def _first_present(ds, candidates, key, present, path):
    for name in candidates:
        if name in ds.variables:
            return ds.variables[name]
    raise KeyError(
        f"{path}: no variable for {key!r}. Tried {candidates}. "
        f"File contains {present}. Extend miro_nn.miro_io.VARIABLE_ALIASES."
    )


def _to_datetime64(raw):
    """Coerce a netCDF time variable into datetime64[s].

    Handles the three encodings found in the wild: real datetime objects (as
    returned by netCDF4's CF decoding), whole ISO-8601 strings, and the classic
    CF character-array layout where a string of length L is stored as an
    ``(n_records, L)`` array of single characters.
    """
    arr = np.asarray(raw)

    if arr.dtype.kind == "M":
        return arr.astype("datetime64[s]")

    if arr.dtype.kind in "SU":
        if arr.ndim > 1:
            # Character array: join each row back into one string.
            joined = [
                b"".join(np.char.encode(row.astype("U1")).tolist()).decode()
                if row.dtype.kind == "U"
                else b"".join(row.tolist()).decode()
                for row in arr.reshape(arr.shape[0], -1)
            ]
        else:
            joined = [
                v.decode() if isinstance(v, bytes) else str(v) for v in arr.ravel()
            ]
        return np.array(
            [_parse_timestamp(s) for s in joined], dtype="datetime64[s]"
        )

    if arr.dtype.kind == "O":
        # netCDF4 hands back cftime/datetime objects when units are decoded.
        return np.array(
            [np.datetime64(v.isoformat()[:19]) for v in arr.ravel()],
            dtype="datetime64[s]",
        )

    # Numeric fallback: seconds since the Unix epoch.
    return np.array(
        [np.datetime64(int(v), "s") for v in arr.ravel()], dtype="datetime64[s]"
    )


def _parse_timestamp(text):
    text = text.strip().rstrip("\x00").strip()
    if not text:
        raise ValueError("empty timestamp in time variable")
    return np.datetime64(text.replace(" ", "T"))


def _days_from_perihelion(dates):
    ref = np.datetime64(PERIHELION + "T00:00:00")
    return (dates - ref) / np.timedelta64(1, "D")


def _dump(path):
    """Print the variables in a netCDF file, to help fill in VARIABLE_ALIASES."""
    from netCDF4 import Dataset

    with Dataset(path) as ds:
        print(f"{path}\n{'-' * len(path)}")
        print("dimensions:")
        for name, dim in ds.dimensions.items():
            print(f"  {name} = {len(dim)}")
        print("variables:")
        for name, var in ds.variables.items():
            units = getattr(var, "units", "")
            print(f"  {name:<28} {str(var.dtype):<10} {var.shape} {units}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m miro_nn.miro_io <file.nc>")
    _dump(sys.argv[1])
