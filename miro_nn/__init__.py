"""Neural-network retrieval of cometary gas terminal velocity from MIRO spectra.

Reference implementation for Rezac, Zorzi, Hartogh et al. (2021),
A&A 648, A21, doi:10.1051/0004-6361/202039427.
"""

__version__ = "1.0.0"

# Perihelion of 67P/Churyumov-Gerasimenko during the Rosetta mission.
PERIHELION = "2015-08-13"

# The two ortho-water transitions measured by MIRO, identified throughout the
# code by the oxygen isotope number.
ISOTOPES = ("16", "18")

# The 25 monthly files covering the Rosetta escort phase analysed in the paper.
ALL_MONTHS = (
    "2014-Aug", "2014-Sep", "2014-Oct", "2014-Nov", "2014-Dec",
    "2015-Jan", "2015-Feb", "2015-Mar", "2015-Apr", "2015-May", "2015-Jun",
    "2015-Jul", "2015-Aug", "2015-Sep", "2015-Oct", "2015-Nov", "2015-Dec",
    "2016-Jan", "2016-Feb", "2016-Mar", "2016-Apr", "2016-May", "2016-Jun",
    "2016-Jul", "2016-Aug",
)

# A retrieval is counted as correct when it lands within 30 m/s of the reference
# value. This is not arbitrary: it is roughly the uncertainty in MIRO's
# frequency-grid calibration, i.e. the width of a single spectral channel
# (25 m/s), so it is the finest distinction the data can support (paper Sect. 4).
TOLERANCE = 0.03
