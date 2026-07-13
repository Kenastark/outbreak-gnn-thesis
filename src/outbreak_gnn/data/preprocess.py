"""
Clean and align raw data into data/interim/ and data/processed/:
- resample to consistent time step
- align geographic keys (FIPS codes / state codes)
- handle missing values

TODO (Month 2).
"""


def preprocess(raw_dir: str = "data/raw", out_dir: str = "data/processed") -> None:
    raise NotImplementedError
