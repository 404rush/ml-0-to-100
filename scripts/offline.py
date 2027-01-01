"""Use local copies of two datasets in place of a download.

Imported by build_notebooks.py. If ML_CACHE is set to a folder that holds
AmesHousing.txt, that file and data/california_housing.csv are used. Without it,
nothing changes and the code downloads the data like any reader would.

MNIST always goes through the real fetch_openml, because its reader depends on the
pandas version. scikit-learn keeps its own copy after the first download.
"""

import os
from pathlib import Path

cache = Path(os.environ.get("ML_CACHE", "")) if os.environ.get("ML_CACHE") else None

if cache:
    import pandas as pd
    import sklearn.datasets as datasets
    from sklearn.utils import Bunch

    read_csv = pd.read_csv

    def local_read_csv(path, *args, **kwargs):
        if str(path).endswith("AmesHousing.txt"):
            path = cache / "AmesHousing.txt"
        return read_csv(path, *args, **kwargs)

    def local_california(as_frame=False, **kwargs):
        frame = read_csv(Path(__file__).resolve().parent.parent / "data" / "california_housing.csv")
        return Bunch(frame=frame, data=frame.iloc[:, :-1], target=frame.iloc[:, -1])

    pd.read_csv = local_read_csv
    datasets.fetch_california_housing = local_california
