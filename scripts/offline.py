"""Use local copies of the two datasets that are not stored in this repo.

Imported by build_notebooks.py. If the folder in ML_CACHE holds AmesHousing.txt
and mnist.npz, they are used in place of a download. Without it, nothing changes
and the code downloads the data like any reader would.
"""

import os
from pathlib import Path

cache = Path(os.environ.get("ML_CACHE", "")) if os.environ.get("ML_CACHE") else None

if cache:
    import numpy as np
    import pandas as pd
    import sklearn.datasets as datasets
    from sklearn.utils import Bunch

    read_csv = pd.read_csv

    def local_read_csv(path, *args, **kwargs):
        if str(path).endswith("AmesHousing.txt"):
            path = cache / "AmesHousing.txt"
        return read_csv(path, *args, **kwargs)

    def local_openml(name, **kwargs):
        saved = np.load(cache / "mnist.npz")
        return Bunch(data=saved["X"].astype("int64"), target=saved["y"].astype(str).astype(object))

    def local_california(as_frame=False, **kwargs):
        frame = read_csv(Path(__file__).resolve().parent.parent / "data" / "california_housing.csv")
        return Bunch(frame=frame, data=frame.iloc[:, :-1], target=frame.iloc[:, -1])

    pd.read_csv = local_read_csv
    datasets.fetch_openml = local_openml
    datasets.fetch_california_housing = local_california
