import numpy as np
import pandas as pd

from finquant.returns import cumulative_returns
from finquant.type_utilities import type_validation


def test_float_dataframe_passes_type_validation():
    # On NumPy 2.3+, np.dtype("float64") == np.floating is False, so valid
    # float DataFrames were rejected with a TypeError.
    df = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]})
    type_validation(data=df)


def test_float_ndarray_passes_type_validation():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    type_validation(returns_df=pd.DataFrame(arr))


def test_cumulative_returns_accepts_float_dataframe():
    df = pd.DataFrame({"A": [10.0, 11.0, 12.0]})
    result = cumulative_returns(df)
    np.testing.assert_allclose(result["A"].to_numpy(), [0.0, 0.1, 0.2])
