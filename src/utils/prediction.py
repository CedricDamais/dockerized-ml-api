import pandas as pd
from typing import Any


def predict_house_price(model: Any, size: int, nb_rooms: int, garden: int) -> float:
    """Return a single house price prediction from the provided model.

    Parameters
    ----------
    model : Any
        A scikit-learn-like model with a `predict` method.
    size : int
        House size in square meters.
    nb_rooms : int
        Number of rooms in the house.
    garden : int
        Whether the house has a garden (0 or 1).

    Returns
    -------
    float
        The predicted house price.
    """
    df = pd.DataFrame({
        "size": [size],
        "nb_rooms": [nb_rooms],
        "garden": [garden],
    })
    pred = model.predict(df)
    return float(pred[0])