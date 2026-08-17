import numpy as np

from src.pipeline.run import score


def test_perfect_score():
    y = np.array([1.0, 2.0, 3.0])

    mae, wape, bias = score(
        y,
        y,
    )

    assert mae == 0
    assert wape == 0
    assert bias == 0


def test_underforecast_bias_negative():
    actual = np.array(
        [2.0, 2.0]
    )

    forecast = np.array(
        [1.0, 1.0]
    )

    mae, wape, bias = score(
        actual,
        forecast,
    )

    assert mae > 0
    assert wape > 0
    assert bias < 0