import numpy as np


def get_max_order(derivative: int, order: int) -> int:
    return derivative + order - 1


def get_a(derivative: int, order: int, js: np.ndarray) -> np.ndarray:
    max_order = get_max_order(derivative, order)
    cs = np.ones((max_order + 1, len(js)))
    for i, j in enumerate(js):
        for k in range(1, max_order + 1):
            cs[k, i] = j * cs[k - 1, i] / k
    return cs


def get_b(derivative: int, order: int) -> np.ndarray:
    max_order = get_max_order(derivative, order)
    b = np.zeros(max_order + 1)
    b[derivative] = 1
    return b


def get_cs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cs, *_ = np.linalg.lstsq(a, b)
    if not np.allclose(a @ cs - b, 0):
        raise ValueError(
            "no solution found (consider adding more terms or decreasing order)"
        )
    return cs


def get_coefficients(derivative: int, order: int, js: np.ndarray) -> np.ndarray:
    a = get_a(derivative, order, js)
    b = get_b(derivative, order)
    return get_cs(a, b)
