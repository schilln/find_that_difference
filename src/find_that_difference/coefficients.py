import numpy as np


def get_max_order(derivative: int, order: int) -> int:
    """Get the maximum order to be considered in the linear algebra problem.

    Notes
    -----
    For example, consider a second-order approximation of u'(x). One solves a
    system of Taylor polynomials of the form

    $$
    u(x0 + h) ~ u(x0) + h u'(x0) + (h^2 / 2) u''(x0) + (h^3 / 3!) u'''(x0).
    $$

    To obtain an approximation of u'(x), we'll need to divide by h. To make the
    approximation second-order, we need to ensure that the O(h^2) is zero so
    that the first error term is O(h^3), and then dividing by h yields O(h^3) /
    h = O(h^2) error.

    Thus the maximum order to be considered is order of the derivative plus the
    order of the error, minus one since it doesn't matter what constants are on
    the error term.

    Parameters
    ----------
    derivative
        Desired derivative to be approximated
    order
        Desired order of error

    Returns
    -------
    max_order
        Maximum order to be considered in the linear algebra problem
    """
    return derivative + order - 1


def get_taylor_matrix(
    derivative: int, order: int, nodes: np.ndarray
) -> np.ndarray:
    """Get matrix of Taylor coefficients to solve system of Taylor polynomials.

    Parameters
    ----------
    derivative
        Desired derivative to be approximated
    order
        Desired order of error
    nodes
        Nodes to be included

        For example, nodes = [-1, 2] will allow approximations of the form

        $$ a u(x_{j - 1}) + b u(x_{j + 2}). $$

        Note fractional steps are allowed, e.g., nodes = (-1/2, 1/2).

    Returns
    -------
    taylor_matrix
        Matrix of coefficients. Column j corresponds to nodes[j]. The entries
        are the coefficients on consecutive terms in the Taylor polynomial.

        For example, given node[j] = a (corresponding to a step a * h), this
        function returns the values in parentheses:

        $$ [(a) h u_j, (a^2 / 2) h^2, (a^3 / 3!) h^3, ...]. $$
    """

    max_order = get_max_order(derivative, order)
    mat = np.ones((max_order + 1, len(nodes)))
    for i, j in enumerate(nodes):
        for k in range(1, max_order + 1):
            mat[k, i] = j * mat[k - 1, i] / k
    return mat


def get_rhs(derivative: int, order: int) -> np.ndarray:
    """Get right-hand side of linear algebra problem.

    derivative
        Desired derivative to be approximated
    order
        Desired order of error

    Returns
    -------
    rhs
        Vector of zeros of length max_order + 1 (plus one to accommodate
        zero-order term in linear system) with 1 in component at index
        `derivative`
    """

    max_order = get_max_order(derivative, order)
    rhs = np.zeros(max_order + 1)
    rhs[derivative] = 1
    return rhs


def _get_cs(taylor_matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    coefficients, *_ = np.linalg.lstsq(taylor_matrix, rhs)
    if not np.allclose(taylor_matrix @ coefficients - rhs, 0):
        raise ValueError(
            "no solution found (consider adding more terms or decreasing order)"
        )
    return coefficients


def get_coefficients(
    derivative: int, order: int, nodes: np.ndarray
) -> np.ndarray:
    """Get coefficients on nodes for finite-difference approximation.

    Get the coefficients on `nodes` to obtain approximation of `derivative` of
    `order` error.

    Parameters
    ----------
    derivative
        Desired derivative to be approximated
    order
        Desired order of error
    nodes
        Nodes to be included

        For example, nodes = [-1, 2] will allow approximations of the form

        $$ a u(x_{j - 1}) + b u(x_{j + 2}). $$

        Note fractional steps are allowed, e.g., nodes = (-1/2, 1/2).

    Returns
    -------
    coefficients
        Vector of coefficients by which to multiply each entry in nodes
    """
    mat = get_taylor_matrix(derivative, order, nodes)
    rhs = get_rhs(derivative, order)
    return _get_cs(mat, rhs)
