import numpy as np
from numba import njit


@njit
def innerProd(
        vec1: np.ndarray,
        vec2: np.ndarray,
        Is: int, Ie: int,
        Js: int, Je: int,
        Ks: int, Ke: int,
) -> float:
    result = 0

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):
                result += vec1[k, j, i] * vec2[k, j, i]

    return result


def compute_vel_L2(
        u_data: np.ndarray,
        v_data: np.ndarray,
        w_data: np.ndarray,
        Is: int, Ie: int,
        Js: int, Je: int,
        Ks: int, Ke: int,
        dV: float,
) -> float:

    u = u_data[Ks:Ke, Js:Je, Is:Ie]
    v = v_data[Ks:Ke, Js:Je, Is:Ie]
    w = w_data[Ks:Ke, Js:Je, Is:Ie]

    vel_L2_sqr = dV * (
        np.sum(u * u) +
        np.sum(v * v) +
        np.sum(w * w)
    )

    return np.sqrt(vel_L2_sqr)

@njit
def compute_vel_diff_L2(
        u, u_old,
        v, v_old,
        w, w_old,
        Is, Ie, 
        Js, Je, 
        Ks, Ke,
        dV,
):
    vel_L2_sqr = 0.0

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):
                du = u[k, j, i] - u_old[k, j, i]
                dv = v[k, j, i] - v_old[k, j, i]
                dw = w[k, j, i] - w_old[k, j, i]

                vel_L2_sqr += du*du + dv*dv + dw*dw

    return np.sqrt(dV * vel_L2_sqr)

@njit
def matVec(
    x: np.ndarray,
    Ax: np.ndarray,
    Is: int, Ie: int,
    Js: int, Je: int,
    Ks: int, Ke: int,
    ax: float, ay: float, az: float, ac: float, 
) -> None:

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):

                # Laplacian stencil on x[k, j, i]
                Ax[k, j, i] = ac * x[k, j, i] \
                            + ax * ( x[k, j, i-1] + x[k, j, i+1] ) \
                            + ay * ( x[k, j-1, i] + x[k, j+1, i] ) \
                            + az * ( x[k-1, j, i] + x[k+1, j, i] )
