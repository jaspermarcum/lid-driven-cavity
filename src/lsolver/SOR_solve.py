import numpy as np
from numba import njit

from src.DataTypes import (
    Cart3d_bag,
    BoundarySetter,
    SORparams,
)
from src.lsolver.linalg_operations import matVec


@njit
def rbGS_sweep(
    x: np.ndarray,
    b: np.ndarray,
    Is: int, Ie: int,
    Js: int, Je: int,
    Ks: int, Ke: int,
    ax: float, ay: float, az: float, ac: float, 
    color: int,
) -> None:
    """
    Perform one red or black Gauss-Seidel iteration on the equation Ax = b,
    where `Ax[k, j, i]` is the Laplacian of the 3D field `x` taken at
    (x, y, z) = (xc[i], yc[j], zc[k]).

    Do a ``matrix-free'' version, i.e., just evaluate terms on the 3D grid.
    """

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            i0 = Is + ((Is + j + k + color) % 2)
            for i in range(i0, Ie, 2):

                # Laplacian stencil on x[k, j, i]
                Ax_kji = ac * x[k, j, i] \
                        + ax * ( x[k, j, i-1] + x[k, j, i+1] ) \
                        + ay * ( x[k, j-1, i] + x[k, j+1, i] ) \
                        + az * ( x[k-1, j, i] + x[k+1, j, i] )

                # GS new value 
                x[k, j, i] = x[k, j, i] + (b[k, j, i] - Ax_kji) / ac

                
def SOR_iterator(
    x: np.ndarray,
    b: np.ndarray,
    data_bag: Cart3d_bag,
    x_set_boundary_values: BoundarySetter,
    lsolver_params: SORparams,
) -> int:
    """
    Perform successive over-relaxtion (SOR) with red-black Gauss-Seidel (rb_GS)
    to iteratively solve the linear system `Ax = b`.

    Currently, the rb_GS function is specialized to solving only the Poisson equation
    by explicitly programming the linear operator `A` to be the 7-point finite difference 
    approximation to the 3D Laplacian operator.
    """
    omega = lsolver_params.omega
    MAX_ITER = lsolver_params.MAX_ITER
    RTOL = lsolver_params.RTOL
    ATOL = lsolver_params.ATOL

    grid = data_bag.grid

    # Grid indexing and spacing
    NX, NY, NZ = grid.NX, grid.NY, grid.NZ

    G = grid.nghost
    Is, Ie = G + 0, G + NX
    Js, Je = G + 0, G + NY
    Ks, Ke = G + 0, G + NZ

    # 1/dx, 1/dy, 1/dz
    idx = grid.idx
    idy = grid.idy
    idz = grid.idz

    # Coefficients of Laplacian finite difference operator
    ac = -2.0 * ( idx**2 + idy**2 + idz**2 )    # coefficient on ``current'' cell
    ax = idx**2     # x-neighbors
    ay = idy**2     # y-neighbors
    az = idz**2     # z-neighbors

    # need a separate object to perform Gauss-Seidel iteration on.
    xGS = np.copy(x)

    # need an `Ax` object to check error on
    Ax = np.zeros((NZ + 2*G, NY + 2*G, NX + 2*G))
    
    # set up and start the iteration
    iter = 0
    residual = 1e300

    norm_b = np.sqrt(np.mean(np.square(
            b[Ks:Ke, Js:Je, Is:Ie]
    )))

    while (residual > max(RTOL * norm_b, ATOL)) and (iter < MAX_ITER):
        x[...] = x - np.mean(x[Ks:Ke, Js:Je, Is:Ie])
        # # try a point-constraint instead
        # x[G + 0, G + 0, G + 0] = 0
        xGS[...] = x

        # "red-black" Gauss-Seidel
        for color in [0, 1]:
            rbGS_sweep(
                xGS, b,
                Is=Is, Ie=Ie, 
                Js=Js, Je=Je, 
                Ks=Ks, Ke=Ke,
                ax=ax, ay=ay, az=az, ac=ac,
                color=color
            )

            # re-enforce boundary conditions after each sweep
            x_set_boundary_values(xGS, 'p', data_bag)

        # SOR update
        x[...] = (1 - omega) * x + omega * xGS

        # re-enforce boundary conditions
        x_set_boundary_values(x, 'p', data_bag)

        # compute residual
        matVec(
            x, Ax,
            Is=Is, Ie=Ie, 
            Js=Js, Je=Je, 
            Ks=Ks, Ke=Ke,
            ax=ax, ay=ay, az=az, ac=ac,
        )
        residual = np.linalg.norm(
            Ax[Ks:Ke, Js:Je, Is:Ie] \
                - b[Ks:Ke, Js:Je, Is:Ie]
        )

        # increase the iteration counter
        iter += 1

    if iter == MAX_ITER:
        print("WARNING: SOR iterator reached the maximum number of iterations!!!")

    if residual > max(RTOL * norm_b, ATOL):
        print("WARNING: SOR did NOT reach the user-specified error tolerance!!!")
        print(f"Residual = {residual:.3e}")

    return iter


        
