import numpy as np

from src.DataTypes import (
    Cart3d_bag,
    BoundarySetter,
    CGparams,
)

from src.lsolver.linalg_operations import (
    innerProd,
    matVec,
)

from src.Pressure import Pressure_set_boundary_values

def CG_iterator(
        x: np.ndarray,
        b: np.ndarray,
        data_bag: Cart3d_bag,
        x_set_boundary_values: BoundarySetter,
        lsolver_params: CGparams,
) -> int:
    """
    Apply Conjugate Gradient method to solve the linear system `Ax = b`. 
    Maybe flexible for use with a preconditioner.
    """
    RTOL = lsolver_params.RTOL
    MAX_ITER = lsolver_params.MAX_ITER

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

    Ax = np.zeros((NZ + 2*G, NY + 2*G, NX + 2*G))
    matVec(
        x, Ax,
        Is, Ie,
        Js, Je,
        Ks, Ke,
        ax, ay, az, ac,
    )

    # change sign of linear system (Laplacian operator is negative semi-definite)
    Ax *= -1
    b = -b

    # first residual
    r = b - Ax
    norm_residual = np.linalg.norm(
        r[Ks:Ke, Js:Je, Is:Ie]
    )
    norm_b = np.linalg.norm(
        b[Ks:Ke, Js:Je, Is:Ie]
    )
    TOL = RTOL * norm_b
    if norm_residual <= TOL:
        # if initial guess good enough, return iter = 0
        return 0

    # otherwise, initialize iteration
    p = np.copy(r)
    Ap = np.zeros_like(Ax)
    
    x_set_boundary_values(p, 'p', data_bag)
    matVec(
        p, Ap,
        Is, Ie,
        Js, Je,
        Ks, Ke,
        ax, ay, az, ac,
    )
    # compute negative Laplacian
    Ap *= -1

    pAp = innerProd(
        p, Ap,
        Is, Ie, 
        Js, Je,
        Ks, Ke, 
    )

    rr = innerProd(
        r, r,
        Is, Ie,
        Js, Je,
        Ks, Ke, 
    )

    iter = 0

    # begin iteration
    while (norm_residual > TOL) and (iter < MAX_ITER):
        if x_set_boundary_values is Pressure_set_boundary_values:
            if iter == 0 and data_bag.time == 0:
                print("Pressure boundary condition comparison correctly reached")
            x[...] = x - np.mean(x[Ks:Ke, Js:Je, Is:Ie])

        alpha = rr / pAp

        x[...] = x + alpha * p
        x_set_boundary_values(x, 'p', data_bag)

        r_new = r - alpha * Ap
        norm_residual = np.linalg.norm(
            r_new[Ks:Ke, Js:Je, Is:Ie]
        )

        if norm_residual <= TOL:
            x[...] = x - np.mean(
                x[Ks:Ke, Js:Je, Is:Ie]
            )
            x_set_boundary_values(x, 'p', data_bag)

            # -------------------------------------------------------
            # check that there's no drift in the ''actual'' residual
            matVec(
                x, Ax,
                Is, Ie,
                Js, Je,
                Ks, Ke,
                ax, ay, az, ac,
            )
            # compute negative Laplacian
            Ax *= -1
            residual = b - Ax
            norm_residual =np.linalg.norm(
                residual[Ks:Ke, Js:Je, Is:Ie]
            ) 
            if norm_residual <= TOL:
                iter += 1
                return iter
            else:
                r_new[...] = residual
            # -------------------------------------------------------

        rr_new = innerProd(
            r_new, r_new,
            Is, Ie, 
            Js, Je,
            Ks, Ke, 
        )

        beta = rr_new / rr
        p = r_new + beta * p

        r = r_new
        rr = rr_new

        # compute matvec and inner prods for next iter
        x_set_boundary_values(p, 'p', data_bag)
        matVec(
            p, Ap,
            Is, Ie,
            Js, Je,
            Ks, Ke,
            ax, ay, az, ac,
        )
        # compute negative Laplacian
        Ap *= -1

        pAp = innerProd(
            p, Ap,
            Is, Ie, 
            Js, Je,
            Ks, Ke, 
        )

        iter += 1
    
    if iter == MAX_ITER:
        print("WARNING: CG iterator reached the maximum number of iterations!!!")

    if norm_residual > TOL:
        print("WARNING: CG did NOT reach the user-specified error tolerance!!!")
        rel_norm = norm_residual / norm_b
        print(f"(relative) residual = {rel_norm:.3e}")

    return iter

