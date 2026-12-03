import numpy as np
from numba import njit
from src.DataTypes import Cart3d_bag


def Velocity_set_boundary_values(
        data: np.ndarray, component: str, data_bag: Cart3d_bag,
) -> None:
    """
    Set the ghost cells and/or direct boundary values for one component of velocity.
    This function works for NOSLIP, FREESLIP, and PERIODIC boundary conditions across
    each spatial dimension, and allows for nonzero wall velocities in the NOSLIP case.

    Note that `data` should come from `VelocityComponent.data`
    """
    params = data_bag.params

    # boundary condition names
    XBC, YBC, ZBC = params.XBC, params.YBC, params.ZBC, 

    grid = data_bag.grid

    # Grid indexing and spacing
    NX, NY, NZ = grid.NX, grid.NY, grid.NZ

    G = grid.nghost

    # Wall velocities
    wall_vels = data_bag.wall_vels
    NWall = wall_vels.NORTH
    SWall = wall_vels.SOUTH
    EWall = wall_vels.EAST
    WWall = wall_vels.WEST
    FWall = wall_vels.FRONT
    BWall = wall_vels.BACK

    # ----------------------------------------------------------------------------------------
    # solid walls: impose NOSLIP or FREESLIP BCs on velocity
    if XBC == "NOSLIP" or XBC == "FREESLIP":
        if component == 'u':    # component is directly on boundary
            data[:, :, G+0]     = 0     # component is normal to boundary --> zero velocity
            data[:, :, G + NX]  = 0     # final cell face: index NX (total NX+1 faces)

        else:                   # component is cell-centered along x-axis (v, w)
            SIGN = -1 if XBC == "NOSLIP" else 1     # reflect and use wall value if NOSLIP, extend if FREESLIP
            NOSLIP = int(XBC == "NOSLIP")   # True/False if NOSLIP --> determines if wall velocity has an effect

            # East/West wall velocities
            UE = NOSLIP * EWall.__getattribute__(component) # handles if the wall has components (v, w),
            UW = NOSLIP * WWall.__getattribute__(component) # and wall does nothing if FREESLIP.

            data[:, :, G-1]    = 2*UW + SIGN * data[:, :, G]
            data[:, :, G + NX] = 2*UE + SIGN * data[:, :, G + NX-1]
            # "physical indices" like: G | 0, ..., NX-1 | G


    # periodic boundary: impose periodic BCs
    elif XBC == "PERIODIC":
        # Indexing is the same for both face-centered and cell-centered enforcement 
        # (both coordinates have a ghost layer near lower boundary):
        #
        #   • Face centered (component == 'u'):
        #       - set upper boundary face = lower boundary face         (G + NX <-- G)
        #       - set lower ghost face = upper-boundary-adjacent face   (G-1 <-- G + NX-1)
        #
        #   • Cell centered (component != 'u'):
        #       - lower ghost = upper boundary physical     (G-1 <-- G + NX-1)
        #       - upper ghost = lower boundary physical     (G + NX <-- G)

        # assumes only 1 ghost node!!!
        data[:, :, G-1]    = data[:, :, G + NX-1] 
        data[:, :, G + NX] = data[:, :, G]        
    
    # ----------------------------------------------------------------------------------------
    # See notes on X-boundaries
    if YBC == "NOSLIP" or YBC == "FREESLIP":
        if component == 'v':
            data[:, G+0, :]    = 0
            data[:, G + NY, :] = 0
        else:
            SIGN = -1 if YBC == "NOSLIP" else 1  # reflect and use wall value if NOSLIP, extend if FREESLIP
            NOSLIP = int(YBC == "NOSLIP")

            UN = NOSLIP * NWall.__getattribute__(component) # handles if the wall has components (u, w)
            US = NOSLIP * SWall.__getattribute__(component)

            data[:, G-1, :]    = 2*US + SIGN * data[:, G, :]
            data[:, G + NY, :] = 2*UN + SIGN * data[:, G + NY-1, :]

    elif YBC == "PERIODIC":
        # assumes only 1 ghost node!!!
        data[:, G-1, :]    = data[:, G + NY-1, :] 
        data[:, G + NY, :] = data[:, G, :]        

    # ----------------------------------------------------------------------------------------
    # See notes on X-boundaries
    if ZBC == "NOSLIP" or ZBC == "FREESLIP":
        if component == 'w':
            data[G+0, :, :, ]   = 0
            data[G + NZ, :, :]  = 0
        else:
            SIGN = -1 if ZBC == "NOSLIP" else 1  # reflect and use wall value if NOSLIP, extend if FREESLIP
            NOSLIP = int(ZBC == "NOSLIP")

            UF = NOSLIP * FWall.__getattribute__(component) # handles if the wall has components (u, w)
            UB = NOSLIP * BWall.__getattribute__(component)

            data[G-1, :, :, ]   = 2*UB + SIGN * data[G, :, :]             # "Back"  --> lower z boundary
            data[G + NZ, :, :]  = 2*UF + SIGN * data[G + NZ-1, :, :]      # "Front" --> upper z boundary

    elif ZBC == "PERIODIC":
        # assumes only 1 ghost node!!!
        data[G-1, :, :]    = data[G + NZ-1, :, :]
        data[G + NZ, :, :] = data[G, :, :]       


@njit
def compute_cell_centered_velocity(
        data: np.ndarray,
        data_bc: np.ndarray,
        axis: int,
        Is: int, Ie: int, 
        Js: int, Je: int,
        Ks: int, Ke: int,
) -> None:
    """
    Interpolate velocity from cell faces to cell centers. 
    This is needed for some stencils (at least the convective term).

    Take care to plug-in the correct start and end indices!!

    AXIS KEY:
        'u': 0
        'v': 1
        'w': 2
    """
    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):
                if axis == 0:
                    data_bc[k, j, i] = 0.5 * (data[k, j, i] + data[k, j, i+1])
                elif axis == 1:
                    data_bc[k, j, i] = 0.5 * (data[k, j, i] + data[k, j+1, i])
                elif axis == 2:
                    data_bc[k, j, i] = 0.5 * (data[k, j, i] + data[k+1, j, i])
    

# ------------------------------------------------------------------ #
# 7-point Laplacian
# ------------------------------------------------------------------ #
@njit(cache=True)
def laplacian_7pt(data, k, j, i, iddx, iddy, iddz):
    d2dx2 = (data[k, j, i-1] - 2 * data[k, j, i] + data[k, j, i+1]) * iddx
    d2dy2 = (data[k, j-1, i] - 2 * data[k, j, i] + data[k, j+1, i]) * iddy
    d2dz2 = (data[k-1, j, i] - 2 * data[k, j, i] + data[k+1, j, i]) * iddz
    return d2dx2 + d2dy2 + d2dz2


@njit(cache=True)
def compute_conv_visc_u_terms(
        rhs: np.ndarray,
        u_data: np.ndarray,
        v_data: np.ndarray,
        w_data: np.ndarray,
        u_data_bc: np.ndarray,
        Is: int, Ie: int,
        Js: int, Je: int,
        Ks: int, Ke: int,
        idx: float, idy: float, idz: float,
        iRe: float,
) -> None:
    """
    u-momentum convective + viscous terms.
    Own axis: x. Cross terms: uv (y), uw (z).
    """
    iddx = idx ** 2
    iddy = idy ** 2
    iddz = idz ** 2

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):

                # --- uu East/West (own-axis term, cell centers) ---
                uuE = u_data_bc[k, j, i] ** 2
                uuW = u_data_bc[k, j, i-1] ** 2

                # --- uv North/South (corners) ---
                vCN = 0.5 * (v_data[k, j+1, i-1] + v_data[k, j+1, i])
                uCN = 0.5 * (u_data[k, j, i] + u_data[k, j+1, i])
                uvN = uCN * vCN

                vCS = 0.5 * (v_data[k, j, i-1] + v_data[k, j, i])
                uCS = 0.5 * (u_data[k, j, i] + u_data[k, j-1, i])
                uvS = uCS * vCS

                # --- uw Front/Back (corners) ---
                wCF = 0.5 * (w_data[k+1, j, i-1] + w_data[k+1, j, i])
                uCF = 0.5 * (u_data[k, j, i] + u_data[k+1, j, i])
                uwF = uCF * wCF

                wCB = 0.5 * (w_data[k, j, i-1] + w_data[k, j, i])
                uCB = 0.5 * (u_data[k, j, i] + u_data[k-1, j, i])
                uwB = uCB * wCB

                duudx = (uuE - uuW) * idx
                duvdy = (uvN - uvS) * idy
                duwdz = (uwF - uwB) * idz

                rhs[k, j, i] = -(duudx + duvdy + duwdz)
                rhs[k, j, i] += iRe * laplacian_7pt(u_data, k, j, i, iddx, iddy, iddz)


@njit(cache=True)
def compute_conv_visc_v_terms(
        rhs: np.ndarray,
        u_data: np.ndarray,
        v_data: np.ndarray,
        w_data: np.ndarray,
        v_data_bc: np.ndarray,
        Is: int, Ie: int,
        Js: int, Je: int,
        Ks: int, Ke: int,
        idx: float, idy: float, idz: float,
        iRe: float,
) -> None:
    """
    v-momentum convective + viscous terms.
    Own axis: y. Cross terms: uv (x), vw (z).
    """
    iddx = idx ** 2
    iddy = idy ** 2
    iddz = idz ** 2

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):

                # --- vv North/South (own-axis term, cell centers) ---
                vvN = v_data_bc[k, j, i] ** 2
                vvS = v_data_bc[k, j-1, i] ** 2

                # --- uv East/West (corners) ---
                uCE = 0.5 * (u_data[k, j-1, i+1] + u_data[k, j, i+1])
                vCE = 0.5 * (v_data[k, j, i] + v_data[k, j, i+1])
                uvE = vCE * uCE

                uCW = 0.5 * (u_data[k, j-1, i] + u_data[k, j, i])
                vCW = 0.5 * (v_data[k, j, i] + v_data[k, j, i-1])
                uvW = vCW * uCW

                # --- vw Front/Back (corners) ---
                wCF = 0.5 * (w_data[k+1, j-1, i] + w_data[k+1, j, i])
                vCF = 0.5 * (v_data[k, j, i] + v_data[k+1, j, i])
                vwF = vCF * wCF

                wCB = 0.5 * (w_data[k, j-1, i] + w_data[k, j, i])
                vCB = 0.5 * (v_data[k, j, i] + v_data[k-1, j, i])
                vwB = vCB * wCB

                dvvdy = (vvN - vvS) * idy
                duvdx = (uvE - uvW) * idx
                dvwdz = (vwF - vwB) * idz

                rhs[k, j, i] = -(dvvdy + duvdx + dvwdz)
                rhs[k, j, i] += iRe * laplacian_7pt(v_data, k, j, i, iddx, iddy, iddz)


@njit(cache=True)
def compute_conv_visc_w_terms(
        rhs: np.ndarray,
        u_data: np.ndarray,
        v_data: np.ndarray,
        w_data: np.ndarray,
        w_data_bc: np.ndarray,
        Is: int, Ie: int,
        Js: int, Je: int,
        Ks: int, Ke: int,
        idx: float, idy: float, idz: float,
        iRe: float
) -> None:
    """
    w-momentum convective + viscous terms.
    Own axis: z. Cross terms: uw (x), vw (y).
    """
    iddx = idx ** 2
    iddy = idy ** 2
    iddz = idz ** 2

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):

                # --- ww Front/Back (own-axis term, cell centers) ---
                wwF = w_data_bc[k, j, i] ** 2
                wwB = w_data_bc[k-1, j, i] ** 2

                # --- uw East/West (corners) ---
                uCE = 0.5 * (u_data[k-1, j, i+1] + u_data[k, j, i+1])
                wCE = 0.5 * (w_data[k, j, i] + w_data[k, j, i+1])
                uwE = wCE * uCE

                uCW = 0.5 * (u_data[k-1, j, i] + u_data[k, j, i])
                wCW = 0.5 * (w_data[k, j, i] + w_data[k, j, i-1])
                uwW = wCW * uCW

                # --- vw North/South (corners) ---
                vCN = 0.5 * (v_data[k-1, j+1, i] + v_data[k, j+1, i])
                wCN = 0.5 * (w_data[k, j, i] + w_data[k, j+1, i])
                vwN = wCN * vCN

                vCS = 0.5 * (v_data[k-1, j, i] + v_data[k, j, i])
                wCS = 0.5 * (w_data[k, j, i] + w_data[k, j-1, i])
                vwS = wCS * vCS

                dwwdz = (wwF - wwB) * idz
                duwdx = (uwE - uwW) * idx
                dvwdy = (vwN - vwS) * idy

                rhs[k, j, i] = -(dwwdz + duwdx + dvwdy)
                rhs[k, j, i] += iRe * laplacian_7pt(w_data, k, j, i, iddx, iddy, iddz)


def Velocity_set_rhs(component: str, data_bag: Cart3d_bag) -> None:
    """
    Compute and set the convective and viscous terms in the momentum equations.
    """
    grid = data_bag.grid
    NX = grid.NX
    NY = grid.NY
    NZ = grid.NZ
    G  = grid.nghost
    idx = grid.idx
    idy = grid.idy
    idz = grid.idz

    # indices that need `conv` and `visc` to evolve `u,v,w` on the grid
    Is, Ie = G + 0, G + NX
    Js, Je = G + 0, G + NY
    Ks, Ke = G + 0, G + NZ

    params = data_bag.params
    iRe = 1/params.Re

    # total velocity field
    vel = data_bag.vel_vec
    u = vel.u
    v = vel.v
    w = vel.w

    u_data = u.data
    v_data = v.data
    w_data = w.data

    if component == 'u':
        data_face = u_data
        data_bc = u.data_bc 
        axis = 0
        rhs = u.rhs
        rhs_func = compute_conv_visc_u_terms
        if params.XBC != "PERIODIC":
            Is = G + 1

    elif component == 'v':
        data_face = v_data
        data_bc = v.data_bc 
        axis = 1
        rhs = v.rhs
        rhs_func = compute_conv_visc_v_terms
        if params.YBC != "PERIODIC":
            Js = G + 1

    elif component == 'w':
        data_face = w_data
        data_bc = w.data_bc 
        axis = 2
        rhs = w.rhs
        rhs_func = compute_conv_visc_w_terms
        if params.ZBC != "PERIODIC":
            Ks = G + 1

    # compute cell-centered velocity over *all* indices,
    # but remember that loops interpolate between, e.g., 
    # `i` and `i+1`, so `Ie` here gets shortened by 1
    # to match `xc.size`.

    compute_cell_centered_velocity(
        data_face, data_bc, axis=axis,
        Ks=0, Ke=G + NZ-1 + G,  # One of Ie, Je, or
        Js=0, Je=G + NY-1 + G,  # Ke shortened by 1
        Is=0, Ie=G + NX-1 + G,  
    )

    # compute conv and visc terms
    rhs_func(
        rhs, 
        u_data, v_data, w_data, 
        data_bc,
        Is, Ie,
        Js, Je, 
        Ks, Ke,
        idx, idy, idz,
        iRe,
    )
