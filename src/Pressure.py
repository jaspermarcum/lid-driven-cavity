import warnings

# Keep a reference to the original handler so it still prints the warning message
_original_showwarning = warnings.showwarning


def break_on_warning(message, category, filename, lineno, file=None, line=None):
  _original_showwarning(message, category, filename, lineno, file, line)
  if issubclass(category, RuntimeWarning):
    breakpoint()


warnings.showwarning = break_on_warning
warnings.simplefilter("always", RuntimeWarning)  # Ensure repeated warnings also break

import numpy as np
from numba import njit
from src.DataTypes import Cart3d_bag


def Pressure_set_boundary_values(
        p_data: np.ndarray, component: str, data_bag: Cart3d_bag
) -> None:
    params = data_bag.params

    # boundary condition names
    XBC, YBC, ZBC = params.XBC, params.YBC, params.ZBC, 

    grid = data_bag.grid

    # Grid indexing and spacing
    NX, NY, NZ = grid.NX, grid.NY, grid.NZ

    G = grid.nghost

    # ----------------------------------------------------------------------------------------
    # solid walls: impose homogeneous Neumann BCs on pressure
    if XBC == "NOSLIP" or XBC == "FREESLIP":
        p_data[:, :, G-1]    = p_data[:, :, G]
        p_data[:, :, G + NX] = p_data[:, :, G + NX-1]   # "physical indices" like: G | 0, ..., NX-1 | G

    # periodic boundary: impose periodic BCs on pressure
    elif XBC == "PERIODIC":
        # assumes only 1 ghost node!!!
        p_data[:, :, G-1]    = p_data[:, :, G + NX-1] # lower ghost = upper boundary physical
        p_data[:, :, G + NX] = p_data[:, :, G]        # upper ghost = lower boundary physical
    
    # ----------------------------------------------------------------------------------------
    
    if YBC == "NOSLIP" or YBC == "FREESLIP":
        p_data[:, G-1, :]    = p_data[:, G, :]
        p_data[:, G + NY, :] = p_data[:, G + NY-1, :]

    elif YBC == "PERIODIC":
        # assumes only 1 ghost node!!!
        p_data[:, G-1, :]    = p_data[:, G + NY-1, :] # lower ghost = upper boundary physical
        p_data[:, G + NY, :] = p_data[:, G, :]        # upper ghost = lower boundary physical

    # ----------------------------------------------------------------------------------------

    if ZBC == "NOSLIP" or ZBC == "FREESLIP":
        p_data[G-1, :, :, ] = p_data[G, :, :]
        p_data[G + NZ, :, :] = p_data[G + NZ-1, :, :]

    elif ZBC == "PERIODIC":
        # assumes only 1 ghost node!!!
        p_data[G-1, :, :]    = p_data[G + NZ-1, :, :] # lower ghost = upper boundary physical
        p_data[G + NZ, :, :] = p_data[G, :, :]        # upper ghost = lower boundary physical


@njit
def compute_velocity_divergence(
    div_u: np.ndarray,
    u_data: np.ndarray,
    v_data: np.ndarray,
    w_data: np.ndarray,
    Is: int, Ie: int, 
    Js: int, Je: int,
    Ks: int, Ke: int,
    idx: float, idy: float, idz: float,
) -> None:
    max_dudx = 0
    max_dvdy = 0
    max_dwdz = 0
    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):
                dudx = idx * (u_data[k, j, i+1] - u_data[k, j, i])
                dvdy = idy * (v_data[k, j+1, i] - v_data[k, j, i])
                dwdz = idz * (w_data[k+1, j, i] - w_data[k, j, i])

                # max_dudx = max(max_dudx, abs(dudx))
                # max_dvdy = max(max_dvdy, abs(dvdy))
                # max_dwdz = max(max_dwdz, abs(dwdz))
                div_u[k, j, i] = dudx + dvdy + dwdz


@njit
def compute_velocity_projection(
    p_data: np.ndarray,
    vel_data: np.ndarray,
    axis: int,
    Is: int, Ie: int, 
    Js: int, Je: int,
    Ks: int, Ke: int,
    dt: float, ih: float,
) -> None:

    for k in range(Ks, Ke):
        for j in range(Js, Je):
            for i in range(Is, Ie):
                if axis == 0:
                    vel_data[k, j, i] -= dt * ih * (p_data[k, j, i] - p_data[k, j, i-1])
                elif axis == 1:
                    vel_data[k, j, i] -= dt * ih * (p_data[k, j, i] - p_data[k, j-1, i])
                elif axis == 2:
                    vel_data[k, j, i] -= dt * ih * (p_data[k, j, i] - p_data[k-1, j, i])
    
    


def Pressure_solve(data_bag: Cart3d_bag) -> None:
    # Set up and solve pressure Poisson equation
    #   - compute velocity divergence, divide by dt
    #   - subtract mean to ensure a well-posed Poisson problem
    # try to be agnostic to lsolver type. apply lsolver

    params = data_bag.params
    dt = params.dt
    idt= 1/dt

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

    vel_vec = data_bag.vel_vec
    u_data = vel_vec.u.data
    v_data = vel_vec.v.data
    w_data = vel_vec.w.data

    pressure = data_bag.pressure
    p_data = pressure.p_data
    p_rhs  = pressure.rhs

    # ----------------------------------------------------
    # Set-up and solve pressure Poisson equation
    # ----------------------------------------------------

    # Compute velocity divergence
    compute_velocity_divergence(
        p_rhs, u_data, v_data, w_data,
        Is, Ie,
        Js, Je,
        Ks, Ke,
        idx, idy, idz,
    )

    # ensure that `div_u` has zero mean so that the Poisson problem is well-posed
    p_rhs[Ks:Ke, Js:Je, Is:Ie] -= np.mean(
        p_rhs[Ks:Ke, Js:Je, Is:Ie]
    )
    p_rhs[Ks:Ke, Js:Je, Is:Ie] *= idt

    # Solve the linear system for the pressurepoisson equation
    poisson_solver = data_bag.poisson_solver
    iter_count = poisson_solver.iterator(
        p_data,
        p_rhs,
        data_bag,
        Pressure_set_boundary_values,
        poisson_solver.lsolve_params,
    )

    print(f"Pressure finished after {iter_count} iterations.\n")


def Pressure_project_velocity(data_bag: Cart3d_bag) -> None:
    params = data_bag.params
    dt = params.dt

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

    vel_vec = data_bag.vel_vec
    u_data = vel_vec.u.data
    v_data = vel_vec.v.data
    w_data = vel_vec.w.data

    pressure = data_bag.pressure
    p_data = pressure.p_data

    # ----------------------------------------------------
    # Project the velocity
    # ----------------------------------------------------
    # update u = u - dt * grad(p)

    # u
    if params.XBC != "PERIODIC":
        Is = G + 1
    compute_velocity_projection(
        p_data, u_data, 0,
        Is, Ie, 
        Js, Je, 
        Ks, Ke,
        dt, idx
    )
    Is = G + 0

    # v
    if params.YBC != "PERIODIC":
        Js = G + 1
    compute_velocity_projection(
        p_data, v_data, 1,
        Is, Ie, 
        Js, Je, 
        Ks, Ke,
        dt, idy
    )
    Js = G + 0

    # w
    if params.ZBC != "PERIODIC":
        Ks = G + 1
    compute_velocity_projection(
        p_data, w_data, 2,
        Is, Ie, 
        Js, Je, 
        Ks, Ke,
        dt, idz
    )

    # don't need to reset Ks
