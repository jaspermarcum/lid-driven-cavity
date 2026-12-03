import numpy as np
from numba import njit 

from src.DataTypes import Cart3d_bag
from src.Velocity import (
    Velocity_set_boundary_values,
    Velocity_set_rhs,
)
from src.Pressure import (
    Pressure_set_boundary_values,
    Pressure_solve,
    Pressure_project_velocity,
)
from src.lsolver.linalg_operations import (
    compute_vel_L2,
    compute_vel_diff_L2,
)


def explicit_timestep(data_bag: Cart3d_bag) -> None:
    """
    Perform an explicit time step on each momentum equation
    in the incompressible, constant-density Navier-Stokes equations.

    This time step updates velocity with the convective and viscous terms,
    then does the pressure projection.
    """
    params = data_bag.params
    dt     = params.dt

    grid = data_bag.grid
    NX = grid.NX
    NY = grid.NY
    NZ = grid.NZ
    G = grid.nghost

    # indices on which to evolve `u,v,w`
    Is, Ie = G + 0, G + NX
    Js, Je = G + 0, G + NY
    Ks, Ke = G + 0, G + NZ

    # velocity vector components
    vel_vec = data_bag.vel_vec
    u = vel_vec.u
    v = vel_vec.v
    w = vel_vec.w

    # -------------------------------------------------------------- #
    # Evolve momentum equations with just conv and visc terms
    # -------------------------------------------------------------- #
    # Compute rhs of momentum equation (conv + visc terms)
    Velocity_set_rhs('u', data_bag)
    Velocity_set_rhs('v', data_bag)
    Velocity_set_rhs('w', data_bag)

    # evolve 'u'
    if params.XBC != "PERIODIC":
        Is = G + 1
    u.data[Ks:Ke, Js:Je, Is:Ie] += dt * u.rhs[Ks:Ke, Js:Je, Is:Ie]

    # reset index
    Is = G + 0

    # evolve 'v'
    if params.YBC != "PERIODIC":
        Js = G + 1
    v.data[Ks:Ke, Js:Je, Is:Ie] += dt * v.rhs[Ks:Ke, Js:Je, Is:Ie]

    # reset index 
    Js = G + 0
    
    # evolve 'w'
    if params.ZBC != "PERIODIC":
        Ks = G + 1
    w.data[Ks:Ke, Js:Je, Is:Ie] += dt * w.rhs[Ks:Ke, Js:Je, Is:Ie]

    # not necessary to reset Ks index 
    
    # Reinforce boundary conditions
    Velocity_set_boundary_values(u.data, 'u', data_bag)
    Velocity_set_boundary_values(v.data, 'v', data_bag)
    Velocity_set_boundary_values(w.data, 'w', data_bag)

    # -------------------------------------------------------------- #
    # Perform pressure solve
    # -------------------------------------------------------------- #
    pressure = data_bag.pressure
    Pressure_set_boundary_values(pressure.p_data, 'p', data_bag)
    Pressure_solve(data_bag)
    Pressure_set_boundary_values(pressure.p_data, 'p', data_bag)

    # -------------------------------------------------------------- #
    # Project velocity
    # -------------------------------------------------------------- #
    Pressure_project_velocity(data_bag)

    # -------------------------------------------------------------- #
    # Re-enforce boundary conditions
    # -------------------------------------------------------------- #
    Velocity_set_boundary_values(u.data, 'u', data_bag)
    Velocity_set_boundary_values(v.data, 'v', data_bag)
    Velocity_set_boundary_values(w.data, 'w', data_bag)


    # update time
    data_bag.time += dt


def compute_velocity_time_convergence(
    data_bag: Cart3d_bag
) -> float:
    vel_vec = data_bag.vel_vec
    u = vel_vec.u
    v = vel_vec.v
    w = vel_vec.w

    grid = data_bag.grid
    NX = grid.NX
    NY = grid.NY
    NZ = grid.NZ
    G  = grid.nghost

    Is, Ie = G + 0, G + NX
    Js, Je = G + 0, G + NY
    Ks, Ke = G + 0, G + NZ

    # Compute L2 norm for each component (u,v,w) of 
    # difference (u^{n+1} - u^n) and old (u^n) separately.

    # Note that the starting and ending indices for this measure are not 
    # necessarily the same indices as those for integrating the momentum equations.

    # Additionally, in the face direction, we *would* get half a cell from 
    # upper and lower boundaries. However, if there is a wall, then the velocity
    # on the boundary face is 0. If it's periodic, then the face velocities
    # on the boundaries are the same. So in either case, we may use just the lower face and
    # not worry about weighting it by half a cell.

    dx, dy, dz = grid.dx, grid.dy, grid.dz
    dV = dx * dy * dz
    
    vel_old_L2 = compute_vel_L2(
        u.data_old, v.data_old, w.data_old,
        Is, Ie,
        Js, Je,
        Ks, Ke,
        dV,
    )

    vel_diff_L2 = compute_vel_diff_L2(
        u.data, u.data_old,
        v.data, v.data_old,
        w.data, w.data_old,
        Is, Ie,
        Js, Je,
        Ks, Ke,
        dV,
    )

    convergence_measure = vel_diff_L2 / vel_old_L2
    return convergence_measure
