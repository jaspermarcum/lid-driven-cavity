"""
Main simulation driver. Will be called in the script 'hw1.py' with 
different sets of parameters. Not worrying about writing data except for the 
last time step, since for this assignment we are only examining the solution 
at the final time step.
"""

from IPython import embed
from pathlib import Path
from dataclasses import fields
import numpy as np

from src.DataTypes import (
    Parameters,
    Grid3d,
    WallVelocities,

    SORparams,
    CGparams,
    LSolver,

    Pressure,
    VelocityVector,

    Cart3d_bag,
)

from src.lsolver.SOR_solve import (
    SOR_iterator,
)
from src.lsolver.CG_solve import (
    CG_iterator,
)

from src.Temporal_int import (
    explicit_timestep,
    compute_velocity_time_convergence,
)

from src.Velocity import (
    Velocity_set_boundary_values,
)
from src.Pressure import (
    compute_velocity_divergence,
)

from src.IO.InitialConditions import (
    init_static_vel_field,
    init_static_pressure_field,
)

from src.IO.Read_Write import (
    Writer
)


def initialize_simulation(input_file: Path, cwd: Path):
    params = Parameters.from_input_file(input_file)
    wall_vels  = WallVelocities.from_input_file(input_file)

    if params.out_dir is None:
        params.out_dir = cwd
    if params.out_name is None:
        params.out_name = "Data.h5"

    BC_str = ["XBC", "YBC", "ZBC"]
    BC_types = ["FREESLIP", "NOSLIP", "PERIODIC"]

    # Guard against improper initialization of velocity boundary conditions
    for s in BC_str:
        BC = params.__getattribute__(s)
        if BC not in BC_types:
            raise ValueError(f"ERROR: {s} not in {BC_types}")

    # construct dataclass for Poisson eq. linear solver
    if params.lsolver == "SOR":
        poisson_solver = LSolver(
            iterator=SOR_iterator,
            lsolve_params=SORparams.from_input_file(input_file)
        )
    elif params.lsolver == "CG":
        poisson_solver = LSolver(
            iterator=CG_iterator,
            lsolve_params=CGparams.from_input_file(input_file)
        )
    else:
        raise ValueError("`params.lsolver` must be one of {'SOR', 'CG'}")


    if params.CFL is None and params.dt is None:
        raise ValueError("Must specify `CFL` or `dt`")


    time_stepping_func = explicit_timestep

    # initialize data structure.
    data_bag = Cart3d_bag(
        params=params, 
        wall_vels=wall_vels,
        poisson_solver=poisson_solver,
        time_stepping_func=time_stepping_func, 
        time=0
    )
    init_static_vel_field(data_bag)
    init_static_pressure_field(data_bag)

    if params.dt is None:
        # this is the desired CFL number that the time step
        # must adapt-to.
        CFL    = params.CFL

        # Lid-driven cavity: max(u) is the lid velocity
        U_lid = 0
        for wall_field in fields(wall_vels):
            wall_name = wall_field.name
            vels = getattr(wall_vels, wall_name)
            
            for vel_component in fields(vels):
                component_name = vel_component.name
                vel_value = getattr(vels, component_name)
                U_lid = max(U_lid, abs(vel_value))

        grid = data_bag.grid
        h = min(grid.dx, grid.dy, grid.dz)

        dt_conv = CFL * h / U_lid

        # In the case below, CFL scales the
        # upper bound of linear stability for 
        # FTCS applied to the diffusion equation.
        dt_diff = CFL * h**2 * params.Re/6      # Re = 1/diffusivity
        
        data_bag.params.dt     = min(dt_conv, dt_diff)
    # else, just use the dt set by params

    return data_bag
    

def run_simulation(input_file: Path, cwd: Path):
    data_bag = initialize_simulation(input_file, cwd)
    params = data_bag.params

    # declare paths and initialize writer
    OUT_DIR = params.out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NAME = params.out_name
    if OUT_NAME[-3:] != ".h5":
        OUT_NAME += ".h5"

    writer = Writer(OUT_DIR / OUT_NAME, data_bag)

    output_time_interval = params.output_time_interval
    output_time = 0

    writer.write(data_bag)
    output_time += output_time_interval

    OUT_TIME_TOL = 1e-8
    RTOL = 1e-6
    convergence_measure = 1e300
    tstep = 0
    dt_main = params.dt

    while (convergence_measure > RTOL) and (data_bag.time < params.time_max):
        vel_vec = data_bag.vel_vec
        u, v, w = vel_vec.u, vel_vec.v, vel_vec.w

        u.data_old[...] = u.data
        v.data_old[...] = v.data
        w.data_old[...] = w.data

        Velocity_set_boundary_values(u.data, 'u', data_bag)
        Velocity_set_boundary_values(v.data, 'v', data_bag)
        Velocity_set_boundary_values(w.data, 'w', data_bag)

        explicit_timestep(data_bag)

        at_output_time = abs(data_bag.time - output_time) < OUT_TIME_TOL
        at_final_time  = abs(data_bag.time - params.time_max) < OUT_TIME_TOL

        if at_output_time or at_final_time:
            writer.write(data_bag)
            print(f"Wrote data to file at time t = {data_bag.time:.6g}, time step {tstep}.")

            # in case we took a smaller time step to get to the correct output time
            params.dt = dt_main

            # only advance the output target if we actually hit it (not just time_max)
            if at_output_time:
                output_time += output_time_interval

        # next target is whichever comes first: the next output time or the final time
        elif data_bag.time + params.dt > min(output_time, params.time_max):
            params.dt = min(output_time, params.time_max) - data_bag.time

        if tstep >= 10:
            convergence_measure = compute_velocity_time_convergence(data_bag)

        tstep += 1

    # catch the case where convergence was hit strictly between scheduled output times
    if not at_output_time and not at_final_time:
        writer.write(data_bag)

    if convergence_measure <= RTOL:
        print(
            f"Steady-state velocity-change criterion met at t={data_bag.time:.6g} "
            f"after {tstep} steps (relative change={convergence_measure:.3e})."
        )
    else:
        print(
            f"Stopped at t={data_bag.time:.6g} after {tstep} steps without meeting "
            f"the steady-state criterion (relative change={convergence_measure:.3e}; "
            f"time_max={params.time_max:.6g})."
        )

    grid = data_bag.grid
    G = grid.nghost
    divergence = np.zeros_like(data_bag.pressure.p_data)
    compute_velocity_divergence(
        divergence,
        data_bag.vel_vec.u.data,
        data_bag.vel_vec.v.data,
        data_bag.vel_vec.w.data,
        G, G + grid.NX,
        G, G + grid.NY,
        G, G + grid.NZ,
        grid.idx, grid.idy, grid.idz,
    )
    max_divergence = np.max(
        np.abs(divergence[G:G + grid.NZ, G:G + grid.NY, G:G + grid.NX])
    )
    print(f"Maximum cell-centered |div(u)| at stop: {max_divergence:.3e}.")


if __name__ == "__main__":
    pass