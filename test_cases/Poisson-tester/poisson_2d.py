import os
import numpy as np
from numpy import cos, pi
import matplotlib.pyplot as plt
from pathlib import Path

from src.Pressure import Pressure_set_boundary_values
from src.lsolver.SOR_solve import SOR_iterator

from src.DataTypes import (
    Parameters,
    Grid3d,
    Cart3d_bag,
    WallVelocities,
    SORparams,
    LSolver,
)

DEFAULT_FILE = Path(__file__).resolve().parent.parent.parent / "src/params.inp"

MPLSTYLE = Path(__file__).resolve().parent.parent.parent / "src/jasper_def.mplstyle"
plt.style.use(MPLSTYLE)

CWD = Path(__file__).resolve().parent

# --------------------------------------------------
# Analytical solution and RHS
# --------------------------------------------------

def exact_func(x, y):
    return (
        cos(2*pi*x) * cos(2*pi*y)
        + 0.3 * cos(6*pi*x) * cos(4*pi*y)
    )


def rhs_func(x, y):
    return (
        -8*pi**2 * cos(2*pi*x) * cos(2*pi*y)
        - 0.3 * 52*pi**2 * cos(6*pi*x) * cos(4*pi*y)
    )


# --------------------------------------------------
# Solver initialization (only once)
# --------------------------------------------------

sor_params = SORparams(omega=1.4)

poisson_solver = LSolver(
    iterator=SOR_iterator,
    lsolve_params=sor_params,
)

# --------------------------------------------------
# Run one test case
# --------------------------------------------------

def run_case(N, make_plot=False):

    params = Parameters.from_input_file(
        DEFAULT_FILE,
        out_dir=None,
        out_name=None,
        NX=N,
        NY=N,
        NZ=2,
        xmin=0,
        xmax=1,
        ymin=0,
        ymax=1,
        zmin=0,
        zmax=0.0625,
        XBC="NOSLIP",
        YBC="NOSLIP",
        ZBC="PERIODIC",
    )

    wall_vels = WallVelocities.from_input_file(DEFAULT_FILE)

    grid = Grid3d(params)

    data_bag = Cart3d_bag(
        params=params,
        wall_vels=wall_vels,
        poisson_solver=poisson_solver,
        time_stepping_func=None,
        time=0,
    )

    # ----------------------------------------------
    # Grid indices
    # ----------------------------------------------

    NX, NY, NZ = params.NX, params.NY, params.NZ
    G = params.nghost

    Istart, Iend = G, G + NX
    Jstart, Jend = G, G + NY
    Kstart, Kend = G, G + NZ

    xc = grid.xc
    yc = grid.yc

    x = xc[Istart:Iend]
    y = yc[Jstart:Jend]

    X, Y = np.meshgrid(x, y, indexing="xy")

    # ----------------------------------------------
    # Initialize pressure and RHS
    # ----------------------------------------------

    shape = (NZ + 2*G, NY + 2*G, NX + 2*G)

    p = np.zeros(shape)
    b = np.zeros(shape)

    exact_sol = exact_func(X, Y)
    rhs_2d = rhs_func(X, Y)

    b[Kstart:Kend, Jstart:Jend, Istart:Iend] = rhs_2d[None, :, :]

    # Enforce compatibility condition
    b_interior = b[Kstart:Kend, Jstart:Jend, Istart:Iend]
    b_interior -= np.mean(b_interior)

    # ----------------------------------------------
    # Solve
    # ----------------------------------------------

    iterations = poisson_solver.iterator(
        p,
        b,
        data_bag,
        Pressure_set_boundary_values,
        sor_params,
    )

    # ----------------------------------------------
    # Calculate error
    # ----------------------------------------------

    p_interior = p[Kstart:Kend, Jstart:Jend, Istart:Iend]

    numerical_sol = p_interior[0, :, :]

    # Fix arbitrary Neumann pressure constant
    numerical_sol -= np.mean(numerical_sol)
    exact_sol -= np.mean(exact_sol)

    error = numerical_sol - exact_sol

    L2_error = np.sqrt(np.mean(error**2))
    Linf_error = np.max(np.abs(error))

    if make_plot:
        # --------------------------------------------------
        # Plot results
        # --------------------------------------------------

        fig, ax = plt.subplots(1, 3, figsize=(15, 4))

        levels = 30
        vmax = max(np.max(np.abs(exact_sol)), np.max(np.abs(p_interior)))
        vmin = -vmax

        cf0 = ax[0].contourf(X, Y, exact_sol, levels=levels, vmin=vmin, vmax=vmax, cmap='seismic')
        ax[0].set_title("Analytical solution")
        fig.colorbar(cf0, ax=ax[0])

        cf1 = ax[1].contourf(X, Y, p_interior[0, :, :], levels=levels, vmin=vmin, vmax=vmax, cmap='seismic')
        ax[1].set_title(fr"Numerical solution")
        fig.colorbar(cf1, ax=ax[1])

        cf2 = ax[2].contourf(X, Y, error, levels=levels, cmap='seismic')
        ax[2].set_title("Error")
        fig.colorbar(cf2, ax=ax[2])

        for a in ax:
            a.set_xlabel(r"$x$")
            a.set_ylabel(r"$y$")
            a.set_aspect("equal")

        fig.savefig(CWD / "poisson_test.pdf", bbox_inches='tight', dpi=1000)

    return L2_error, Linf_error, iterations


# --------------------------------------------------
# Grid convergence study
# --------------------------------------------------

grid_sizes = [16, 32, 64, 128]

results = []

for N in grid_sizes:

    make_plot = N == 64
    L2_error, Linf_error, iterations = run_case(N, make_plot)

    results.append((N, L2_error, Linf_error, iterations))

    print(
        f"N = {N:4d} | "
        f"L2 = {L2_error:.6e} | "
        f"Linf = {Linf_error:.6e} | "
        f"Iterations = {iterations}"
    )



# --------------------------------------------------
# Plot grid convergence
# --------------------------------------------------

N_values = np.array([r[0] for r in results])
L2_errors = np.array([r[1] for r in results])

h_values = 1.0 / N_values

# Second-order reference line, anchored at finest grid
h_ref = [
    10**(0.5 * (np.log10(h_values[i]) + np.log10(h_values[i+1])))
    for i in [0, -2]]
reference = 0.8 * L2_errors[0] * (h_ref / h_ref[0])**2

fig, ax = plt.subplots(figsize=(8, 5))

ax.loglog(
    h_values,
    L2_errors,
    '-o',
)

ax.loglog(
    h_ref,
    reference,
    'k--',
    label=r'$O(h^2)$',
)

ax.set_xlabel(r'Grid spacing $h$')
ax.set_ylabel(r'$L^2$ error')
ax.set_title('Poisson Solver Grid Convergence')

ax.grid(True, which='both', linestyle=':')
ax.legend(frameon=False)

ax.invert_xaxis()

plt.tight_layout()
plt.savefig(CWD / "poisson_convergence.pdf")
