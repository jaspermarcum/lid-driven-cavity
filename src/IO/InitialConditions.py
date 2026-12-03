from IPython import embed
from src.DataTypes import Cart3d_bag
import numpy as np

# ------------------------ define initial condition functions
def init_static_vel_field(data_bag: Cart3d_bag) -> None:
    vel_vec = data_bag.vel_vec

    grid = data_bag.grid
    xu, xc = grid.xu, grid.xc
    yv, yc = grid.yv, grid.yc
    zw, zc = grid.zw, grid.zc

    shapes = {
        "u": (zc.size, yc.size, xu.size),
        "v": (zc.size, yv.size, xc.size),
        "w": (zw.size, yc.size, xc.size),
    }

    bc_shape = (zc.size, yc.size, xc.size)

    for component, shape in shapes.items():
        for attr in ["data", "rhs"]:
            setattr(
                getattr(vel_vec, component),
                attr,
                np.zeros(shape).astype(np.float64)
            )
    for vel_comp in [vel_vec.u, vel_vec.v, vel_vec.w]:
        vel_comp.data_old = np.zeros_like(vel_comp.data)
        vel_comp.data_bc = np.zeros(bc_shape).astype(np.float64)

def init_static_pressure_field(data_bag: Cart3d_bag) -> None:

    grid = data_bag.grid
    xc = grid.xc
    yc = grid.yc
    zc = grid.zc

    bc_shape = (zc.size, yc.size, xc.size)

    pressure = data_bag.pressure
    pressure.p_data = np.zeros(bc_shape).astype(np.float64)
    pressure.rhs = np.zeros(bc_shape).astype(np.float64)