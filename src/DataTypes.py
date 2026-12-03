from __future__ import annotations

from collections.abc import Callable
from typing import get_type_hints, Generic, TypeVar, Protocol, Any
from dataclasses import dataclass, field, fields

from pathlib import Path
import numpy as np

from src.IO.Read_Input_File import read_input_file
from src.lsolver.CG_preconditioners import PRECONDITIONERS


def _coerce(value: str, field_type) -> Any:
    """Shared by Parameters, SORparams, CGparams: convert a raw string from
    the input file into the type the dataclass field expects."""
    if value is None or str(value).strip().lower() == "none":
        return None
    if field_type in (int, int | None):
        return int(float(value))   # float() first so "1e5" parses, not just "100000"
    if field_type in (float, float | None):
        return float(value)
    if field_type is Path:
        return Path(value)
    if field_type is str:
        return str(value)
    return value


@dataclass
class Parameters:
    # grid parameters
    xmin: float
    xmax: float
    
    ymin: float
    ymax: float
    
    zmin: float
    zmax: float
    
    # `NX` (etc.) is the number of physical cell centers, so there are physical `NX+1` cell faces,
    # and `NX+2` cell centers with ghosts included.
    NX: int     
    NY: int     
    NZ: int     

    # number of ghost cells on each boundary (uniform across coordinates, ok to be 1)
    nghost: int

    # time parameters
    time_max:   float
    CFL:        float | None
    output_time_interval: float

    # Governing dimensionless parameters
    Re: float       # Reynolds number

    # # initial condition
    # vel_IC_func_idx:    int

    # velocity BCs: may be "NOSLIP", or "PERIODIC"
    XBC: str
    YBC: str
    ZBC: str

    # name that points to the linear solver for Poisson equation. 
    # Must be one of {"SOR", "CG"}
    lsolver: str

    # path and name to write data
    out_dir: Path | None
    out_name: str | None

    # --------------------- optional args
    # set constant time step if not `None`
    dt:         float | None = None

    @classmethod
    def from_input_file(cls, input_file: Path, **kwargs) -> Parameters:
        defaults = dict(read_input_file(input_file)["PARAMETERS"])

        # Explicit keyword arguments take precedence
        inputs = defaults | kwargs

        # Resolve type annotations (including postponed annotations)
        hints = get_type_hints(cls)

        for field in fields(cls):
            name = field.name

            if name not in inputs:
                continue

            inputs[name] = _coerce(inputs[name], hints[name])

        return cls(**inputs)


@dataclass
class Grid3d:
    """
    Convention:
    -----------
    Staggered grid xu, yv, zw containing cell faces in x-, y-, z-directions
    and xc, yc, zc containing cell centers in each direction.

    IMPORTANT: Setting NX, NY, NZ as the number of physical cell-centers in each direction.
    Thus there will be Ni+1 cell faces in each dimension.
    I.e., the number of cell centers is equivalent to the number of *intervals* between the cell faces, 
    so dx = Lx / NX.

    ALSO: will have a ghost cell center on each boundary --> Ni+2 total cell centers.
    """

    params: Parameters

    nghost: int = field(init=False)

    dx: float = field(init=False)
    idx:float = field(init=False)
    Lx: float = field(init=False)
    NX: float = field(init=False)
    xu: np.ndarray = field(init=False)
    xc: np.ndarray = field(init=False)

    dy: float = field(init=False)
    idy:float = field(init=False)
    Ly: float = field(init=False)
    NY: float = field(init=False)
    yv: np.ndarray = field(init=False)
    yv: np.ndarray = field(init=False)

    dz: float = field(init=False)
    idz:float = field(init=False)
    Lz: float = field(init=False)
    NZ: float = field(init=False)
    zw: np.ndarray = field(init=False)
    zw: np.ndarray = field(init=False)

    def __post_init__(self):
        params = self.params

        nghost = params.nghost
        self.nghost = nghost

        self.NX = params.NX
        self.Lx = params.xmax - params.xmin
        self.dx = self.Lx / params.NX
        self.idx= params.NX / self.Lx       
        # cell faces: include ghost nodes. only used when a velocity component is periodic, 
        # and the lower boundary node needs to be evolved.
        self.xu = params.xmin + self.dx * np.arange(-nghost, params.NX+1 + nghost) 
        self.xc = params.xmin + self.dx * (0.5 + np.arange(-nghost, params.NX + nghost))

        self.NY = params.NY
        self.Ly = params.ymax - params.ymin
        self.dy = self.Ly / params.NY
        self.idy= params.NY / self.Ly
        self.yv = params.ymin + self.dy * np.arange(-nghost, params.NY+1 + nghost)
        self.yc = params.ymin + self.dy * (0.5 + np.arange(-nghost, params.NY + nghost))

        self.NZ = params.NZ
        self.Lz = params.zmax - params.zmin
        self.dz = self.Lz / params.NZ
        self.idz= params.NZ / self.Lz
        self.zw = params.zmin + self.dz * np.arange(-nghost, params.NZ+1 + nghost)
        self.zc = params.zmin + self.dz * (0.5 + np.arange(-nghost, params.NZ + nghost))


@dataclass
class VelocityComponent:
    # String identifying the component ('u', 'v', or 'w')
    component: str

    # 3D velocity field and RHS arrays (initialized later)
    data:       np.ndarray = field(init=False, default=None)
    data_old:   np.ndarray = field(init=False, default=None)
    data_bc:    np.ndarray = field(init=False, default=None)
    rhs:        np.ndarray = field(init=False, default=None)


@dataclass
class VelocityVector:
    u: VelocityComponent = field(
        default_factory=lambda: VelocityComponent(component='u')
    )
    v: VelocityComponent = field(
        default_factory=lambda: VelocityComponent(component='v')
    )
    w: VelocityComponent = field(
        default_factory=lambda: VelocityComponent(component='w')
    )


@dataclass
class Pressure:
    p_data: np.ndarray = field(init=False, default=None)
    rhs:    np.ndarray = field(init=False, default=None)


@dataclass 
class WallVelocity:
    u: float = 0.0
    v: float = 0.0
    w: float = 0.0


_WALL_NAMES = ("NORTH", "SOUTH", "EAST", "WEST", "FRONT", "BACK")
@dataclass
class WallVelocities:
    # Wall velocity values
    # 'North, South, East, West, Front, Back'
    # These only get taken into account for the tangential velocity on each wall.
    # If a boundary is periodic, these are ignored.
    # If a boundary is solid, the normal velocity is zero no matter the wall velocity.

    # X: East, West
    # Y: North, South
    # Z: Front, Back

    # Each wall may have a velocity comonent in two tangential directions
    NORTH:  WallVelocity = field(default_factory=WallVelocity)
    SOUTH:  WallVelocity = field(default_factory=WallVelocity)
    FRONT:  WallVelocity = field(default_factory=WallVelocity)
    BACK:   WallVelocity = field(default_factory=WallVelocity)
    EAST:   WallVelocity = field(default_factory=WallVelocity)
    WEST:   WallVelocity = field(default_factory=WallVelocity)

    
    @classmethod
    def from_input_file(cls, input_file: Path, **kwargs) -> WallVelocities:
        parser = read_input_file(input_file)
        walls = {}
        for name in _WALL_NAMES:
            section = f"WALL_{name}"
            if parser.has_section(section):
                raw = dict(parser[section])
                walls[name] = WallVelocity(**{k: float(v) for k, v in raw.items()})
        walls.update(kwargs)  # explicit overrides win, same convention as Parameters
        return cls(**walls)


@dataclass(frozen=True)
class Scheme:
    timestepper: Callable[[Cart3d_bag], None]


@dataclass
class LSolverParameters:
    pass


@dataclass
class SORparams(LSolverParameters):
    omega: float
    MAX_ITER: int = 100_000
    RTOL: float = 1e-6
    ATOL: float = 1e-8

    @classmethod
    def from_input_file(cls, input_file: Path, **kwargs) -> "SORparams":
        defaults = dict(read_input_file(input_file)["SOR_PARAMETERS"])
        inputs = defaults | kwargs

        hints = get_type_hints(cls)
        for f in fields(cls):
            if f.name not in inputs:
                continue
            inputs[f.name] = _coerce(inputs[f.name], hints[f.name])

        return cls(**inputs)


@dataclass
class CGparams(LSolverParameters):
    MAX_ITER: int
    RTOL: float
    preconditioner_lookup: int | None = None
    preconditioner: Callable | None = field(init=False)

    def __post_init__(self):
        if self.preconditioner_lookup is None:
            self.preconditioner = None
        else:
            self.preconditioner = PRECONDITIONERS[self.preconditioner_lookup]

    @classmethod
    def from_input_file(cls, input_file: Path, **kwargs) -> "CGparams":
        defaults = dict(read_input_file(input_file)["CG_PARAMETERS"])
        inputs = defaults | kwargs

        hints = get_type_hints(cls)
        for f in fields(cls):
            if f.name not in inputs:
                continue
            inputs[f.name] = _coerce(inputs[f.name], hints[f.name])

        return cls(**inputs)


ParamsT = TypeVar("ParamsT", bound=LSolverParameters)
BoundarySetter = Callable[
    [np.ndarray, str, "Cart3d_bag"],
    None,
]

class LSolverIterator(Protocol[ParamsT]):
    def __call__(
            self,
            x: np.ndarray,
            b: np.ndarray,
            data_bag: Cart3d_bag,
            x_set_boundary_values: BoundarySetter,
            lsolver_params: ParamsT,
    ) -> int:
        ...

@dataclass
class LSolver(Generic[ParamsT]):
    iterator: LSolverIterator[ParamsT]
    lsolve_params: ParamsT


@dataclass
class Cart3d_bag:
    """
    The main object containing all solution data, parameters, grid, etc.
    """
    # ----------------------------------------------------
    # Determine these in from input/config files
    # ----------------------------------------------------
    params:     Parameters
    wall_vels:  WallVelocities
    poisson_solver: LSolver[SORparams] | LSolver[CGparams]

    # ----------------------------------------------------
    # These get automatically initialized in the main 
    # driver, but they are directly input into the 
    # intialization of `data_bag: Cart3d_bag`.
    # ----------------------------------------------------
    time: float

    # the `time-stepper` and rhs_function will be chosen based on params.scheme_name,\
    # which then gets fed into the dataclass `Schemes` and a lookup dictionary in `function_registry.py`
    # and are assigned to data bag in the main driver
    time_stepping_func: Callable[[Cart3d_bag], None]

    
    # ----------------------------------------------------
    # The rest get initialized after `data_bag` itself
    # is initialized
    # ----------------------------------------------------
    grid:       Grid3d   = field(init=False)
    vel_vec:    VelocityVector = field(init=False)
    pressure:   Pressure = field(init=False)

    def __post_init__(self):
        self.grid = Grid3d(self.params)
        self.vel_vec = VelocityVector()
        self.pressure = Pressure()


if __name__ == "__main__":
    pass
