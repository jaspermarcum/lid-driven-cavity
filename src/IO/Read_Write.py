from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Type, TypeVar, Union
from dataclasses import asdict, is_dataclass

import h5py
import numpy as np

from src.DataTypes import (
    Cart3d_bag,
    Parameters
)

T = TypeVar("T")


def save_parameters(h5group: h5py.Group, params: "Parameters") -> None:
    if not is_dataclass(params):
        raise TypeError("params must be a dataclass instance")

    for key, value in asdict(params).items():
        if value is None:
            h5group.attrs[key] = "__None__"
        elif isinstance(value, Path):
            h5group.attrs[key] = str(value)
        elif isinstance(value, (int, float, bool, str, np.ndarray)):
            h5group.attrs[key] = value
        elif isinstance(value, (list, tuple)):
            h5group.attrs[key] = np.array(value)
        else:
            h5group.attrs[key] = str(value)


def load_parameters(h5group: h5py.Group, ParametersClass: Type[T]) -> T:
    field_types = {f.name: f.type for f in dataclasses.fields(ParametersClass)}
    kwargs: Dict[str, Any] = {}
    for key, value in h5group.attrs.items():
        if isinstance(value, bytes):
            value = value.decode()
        if isinstance(value, str) and value == "__None__":
            value = None
        elif field_types.get(key) == Path and value is not None:
            value = Path(value)
        elif isinstance(value, np.ndarray):
            value = tuple(value.tolist())  # restores conc_IC_func_idx as a tuple
        kwargs[key] = value
    return ParametersClass(**kwargs)


class Writer:
    """
    HDF5 writer for the 3D incompressible Navier-Stokes solver.

    Each snapshot is its own, fully self-contained file: "Data_{idx}.h5".
    There is no /snap_idx/ group -- u, v, w, p, time, grid, post_process and
    parameters all sit at that file's root, so any single snapshot can be
    read, moved, or deleted independently with no reference to the others.

    File layout (identical in every Data_{idx}.h5)
    -----------
    /parameters                 (attrs)   -- the Parameters dataclass
    /grid                       (group)   -- xc, xu, yc, yv, zc, zw (ghosts stripped)
    /u, /v, /w, /p              (datasets)-- physical field, ghosts stripped
    /time                       (dataset)
    /post_process               (group)   -- e.g. vorticity, streamfunction (added later)

    `filename` is used as the naming template: its stem is reused as
    "<stem>_<idx><suffix>" for every snapshot file, placed alongside it.
    E.g. Writer("run1/Data.h5", bag) -> run1/Data_0.h5, run1/Data_1.h5, ...

    Slicing convention
    ------------------
    Let G = params.nghost. For a direction with N physical cells/intervals,
    face-centered arrays have length N + 1 + 2G and cell-centered arrays have
    length N + 2G. In both cases the slice G : G + N + 1 gives exactly what we
    want:
      - face-centered: all N+1 physical faces, nothing else.
      - cell-centered: all N physical interior cells, plus the single ghost
        cell at the upper boundary (as requested).
    So the *same* slice object is used per-axis regardless of whether the
    quantity living on that axis is face- or cell-centered.
    """

    def __init__(self, filename: Union[str, Path], data_bag: "Cart3d_bag") -> None:
        self.filename: Path = Path(filename)
        self._counter: int = 0

        params = data_bag.params
        G: int = params.nghost

        # one slice per spatial axis, reused for both face- and cell-centered data
        self._sx = slice(G, G + params.NX + 1)
        self._sy = slice(G, G + params.NY + 1)
        self._sz = slice(G, G + params.NZ + 1)

    def _make_filename(self, idx: int) -> Path:
        """<stem>_<idx><suffix>, placed next to self.filename."""
        return self.filename.with_name(f"{self.filename.stem}_{idx}{self.filename.suffix}")

    def write(
        self,
        data_bag: "Cart3d_bag",
        post_process: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """
        Write one snapshot to its own file: <stem>_<counter><suffix>.
        Includes parameters and grid in every file, so each is self-contained.

        Parameters
        ----------
        data_bag : Cart3d_bag
            Current state. Uses data_bag.params, data_bag.grid, data_bag.time,
            data_bag.vel_vec.{u,v,w}.data, and data_bag.pressure.p_data.
        post_process : dict[str, np.ndarray], optional
            Extra fields (e.g. {"vorticity_z": omega_z}) to stash under this
            snapshot's "post_process" group. Arrays are stored as given --
            slice them yourself beforehand if you want ghosts stripped.
        """
        sx, sy, sz = self._sx, self._sy, self._sz

        params = data_bag.params
        grid = data_bag.grid
        u = data_bag.vel_vec.u.data
        v = data_bag.vel_vec.v.data
        w = data_bag.vel_vec.w.data
        p = data_bag.pressure.p_data
        t = data_bag.time

        fname = self._make_filename(self._counter)
        with h5py.File(fname, "w") as f:
            f.attrs["index"] = self._counter

            param_grp = f.create_group("parameters")
            save_parameters(param_grp, params)

            grid_grp = f.create_group("grid")
            grid_grp.create_dataset("xc", data=grid.xc[sx])
            grid_grp.create_dataset("xu", data=grid.xu[sx])
            grid_grp.create_dataset("yc", data=grid.yc[sy])
            grid_grp.create_dataset("yv", data=grid.yv[sy])
            grid_grp.create_dataset("zc", data=grid.zc[sz])
            grid_grp.create_dataset("zw", data=grid.zw[sz])

            f.create_dataset("time", data=t)
            # arrays are stored (z, y, x); u lives on xu in x, v on yv in y, w on zw in z
            f.create_dataset("u", data=u[sz, sy, sx])
            f.create_dataset("v", data=v[sz, sy, sx])
            f.create_dataset("w", data=w[sz, sy, sx])
            f.create_dataset("p", data=p[sz, sy, sx])

            pp_grp = f.create_group("post_process")
            if post_process:
                for name, arr in post_process.items():
                    pp_grp.create_dataset(name, data=arr)

        self._counter += 1

    def add_post_process(self, snap_index: int, fields: Dict[str, np.ndarray]) -> None:
        """
        Append post-processed fields (vorticity, streamfunction, ...) to an
        existing snapshot file after the fact, e.g. once you've written the
        analysis code but already have files on disk.

        fields : dict[str, np.ndarray]
            name -> array to store under that snapshot file's "post_process" group
        """
        fname = self._make_filename(snap_index)
        with h5py.File(fname, "a") as f:
            pp_grp = f.require_group("post_process")
            for name, arr in fields.items():
                if name in pp_grp:
                    del pp_grp[name]
                pp_grp.create_dataset(name, data=arr)