"""Pixel centres are integer (column, row), with top left (0, 0).

For local unit (x,y,-z), project to centre + f*(x,-y)/(z+xi).
Pinhole: xi=0, f=H/(2 tan(fovy/2)), z>0, closed sensor rectangle, centre ((W-1)/2, (H-1)/2).
Calibrated pinhole (MJCF sensorsize): fx, fy and the optical centre (cx-1/2, cy-1/2) of
layout_render.pinhole, so the column is cx-1/2+fx*x/z and the row cy-1/2-fy*y/z.
Fisheye: unified spherical model, f=xi*min(W,H)/2, 0.5<=xi<=1.
The closed front hemisphere maps monotonically onto the inscribed disk:
r=f*sin(theta)/(cos(theta)+xi), stereographic at xi=1. At the axis r=0.
For normalized image displacement (u,v) with v up, s=u*u+v*v,
lambda=(xi+sqrt(1+(1-xi*xi)*s))/(1+s); local ray=(lambda*u,
lambda*v,xi-lambda). Invalid queries return false and zero payloads.
"""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.types import Binding

STAGES = ('mj_kinematics', 'mj_camlight')
BINDING = Binding('camera_lens', ('cam_xpos', 'cam_xmat', 'pixels'), ('ray_pnt', 'ray_vec', 'valid'))
PROJECT = Binding('camera_project', ('cam_xpos', 'cam_xmat', 'points'), ('pixels', 'valid'))


@dataclass(frozen=True)
class Lens:
    kind: str = 'pinhole'
    xi: float = 0.

    def __post_init__(self):
        if not isinstance(self.kind, str):
            raise TypeError('kind must be a string')
        if isinstance(self.xi, (bool, np.bool_)) or not isinstance(self.xi, (float, int, np.floating, np.integer)):
            raise TypeError('xi must be a real scalar')
        if not ((self.kind == 'pinhole' and self.xi == 0) or (self.kind == 'fisheye' and .5 <= self.xi <= 1)):
            raise ValueError('expected pinhole xi=0 or fisheye xi in [0.5, 1]')


@dataclass(frozen=True)
class Camera:
    """One camera's lens. ``focal`` is the focal length in pixels (columns for a calibrated camera).

    A calibrated pinhole also has ``focal_y`` (rows) and ``centre``, the (column, row) of its optical axis in
    pixel-centre coordinates; without them the pixels are square and the axis is the image centre.
    """
    width: int
    height: int
    focal: float
    xi: float
    focal_y: float | None = None
    centre: tuple[float, float] | None = None

    @property
    def focals(self):
        """(column, row) focal lengths in pixels."""
        return self.focal, self.focal if self.focal_y is None else self.focal_y

    @property
    def principal(self):
        """(column, row) of the optical axis, top-left pixel centre (0, 0)."""
        return ((self.width - 1) / 2, (self.height - 1) / 2) if self.centre is None else self.centre


@dataclass(frozen=True)
class Query:
    cam_xpos: np.ndarray
    cam_xmat: np.ndarray
    pixels: np.ndarray | None = None
    points: np.ndarray | None = None
    valid: np.ndarray | None = None
    ray_pnt: np.ndarray | None = None
    ray_vec: np.ndarray | None = None

    @property
    def dtype(self):
        return self.cam_xpos.dtype

    @property
    def nenv(self):
        return len(self.cam_xpos)

    def replace(self, **fields):
        return replace(self, **fields)
