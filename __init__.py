"""
modlattice3d (v0.2.0): Multi-Periodic Modular Lattice Plugin for 3D Spatial Intelligence & World Models.
"""

__version__ = "0.2.0"

from .encoding import MultiPeriodicGridEncoder, fibonacci_hemisphere, generate_coprime_wavelengths
from .lattice_solver import (
    ModularLatticeRelocalizer,
    lll_reduce,
    babai_nearest_plane,
    schnorr_euchner_sphere_decode,
)
from .e8_quantizer import E8LatticeQuantizer, decode_d8, decode_e8
from .dual_quaternion import (
    from_rot_trans,
    to_rot_trans,
    normalize_dual_quaternion,
    compose_se3,
)
from .world_model_plugin import SpatialWorldModelPlugin

__all__ = [
    "__version__",
    "MultiPeriodicGridEncoder",
    "ModularLatticeRelocalizer",
    "E8LatticeQuantizer",
    "SpatialWorldModelPlugin",
    "fibonacci_hemisphere",
    "generate_coprime_wavelengths",
    "lll_reduce",
    "babai_nearest_plane",
    "schnorr_euchner_sphere_decode",
    "decode_d8",
    "decode_e8",
    "from_rot_trans",
    "to_rot_trans",
    "normalize_dual_quaternion",
    "compose_se3",
]
