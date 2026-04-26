"""
casesm — CAS Electronic Structure ML

Install:  pip install -e /path/to/casesm
Import:   from casesm.n2_data import load_n2_data
"""
__version__ = "0.1.0"

from .loc_util import Localization, get_basis_transform, get_localized_orbitals
from .dm_util import construct_dm, get_dm, get_dm_lo, orthonormalize, orthonormalize_dmlo
from .water_data import (
    ReferenceFrame,
    load_water_data,
    load_water_set,
    build_reference_frame,
    build_aligned_features,
    align_and_vext,
    make_extended_geometry,
    pyscf_bohr_to_ase,
    kabsch_rotation,
    ao_rotation_matrix,
    split_indices,
)
from .schnet_dm import LightSchNet, make_dataset, train_dm, predict_dm, ElectronicPairSchNet
