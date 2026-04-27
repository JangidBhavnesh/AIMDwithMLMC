"""
PyTorch Geometric dataset for loading molecular geometries and 1-RDMs from HDF5.
"""
import numpy as np
import torch
import h5py
from torch_geometric.data import Data, Dataset

MAX_ATOMIC_NUM = 18


def atom_features(atomic_number):
    """One-hot encoding for atomic number (1-indexed, max MAX_ATOMIC_NUM)."""
    z_list = torch.zeros(MAX_ATOMIC_NUM)
    z_list[atomic_number - 1] = 1.0
    return z_list


def build_edge_index_from_cutoff(pos, cutoff):
    """Build edge_index and edge_attr (distances) from a distance cutoff.

    Args:
        pos : Tensor [N, 3]
        cutoff : float

    Returns:
        edge_index : Tensor [2, E]
        edge_attr  : Tensor [E, 1]  (pairwise distances)
    """
    natoms = pos.size(0)
    diff = pos.view(natoms, 1, 3) - pos.view(1, natoms, 3)
    dist = torch.norm(diff, dim=-1)  # [N, N]

    mask = (dist > 0.0) & (dist < cutoff)
    row, col = torch.where(mask)

    edge_index = torch.stack([row, col], dim=0)   # [2, E]
    edge_attr = dist[row, col].unsqueeze(-1)       # [E, 1]
    return edge_index, edge_attr


def xyz_to_pyg_data(atomic_numbers, coordinates, rdm1, cutoff):
    """Convert a single molecule to a PyG Data object.

    Args:
        atomic_numbers : list[int]  length N
        coordinates    : np.ndarray [N, 3]
        rdm1           : np.ndarray [n_orb, n_orb]
        cutoff         : float

    Returns:
        data : torch_geometric.data.Data
    """
    pos = torch.tensor(coordinates, dtype=torch.float)
    node_features = torch.stack([atom_features(z) for z in atomic_numbers])
    edge_index, edge_attr = build_edge_index_from_cutoff(pos, cutoff)
    y = torch.tensor(rdm1, dtype=torch.float).view(-1)

    return Data(
        x=node_features,
        pos=pos,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
    )


class GeometryRDM1H5Dataset(Dataset):
    """PyG Dataset backed by an HDF5 file with groups 'distance/xyz' and 'distance/RDM'.

    Expected HDF5 layout::

        /distance/xyz   : float32 [n_samples, n_atoms, 4]   (col 0 = atomic number)
        /distance/RDM   : float32 [n_samples, n_orb, n_orb]
    """

    def __init__(self, h5_file, cutoff=5.0, **kwargs):
        super().__init__(None, **kwargs)
        self.h5_file = h5_file
        self.cutoff = cutoff
        self._validate(h5_file)
        self._set_attributes()

    def _validate(self, h5file):
        with h5py.File(h5file, "r") as f:
            xyz = f["distance"]["xyz"]
            rdm = f["distance"]["RDM"]
            assert xyz.ndim == 3, "xyz must be 3-D: (n_samples, n_atoms, 4)"
            assert rdm.ndim == 3, "RDM must be 3-D: (n_samples, n_orb, n_orb)"
            assert rdm.shape[1] == rdm.shape[2], "RDM must be square."

    def _set_attributes(self):
        with h5py.File(self.h5_file, "r") as f:
            self.n_samples = f["distance"]["xyz"].shape[0]
            self.n_atoms = f["distance"]["xyz"].shape[1]
            self.n_orb = f["distance"]["RDM"].shape[1]

    def __repr__(self):
        return (
            f"GeometryRDM1H5Dataset(n={self.n_samples}, "
            f"n_atoms={self.n_atoms}, n_orb={self.n_orb}, cutoff={self.cutoff})"
        )

    def len(self):
        return self.n_samples

    def get(self, idx):
        with h5py.File(self.h5_file, "r") as f:
            xyz = f["distance"]["xyz"][idx]   # [n_atoms, 4]
            rdm = f["distance"]["RDM"][idx]   # [n_orb, n_orb]

        atomic_numbers = xyz[:, 0].astype(int).tolist()
        coordinates = xyz[:, 1:4]

        data = xyz_to_pyg_data(atomic_numbers, coordinates, rdm, self.cutoff)
        data.idx = int(idx)
        return data
