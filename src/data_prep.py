
import numpy as np
import scipy.linalg
import torch
import h5py
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader

'''
#GNN for learning CAS Natural Orbitals.#
In this file, based on the h5py file, I will read the xyz and targetted variable
and will convert that to Graph data structure.
'''

'''
Author: Bhavnesh Jangid (Jangidbhavnesh@uchicago.edu)
Data: Dec 1st, 2025
'''

# For sanity checks: 
# print("NumPy version:", np.__version__)
# print("SciPy version:", scipy.__version__)
# print("PyTorch version:", torch.__version__)
# print("PyTorch Geometric version:", torch_geometric.__version__)

# NumPy version: 2.0.0
# SciPy version: 1.15.2
# PyTorch version: 2.7.1+cu126
# PyTorch Geometric version: 2.7.0

# Define Global Variables
MAX_ATOMIC_NUM = 18

def atom_features(atomic_number):
    '''
    Generate one-hot encoding for atomic number.
    Args:
        atomic_number : int
            Atomic number of the element.
    Returns:
        z_list : torch.Tensor
            One-hot encoded atomic number.
    '''
    z_list = torch.zeros(MAX_ATOMIC_NUM)
    z_list[atomic_number - 1] = 1.0
    return z_list

def build_edge_index_from_cutoff(pos, cutoff):
    '''
    Building edge index and edge attributes based on distance cutoff.
    Args:
        pos: torch.Tensor
            [N, 3] coordinates of N-atoms (x, y, z)
    Returns:
        edge_index: torch.Tensor
            [2, E] where E is the number of edges (pairs of atoms within cutoff)
        edge_attr:  torch.Tensor
            [E, d_edge] Each edge can have d_edge features(here d_edge=1 for distance)
    '''
    natoms = pos.size(0)

    # Next: computing the pairwise distances between atoms to build edges
    diff = pos.view(natoms, 1, 3) - pos.view(1, natoms, 3)
    dist = torch.norm(diff, dim=-1)

    # Create edge index based on cutoff
    mask = (dist > 0.0) & (dist < cutoff) 
    src = torch.nonzero(mask, as_tuple=True)
    
    edge_index = torch.stack([src, dist], dim=0)
    edge_attr = dist[src, dist].unsqueeze(-1)
    return edge_index, edge_attr

def xyz_to_pyg_data(atomic_numbers, coordinates, rdm1, cuttoff):
    '''
    Converting molecular data to PyTorch Geometric Data object.
    Args:
        atomic_numbers: list of N elements
            List of atomic numbers for each atom in the molecule.
        coordinates:  np.ndarray (N, 3)
            Array of shape [N, 3] with atomic coordinates.
        rdm1: np.ndarray (n_orb, n_orb)
            n_orb: number of molecular orbitals for that molecule.
        cuttoff: float
            Cutoff distance for building edges in the molecular graph.
    Returns:
        data: torch_geometric.data.Data
            PyG Data object containing graph representation of the molecule.
    '''
    
    # Convert coordinates to torch tensor
    pos = torch.tensor(coordinates, dtype=torch.float)

    # Node features: One-hot encoding of atomic numbers
    atom_features_tot = [atom_features(atom) for atom in atomic_numbers]
    node_feature = torch.stack(atom_features_tot, dim=0)  # [N, n_atom_feat]

    # Edge index and edge attributes based on distance cutoff
    edge_index, edge_attr = build_edge_index_from_cutoff(pos, cutoff=cuttoff)

    # Flatten RDM for regression; we’ll unflatten in loss/model if needed
    rdm1_flattened = torch.tensor(rdm1, dtype=torch.float).view(-1)  # [n_orb^2]

    # Create PyG Data object
    data = Data(
        x=node_feature,         # [N, F]
        pos=pos,                # [N, 3] (not used directly, but we could)
        edge_index=edge_index,  # [2, E]
        edge_attr=edge_attr,    # [E, 1]
        y=rdm1_flattened        # [n_orb^2]
    )
    return data

class GeometryRDM1H5Dataset(Dataset):
    '''
    PyTorch Geometric Dataset for loading molecular geometries and RDM1 from HDF5 files.
    Here, I am writing this class to handle data loading and processing. That will be used 
    for the training and testing of the GNN model.
    '''
    def __init__(self, h5_file, cutoff=5.0, **kwargs):
        '''
        Args:
            h5_file: str
                Path to the HDF5 file containing molecular data.
                The HDF5 file is expected to have groups for each molecule with datasets:
                1. 'atomic_numbers': list of atomic numbers
                2. 'coordinates': np.ndarray of shape [N, 3]
                3. 'rdm1': np.ndarray of shape [n_orb, n_orb]
            cutoff: float
                Cutoff distance for building edges in the molecular graph.
        Other attributes:
            n_samples: int
                Number of samples in the dataset.
            n_atoms: int
                Number of atoms in the molecules.
            n_orb: int
                Number of molecular orbitals.
        '''
        # Initialize the parent class
        super().__init__(None, **kwargs)
        self.h5_file = h5_file
        self.cutoff = cutoff

        # Perform sanity checks on the HDF5 file
        self.sanity_checks(h5_file)

        # Set some attributes
        self.set_some_attributes()

        self.dump_info_dataset()
        
    def set_some_attributes(self):
        '''
        Set some attributes like number of samples, number of atoms, number of orbitals.
        '''
        with h5py.File(self.h5_file, "r") as f:
            xyz_ds = f["distance"]["xyz"]
            rdm_ds = f["distance"]["RDM"]
            self.n_samples = xyz_ds.shape[0]
            self.n_atoms   = xyz_ds.shape[1]
            self.n_orb     = rdm_ds.shape[1]

    def dump_info_dataset(self):
        '''
        Print dataset information.
        '''
        print("----- Dataset Information -----")
        print(f"HDF5 file: {self.h5_file}")
        print(f"Number of samples: {self.n_samples}")
        print(f"Number of atoms in the molecule: {self.n_atoms}")
        print(f"Number of orbitals for this molecule: {self.n_orb}")
        print(f"Cutoff distance for edges: {self.cutoff} Angstroms")

    @property
    def len(self):
        '''
        Returns the number of molecules in the dataset.
        '''
        nmoleculs = 0
        with h5py.File(self.h5_file, 'r') as f: nmoleculs = len(f.keys())
        return nmoleculs

    @staticmethod
    def sanity_checks(h5file):
        '''
        Perform sanity checks on the HDF5 file to ensure data integrity.
        '''
        with h5py.File(h5file, 'r') as f:
            xyz = f["distance"]["xyz"]
            rdm = f["distance"]["RDM"]
            assert xyz.ndim == 3, "xyz dataset should be 3D,(nsamples, natoms, 4)"
            assert rdm.ndim == 3, "RDM dataset should be 3D,(nsamples, norb, norb)"
            assert rdm.shape[1] == rdm.shape[2], "RDM matrices should be square."
    
    @staticmethod
    def node_features(**args):
        return atom_features(**args)

    @staticmethod
    def edge_features(**args):
        return build_edge_index_from_cutoff(**args)
    
    def construct_pyg_data(self, atomic_numbers, coordinates, rdm1, cutoff):
        '''
        Some helper function to assign the features in the data
        '''
        return xyz_to_pyg_data(atomic_numbers=atomic_numbers, coordinates=coordinates, rdm1=rdm1, cutoff=cutoff)
   
    def get(self, idx):
        """
        Returns a torch_geometric.data.Data for sample idx.
        """
        with h5py.File(self.h5_file, "r") as f:
            xyz_all = f["distance"]["xyz"]      # [n_samples, n_atoms, 4]
            rdm_all = f["distance"]["RDM"]      # [n_samples, n_orb, n_orb]
            xyz = xyz_all[idx]                  # [n_atoms, 4]
            rdm = rdm_all[idx]                  # [n_orb, n_orb]

        # TODO: Extract atomic numbers if the atomic symbols are stored instead
        atomic_numbers = xyz[:, 0].astype(int).tolist()  # [n_atoms]
        coordinates    = xyz[:, 1:4]                     # [n_atoms, 3]

        data = self.construct_pyg_data(
            atomic_numbers=atomic_numbers,
            coordinates=coordinates,
            rdm1=rdm,
            cutoff=self.cutoff,
        )
        data.idx = int(idx)
        return data
    
# Example usage:
# Pass the h5 file and create the dataset.
dataset = GeometryRDM1H5Dataset("myfile.h5", cutoff=5.0)

'''
# To get the graph data for the nth molecule:
data = dataset.get(n)
print(data) # prints the PyG Data object with node features, edge index, edge attributes, and target RDM1
print(data.x)          # Node features
print(data.edge_index) # Edge indices
print(data.edge_attr)  # Edge attributes
print(data.y)          # Target RDM1
'''
