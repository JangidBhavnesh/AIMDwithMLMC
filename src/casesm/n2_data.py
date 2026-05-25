"""
Loader for the N2 PES dataset (geometry + LO 1-RDM + energy).

Data layout on disk (all dict-keyed by bond distance in Angstrom):
    N2geometry.npy         -> {r: [['N', (x,y,z)], ['N', (x,y,z)]]}
    DatainLO/N2DM1.*.npy  -> {'DM1_LO': {r: (n_orb, n_orb)},
                               'DM1_AO': {...}, 'AO2MO': {...}}
    N2E.*.npy              -> [{r: energy_Ha}, ...]

Typical usage::

    from casesm.n2_data import load_n2_data, coulomb_features

    bonds, positions, dm_lo, energies = load_n2_data()
    X = coulomb_features(bonds)        # (N, 3) Coulomb matrix upper-tri
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

_DEFAULT_DATA_ROOT = Path(__file__).parent.parent.parent / "data" / "N2PES"


def load_n2_data(
    data_root: str | Path | None = None,
    basis: str = "cc-pvdz",
    r_min: float = 0.9,
    r_max: float = 8.0,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Load aligned N2 PES data.

    Parameters
    ----------
    data_root : path
        Directory containing N2geometry.npy, N2E.*.npy, and DatainLO/.
        Defaults to ``initialtests/N2PES`` relative to the repo root.
    basis : str
        Basis-set label used in the file names.
    r_min, r_max : float
        Bond-distance window (Angstrom) to keep.

    Returns
    -------
    bonds : ndarray (N,)
        Sorted bond distances in Angstrom.
    positions : list of ndarray (2, 3)
        Cartesian coordinates for each sample.
    dm_lo : ndarray (N, n_orb, n_orb)
        1-RDM in the localized-orbital basis.
    energies : ndarray (N,)
        CASSCF energies in Hartree.
    """
    data_root = Path(data_root) if data_root is not None else _DEFAULT_DATA_ROOT

    geom_raw = np.load(data_root / "N2geometry.npy", allow_pickle=True).item()
    dm_raw = np.load(
        data_root / "DatainLO" / f"N2DM1.{basis}.npy", allow_pickle=True
    ).item()["DM1_LO"]
    E_raw = np.load(data_root / f"N2E.{basis}.npy", allow_pickle=True)[0]
    # dm_keys = np.load(
    #     data_root / "DatainLO" / f"N2DM1.{basis}.npy", allow_pickle=True
    # ).item().keys()
    # print("Available DM keys:", dm_keys)
    common = sorted(set(geom_raw) & set(dm_raw) & set(E_raw))
    common = [b for b in common if r_min <= float(b) <= r_max]

    bonds, positions, dms, energies = [], [], [], []
    for b in common:
        bonds.append(float(b))
        pos = np.array([list(xyz) for _, xyz in geom_raw[b]], dtype=float)
        positions.append(pos)
        dms.append(np.asarray(dm_raw[b], dtype=float))
        energies.append(float(E_raw[b]))

    return (
        np.array(bonds),
        positions,
        np.array(dms),
        np.array(energies),
    )


def load_lif_data( data_root: str | Path | None = None, basis: str = "cc-pvdz", 
                  state: int = 0, r_min: float = 0.9, r_max: float = 8.0):
    
    '''
    Load the LiF data (geometry + LO 1-RDM + energy) from disk, and align them by bond distance.
    '''
    print(f"Loading LiF data from {data_root} with basis {basis}...")
    data_root = Path(data_root) if data_root is not None else _DEFAULT_DATA_ROOT

    geofile = data_root / f"LiFgeometry.npy"
    dmfile = data_root / f"LiFDM1.{basis}.npy"
    Efile = data_root / f"LiFE.{basis}.npy"

    geom_raw = np.load(geofile, allow_pickle=True).item()
    dm_raw = np.load(dmfile, allow_pickle=True).item()["DM1_LO"]
    E_raw  = np.load(Efile, allow_pickle=True).item()

    statelist = dm_raw[round(r_min, 3)].keys()
    assert state in statelist, f"Requested state {state} not found. Available states: {statelist}"

    # Adjust the r_min/r_max if they are outside the data range, and warn the user
    distance_cov = list(geom_raw.keys())
    if r_min < min(distance_cov) or r_max > max(distance_cov):
        r_min = max(r_min, min(distance_cov))
        r_max = min(r_max, max(distance_cov))
        print(f"Warning: requested r_min/r_max adjusted to data range: {r_min} – {r_max} Å")

    else:
        print(f"Requested r_min/r_max: {r_min} – {r_max} Å within data range: {min(distance_cov)} – {max(distance_cov)} Å")

    # Find common bond distances across all datasets and filter by r_min/r_max
    common = sorted(set(geom_raw) & set(dm_raw) & set(E_raw))
    common = [b for b in common if r_min <= float(b) <= r_max]

    bonds, positions, dms, energies = [], [], [], []
    
    for b in common:
        bonds.append(float(b))
        pos = np.array([list(xyz) for _, xyz in geom_raw[b]], dtype=float)
        positions.append(pos)
        dms.append(np.asarray(dm_raw[b][state], dtype=np.float64)) # Note there are three types of DM1_LO: 'avg', 'singlet-1', 'singlet-2'. We will use the average for now, but can experiment with the others later.
        
        if state == 'avg':
            energies.append((E_raw[b])) # This corresponds to singlet 1 and singlet-2 states
        else:
            energies.append(float(E_raw[b][int(state)])) # This corresponds to the individual singlet states

    bonds = np.array(bonds)
    positions = np.array(positions)
    dms = np.array(dms)
    energies = np.array(energies)

    print("Loaded {} samples with bond distances from {:.3f} to {:.3f} Å".format(len(bonds), bonds.min(), bonds.max()))
    return bonds, positions, dms, energies

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def coulomb_features(bonds: np.ndarray, Z: int = 7) -> np.ndarray:
    """Sorted Coulomb matrix upper-triangle for a homonuclear diatomic.

    For N2: diagonal = 0.5 * Z^2.4, off-diagonal = Z^2 / r.
    Returns shape (N, 3): [diag, off-diag, diag]

    Parameters
    ----------
    bonds : ndarray (N,)
        Bond distances in Angstrom.
    Z : int
        Atomic number (default 7 for nitrogen).
    """
    diag = 0.5 * Z**2.4
    off = Z * Z / bonds
    return np.column_stack([
        np.full(len(bonds), diag),
        off,
        np.full(len(bonds), diag),
    ])


def coulomb_features(bonds: np.ndarray, Z: int = 7) -> np.ndarray:
    """Sorted Coulomb matrix upper-triangle for a homonuclear diatomic.

    For N2: diagonal = 0.5 * Z^2.4, off-diagonal = Z^2 / r.
    Returns shape (N, 3): [diag, off-diag, diag]

    Parameters
    ----------
    bonds : ndarray (N,)
        Bond distances in Angstrom.
    Z : int
        Atomic number (default 7 for nitrogen).
    """
    diag = 0.5 * Z**2.4
    off = Z * Z / bonds
    return np.column_stack([
        np.full(len(bonds), diag),
        off,
        np.full(len(bonds), diag),
    ])

def distance_features(bonds: np.ndarray) -> np.ndarray:
    """Simple polynomial features [r, 1/r, r^2] — (N, 3)."""
    return np.column_stack([bonds, 1.0 / bonds, bonds**2])


def train_test_split(
    bonds: np.ndarray,
    *arrays,
    n_train: int | None = None,
    train_frac: float = 0.7,
    random_state: int = 42,
    strategy: str = "random",
) -> tuple:
    """Split N2 data into train/test.

    Parameters
    ----------
    bonds : ndarray (N,)
    *arrays : additional arrays of the same first dimension
    n_train : int | None
        Fixed training set size; overrides train_frac.
    train_frac : float
        Fraction of data used for training (if n_train is None).
    random_state : int
    strategy : {'random', 'dissociation'}
        'random'       — standard random split.
        'dissociation' — train on r < median, test on r >= median
                         (tests extrapolation to dissociation region).

    Returns
    -------
    Tuple of (train_idx, test_idx, *[train_X, test_X for X in arrays])
    """
    N = len(bonds)
    rng = np.random.default_rng(random_state)

    if strategy == "dissociation":
        mid = np.median(bonds)
        train_idx = np.where(bonds <= mid)[0]
        test_idx = np.where(bonds > mid)[0]
    else:
        idx = rng.permutation(N)
        n_tr = n_train if n_train is not None else int(N * train_frac)
        train_idx = idx[:n_tr]
        test_idx = idx[n_tr:]

    result = [train_idx, test_idx]
    for arr in arrays:
        arr = np.asarray(arr)
        result.extend([arr[train_idx], arr[test_idx]])
    return tuple(result)


def build_ase_db(
    datapath: str | Path,
    bonds: np.ndarray,
    positions: list[np.ndarray],
    dm_lo: np.ndarray,
    property_name: str = "hamiltonian",
    overwrite: bool = False,
) -> None:
    """Write N2 data to a SchNetPack ASE database.

    Parameters
    ----------
    datapath : path
        Output .db file path.
    bonds, positions, dm_lo
        Arrays as returned by :func:`load_n2_data`.
    property_name : str
        Key used for the DM in the database.
    overwrite : bool
        If True, delete the existing file first.
    """
    from ase import Atoms
    from schnetpack.data import ASEAtomsData

    datapath = Path(datapath)
    if overwrite and datapath.exists():
        datapath.unlink()

    atoms_list, property_list = [], []
    for i, (pos, dm) in enumerate(zip(positions, dm_lo)):
        atoms = Atoms(numbers=[7, 7], positions=pos, pbc=False)
        F = np.asarray(dm, dtype=np.float64)
        F = 0.5 * (F + F.T)
        atoms_list.append(atoms)
        property_list.append({property_name: F})

    dataset = ASEAtomsData.create(
        str(datapath),
        distance_unit="Ang",
        property_unit_dict={property_name: "Hartree"},
    )
    dataset.add_systems(property_list, atoms_list)
    print(f"Wrote {len(dataset)} samples → {datapath}")
