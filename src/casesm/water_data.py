"""
Loader and feature-builder for the H₂O CAS-MD dataset.

Mirrors the QMLearn refqmmol pattern exactly:
  - a ReferenceFrame (the refqmmol analogue) fixes the alignment target and LO basis
  - vext (nuclear-attraction integrals at the Kabsch-aligned geometry) is the feature vector
  - dm_ao is rotated to the reference frame via the AO Wigner D-matrix, then projected to LO

This is the casesm equivalent of:
    qmmol = refqmmol.duplicate(ase_atoms)   # aligns via minimize_rmsd_operation
    X     = qmmol.vext                      # int1e_nuc at aligned geometry
    U     = rotation2rotmat(qmmol.op_rotate, ref_mol)
    dm_ao_ref = U @ dm_ao_native @ U.T
    dm_lo_ref = lo2ao @ dm_ao_ref @ lo2ao.T

Data layout on disk (set_1 .. set_4 under DATA_ROOT):
    H2O_CAS_NVE_geom.xyz.npy   {step: PySCF atom list, Bohr}
    H2O_CAS_NVE_dm.npy         {step: {'dm_ao': ..., 'dm_lo': ..., 'ao2lo': ...}}
    H2O_CAS_NVE_energies.npy   {step: {'casscf': float}}

Typical usage::

    from casesm.water_data import load_water_data, build_reference_frame, build_aligned_features

    geoms, dm_ao, energies = load_water_data(['set_1', 'set_2', 'set_3'])
    ref = build_reference_frame()
    X, dm_lo_ref, aligned_pos = build_aligned_features(geoms, dm_ao, ref)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.units import Bohr

_DEFAULT_DATA_ROOT = Path("/Users/aniruddha/Developer/ml_fock/water")


# ---------------------------------------------------------------------------
# Reference frame (refqmmol analogue)
# ---------------------------------------------------------------------------

@dataclass
class ReferenceFrame:
    """Everything needed to align a new geometry and evaluate vext.

    Attributes
    ----------
    atoms     : ASE equilibrium H₂O (Å)
    pyscf_mol : PySCF Mole at the reference geometry
    ao2lo     : (nao, nao) AO → LO transformation (meta-Löwdin)
    lo2ao     : (nao, nao) = ao2lo.T @ S — the LO-frame projector
                dm_lo = lo2ao @ dm_ao @ lo2ao.T
    S         : (nao, nao) AO overlap matrix
    vext      : (nao, nao) nuclear-attraction integrals at reference geometry
    nao       : number of AOs
    basis     : basis-set label (string)
    """
    atoms: Atoms
    pyscf_mol: object
    ao2lo: np.ndarray
    lo2ao: np.ndarray
    S: np.ndarray
    vext: np.ndarray
    nao: int
    basis: str


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def pyscf_bohr_to_ase(pyscf_atom_list) -> Atoms:
    """Convert PySCF internal atom list (Bohr) to ASE Atoms (Å)."""
    syms = [s for s, _ in pyscf_atom_list]
    pos  = np.array([c for _, c in pyscf_atom_list]) * Bohr
    return Atoms(symbols=syms, positions=pos)


def load_water_set(
    set_name: str,
    data_root: str | Path | None = None,
    stride: int = 1,
) -> tuple[list, list[np.ndarray], list[float]]:
    """Load one MD set.

    Parameters
    ----------
    set_name  : 'set_1', 'set_2', 'set_3', or 'set_4'
    data_root : path to the water/ directory
    stride    : keep every stride-th frame

    Returns
    -------
    geoms    : list of PySCF atom lists (Bohr)
    dm_ao    : list of ndarray (nao, nao)
    energies : list of float (Ha)
    """
    data_root = Path(data_root) if data_root is not None else _DEFAULT_DATA_ROOT
    base = data_root / set_name

    geom_raw = np.load(base / "H2O_CAS_NVE_geom.xyz.npy",  allow_pickle=True).item()
    dm_raw   = np.load(base / "H2O_CAS_NVE_dm.npy",        allow_pickle=True).item()
    en_raw   = np.load(base / "H2O_CAS_NVE_energies.npy",  allow_pickle=True).item()

    steps = sorted(geom_raw.keys())[::stride]
    geoms, dm_ao, energies = [], [], []
    for s in steps:
        geoms.append(geom_raw[s])
        dm_ao.append(np.asarray(dm_raw[s]['dm_ao'], dtype=float))
        energies.append(float(en_raw[s]['casscf']))
    return geoms, dm_ao, energies


def load_water_data(
    sets: list[str],
    data_root: str | Path | None = None,
    stride: int = 1,
) -> tuple[list, list[np.ndarray], np.ndarray]:
    """Load and concatenate multiple MD sets.

    Parameters
    ----------
    sets      : list of set names, e.g. ['set_1', 'set_2', 'set_3']
    data_root : path to the water/ directory
    stride    : keep every stride-th frame per set

    Returns
    -------
    geoms    : list of PySCF atom lists (Bohr)
    dm_ao    : list of ndarray (nao, nao)
    energies : ndarray (N,) in Ha
    """
    all_geoms, all_dm_ao, all_en = [], [], []
    for sname in sets:
        g, d, e = load_water_set(sname, data_root=data_root, stride=stride)
        all_geoms.extend(g)
        all_dm_ao.extend(d)
        all_en.extend(e)
        print(f"  {sname}: {len(g)} frames")
    return all_geoms, all_dm_ao, np.array(all_en)


# ---------------------------------------------------------------------------
# Reference frame (refqmmol analogue)
# ---------------------------------------------------------------------------

def build_reference_frame(basis: str = "cc-pVDZ") -> ReferenceFrame:
    """Build the reference frame — the casesm analogue of QMLearn's refqmmol.

    Uses the ASE equilibrium H₂O geometry as the alignment target.
    Runs RHF with max_cycle=0 to obtain overlap and meta-Löwdin LOs
    (no SCF convergence — only integrals are needed).

    Parameters
    ----------
    basis : str
        PySCF basis-set label; must match the training data.

    Returns
    -------
    ReferenceFrame
    """
    from pyscf import gto, scf, lo

    ref_atoms = molecule('H2O')

    mol = gto.Mole()
    mol.atom    = list(zip(ref_atoms.get_chemical_symbols(),
                           ref_atoms.positions.tolist()))
    mol.basis   = basis
    mol.unit    = 'Angstrom'
    mol.verbose = 0
    mol.build()

    mf = scf.RHF(mol)
    mf.max_cycle = 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mf.kernel()

    S     = mf.get_ovlp()
    ao2lo = lo.orth_ao(mf, method='meta-lowdin', s=S)
    # lo2ao = ao2lo.T @ S is the LO-frame projector:
    #   dm_lo = lo2ao @ dm_ao @ lo2ao.T  (preserves Tr(S @ dm_ao) = N_elec)
    lo2ao = ao2lo.T @ S
    vext  = mol.intor_symmetric('int1e_nuc')

    # Verify LO orthonormality
    err = np.linalg.norm(ao2lo.T @ S @ ao2lo - np.eye(mol.nao))
    assert err < 1e-10, f"LO non-orthonormality: {err:.2e}"

    return ReferenceFrame(
        atoms=ref_atoms, pyscf_mol=mol,
        ao2lo=ao2lo, lo2ao=lo2ao, S=S, vext=vext,
        nao=mol.nao, basis=basis,
    )


# ---------------------------------------------------------------------------
# Atom reordering helpers
# ---------------------------------------------------------------------------

def _naos_per_atom(pyscf_mol) -> list[int]:
    """Number of contracted AOs per atom in a PySCF Mole object."""
    naos = [0] * pyscf_mol.natm
    for ib in range(pyscf_mol.nbas):
        ia = pyscf_mol.bas_atom(ib)
        l  = pyscf_mol.bas_angular(ib)
        nc = pyscf_mol.bas_nctr(ib)
        naos[ia] += nc * (2 * l + 1)
    return naos


def _atom_perm_fixed(data_atoms: Atoms, ref_atoms: Atoms) -> np.ndarray:
    """Build a fixed (position-independent) atom permutation data → ref.

    For each ref atom (in order), take the next unused data atom of the same
    element in data's original index order.  For H₂O:
        data [H0, H1, O2]  ref [O, H, H]  →  perm = [2, 0, 1]

    This is purely structural (ignores positions), so it is consistent across
    all frames in a trajectory regardless of molecular orientation.
    """
    from collections import defaultdict

    data_Z = data_atoms.get_atomic_numbers()
    ref_Z  = ref_atoms.get_atomic_numbers()

    # Group data atom indices by element, preserving original order
    data_by_elem: dict[int, list[int]] = defaultdict(list)
    for i, z in enumerate(data_Z):
        data_by_elem[int(z)].append(i)

    ptr: dict[int, int] = defaultdict(int)
    perm = []
    for rz in ref_Z:
        key = int(rz)
        perm.append(data_by_elem[key][ptr[key]])
        ptr[key] += 1

    return np.array(perm)


def _ao_perm_from_atom_perm(
    atom_perm: np.ndarray, ref_mol, data_Z: list[int]
) -> np.ndarray:
    """AO index permutation induced by an atom permutation.

    atom_perm[i] = index in the data mol that maps to ref atom i.
    The AO counts per atom are derived from the reference mol (same basis,
    same elements → same AO count per element).

    Returns ao_perm such that dm_ao[np.ix_(ao_perm, ao_perm)] is in the
    reference AO ordering.
    """
    ref_naos = _naos_per_atom(ref_mol)
    ref_Z    = ref_mol.atom_charges().astype(int).tolist()

    # Map element Z → AO count (from reference, same basis)
    z_to_nao = {z: ref_naos[i] for i, z in enumerate(ref_Z)}

    # AO count and start index per DATA atom
    data_naos  = [z_to_nao[int(z)] for z in data_Z]
    data_ao_starts = [0] + list(np.cumsum(data_naos))

    ao_perm = []
    for ref_i in range(len(atom_perm)):
        d = int(atom_perm[ref_i])
        ao_perm.extend(range(data_ao_starts[d], data_ao_starts[d + 1]))

    return np.array(ao_perm)


# ---------------------------------------------------------------------------
# Kabsch alignment
# ---------------------------------------------------------------------------

def kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Kabsch algorithm: rotation R such that P @ R.T ≈ Q.

    Both P and Q must be centroid-centered, shape (n_atoms, 3).

    Returns
    -------
    R : (3, 3) proper rotation matrix  (aligned = P @ R.T)
    """
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def align_to_reference(atoms: Atoms, ref_atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch-align *atoms* to *ref_atoms* (both must share the same element ordering).

    Returns
    -------
    aligned_pos : (n_atoms, 3) Å — centroid-centered and rotated to match ref
    R           : (3, 3) rotation matrix  (aligned_pos = centred_pos @ R.T)
    """
    pos_ref = ref_atoms.positions - ref_atoms.positions.mean(0)
    pos     = atoms.positions     - atoms.positions.mean(0)
    R       = kabsch_rotation(pos, pos_ref)
    return pos @ R.T, R


# ---------------------------------------------------------------------------
# AO rotation matrix — port of QMLearn's rotation2rotmat
# ---------------------------------------------------------------------------

def ao_rotation_matrix(
    R: np.ndarray, pyscf_mol, factor: float = -1.0, angle: str = 'zyz'
) -> np.ndarray:
    """Wigner D-matrix in the AO basis for 3D rotation R.

    Direct port of QMLearn ``rotation2rotmat`` (qmlearn/drivers/pyscf.py).
    Used to rotate dm_ao from the native molecular frame to the reference frame:
        ``dm_ao_ref = U @ dm_ao_native @ U.T``

    Parameters
    ----------
    R         : (3, 3) rotation matrix from Kabsch alignment
    pyscf_mol : PySCF Mole object (reference geometry)
    factor    : sign factor for Euler angles (QMLearn convention: -1.0)
    angle     : Euler angle convention ('zyz')

    Returns
    -------
    U : (nao, nao) AO rotation matrix
    """
    from pyscf.symm import Dmatrix
    from scipy.spatial.transform import Rotation as Rot

    angl = []
    for ib in range(pyscf_mol.nbas):
        l  = pyscf_mol.bas_angular(ib)
        nc = pyscf_mol.bas_nctr(ib)
        for _ in range(nc):
            angl.append(l)
    angl = np.asarray(angl)
    dims = angl * 2 + 1

    aol = np.empty(len(dims) + 1, dtype=np.int32)
    aol[0] = 0
    dims.cumsum(dtype=np.int32, out=aol[1:])

    U = np.eye(pyscf_mol.nao)
    if np.allclose(R, np.eye(3)):
        return U

    alpha, beta, gamma = Rot.from_matrix(R).as_euler(angle) * factor
    for i, l in enumerate(angl):
        d = Dmatrix.Dmatrix(l, alpha, beta, gamma, reorder_p=True)
        U[aol[i]:aol[i + 1], aol[i]:aol[i + 1]] = d
    return U


# ---------------------------------------------------------------------------
# vext helper — no SCF, integrals only
# ---------------------------------------------------------------------------

def _vext_from_positions(
    symbols: list[str], pos_ang: np.ndarray, basis: str
) -> np.ndarray:
    """Compute int1e_nuc at given (aligned) positions. No SCF required."""
    from pyscf import gto
    mol = gto.Mole()
    mol.atom    = list(zip(symbols, pos_ang.tolist()))
    mol.basis   = basis
    mol.unit    = 'Angstrom'
    mol.verbose = 0
    mol.build()
    return mol.intor_symmetric('int1e_nuc')


def _kE_from_positions(
    symbols: list[str], pos_ang: np.ndarray, basis: str
) -> np.ndarray:
    """Compute int1e_kin at given (aligned) positions. No SCF required."""
    from pyscf import gto
    mol = gto.Mole()
    mol.atom    = list(zip(symbols, pos_ang.tolist()))
    mol.basis   = basis
    mol.unit    = 'Angstrom'
    mol.verbose = 0
    mol.build()
    return mol.intor_symmetric('int1e_kin')



def _ovlp_from_positions(
    symbols: list[str], pos_ang: np.ndarray, basis: str
) -> np.ndarray:
    """Compute int1e_kin at given (aligned) positions. No SCF required."""
    from pyscf import gto
    mol = gto.Mole()
    mol.atom    = list(zip(symbols, pos_ang.tolist()))
    mol.basis   = basis
    mol.unit    = 'Angstrom'
    mol.verbose = 0
    mol.build()
    return mol.intor_symmetric('int1e_ovlp')


# ---------------------------------------------------------------------------
# Main feature builder — the refqmmol.duplicate → vext pattern
# ---------------------------------------------------------------------------

def build_aligned_features(
    geoms_pyscf: list,
    dm_ao_list: list[np.ndarray],
    ref: ReferenceFrame,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Align each geometry to *ref*, compute vext, rotate dm_ao to ref frame.

    This is the casesm analogue of the QMLearn workflow::

        qmmol     = refqmmol.duplicate(ase_atoms)     # Kabsch align
        X         = qmmol.vext.ravel()                # int1e_nuc, no SCF
        U         = rotation2rotmat(qmmol.op_rotate, ref_mol)
        dm_ao_ref = U @ dm_ao_native @ U.T
        dm_lo_ref = ref.lo2ao @ dm_ao_ref @ ref.lo2ao.T

    Parameters
    ----------
    geoms_pyscf : list of PySCF atom lists (Bohr)
    dm_ao_list  : list of (nao, nao) AO 1-RDM in the native (unaligned) frame
    ref         : ReferenceFrame from build_reference_frame()
    verbose     : print trace sanity-check every 100 frames

    Returns
    -------
    X           : (N, nao²) feature matrix (flattened vext at aligned geometry)
    dm_lo_ref   : (N, nao, nao) 1-RDM in the reference LO frame
    aligned_pos : list of (n_atoms, 3) Å arrays (centroid-centred, rotated)
    """
    N    = len(geoms_pyscf)
    nao  = ref.nao
    syms = ref.atoms.get_chemical_symbols()

    # Pre-compute fixed atom and AO permutations from the first geometry.
    # All frames share the same element ordering (H,H,O for CAS-MD H₂O data),
    # so this permutation is the same for every frame.
    ase0      = pyscf_bohr_to_ase(geoms_pyscf[0])
    atom_perm = _atom_perm_fixed(ase0, ref.atoms)
    data_Z    = ase0.get_atomic_numbers().tolist()
    ao_perm   = _ao_perm_from_atom_perm(atom_perm, ref.pyscf_mol, data_Z)

    X           = np.empty((N, nao * nao), dtype=float)
    dm_lo_out   = np.empty((N, nao, nao),  dtype=float)
    aligned_pos = []

    for i, geom_pyscf in enumerate(geoms_pyscf):
        ase_atoms = pyscf_bohr_to_ase(geom_pyscf)

        # Step 1: reorder data atoms to match reference element ordering
        ase_reord = ase_atoms[atom_perm]

        # Step 2: Kabsch-align the reordered atoms to the reference
        pos_al, R = align_to_reference(ase_reord, ref.atoms)
        aligned_pos.append(pos_al)

        # Step 3: vext at the aligned geometry — no SCF, just int1e_nuc
        vext_i = _vext_from_positions(syms, pos_al, ref.basis)
        X[i]   = vext_i.ravel()

        # Step 4: reorder AO blocks of dm_ao to match reference AO ordering
        dm_ao_reord = dm_ao_list[i][np.ix_(ao_perm, ao_perm)]

        # Step 5: AO Wigner D-matrix from the Kabsch rotation R.
        #   kabsch_rotation returns R such that pos_data @ R.T ≈ pos_ref.
        #   QMLearn's minimize_rmsd_operation returns R' = R.T (satisfies pos @ R' ≈ ref).
        #   QMLearn calls ao_rotation_matrix(R', factor=-1.0), so we pass R.T here.
        U = ao_rotation_matrix(R.T, ref.pyscf_mol)

        # Step 6: rotate dm_ao to the reference frame
        dm_ao_ref_i = U @ dm_ao_reord @ U.T

        # Step 7: project to reference LO frame:  dm_lo = lo2ao @ dm_ao @ lo2ao.T
        dm_lo_out[i] = ref.lo2ao @ dm_ao_ref_i @ ref.lo2ao.T

        if verbose and (i % 100 == 0 or i == N - 1):
            tr_ao = np.trace(ref.S @ dm_ao_ref_i)
            tr_lo = np.trace(dm_lo_out[i])
            print(f"  [{i+1:4d}/{N}]  Tr(S·dm_ao_ref) = {tr_ao:.4f}  "
                  f"Tr(dm_lo_ref) = {tr_lo:.4f}")

    return X, dm_lo_out, aligned_pos


# ---------------------------------------------------------------------------
# Helpers for new / extended geometries
# ---------------------------------------------------------------------------

def make_extended_geometry(oh_dist: float = 1.2, angle_deg: float = 104.45) -> Atoms:
    """Build H₂O ASE Atoms with custom OH bond length and H-O-H angle.

    Equilibrium: oh_dist ≈ 0.958 Å, angle ≈ 104.45°.
    Use oh_dist > ~1.1 Å for a stretched (out-of-distribution) geometry.

    Parameters
    ----------
    oh_dist   : float — OH bond length in Å
    angle_deg : float — H-O-H angle in degrees
    """
    half = np.radians(angle_deg / 2.0)
    ox = np.array([0.0, 0.0, 0.0])
    h1 = np.array([ oh_dist * np.sin(half), 0.0,  oh_dist * np.cos(half)])
    h2 = np.array([-oh_dist * np.sin(half), 0.0,  oh_dist * np.cos(half)])
    return Atoms(symbols=['O', 'H', 'H'], positions=[ox, h1, h2])


def align_and_vext(
    atoms: Atoms, ref: ReferenceFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Align *atoms* to *ref* and return (vext_flat, aligned_positions).

    Use this to prepare any new (unseen) geometry for KRR prediction::

        X_new     = align_and_vext(new_atoms, ref)[0].reshape(1, -1)
        dm_lo_pred = model.predict(X_new)   # DensityMatrixKRR
    """
    syms   = ref.atoms.get_chemical_symbols()
    pos_al, _ = align_to_reference(atoms, ref.atoms)
    vext   = _vext_from_positions(syms, pos_al, ref.basis)
    return vext.ravel(), pos_al


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def split_indices(
    N: int,
    train_frac: float = 0.8,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Random train/test split returning index arrays."""
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(N)
    n_tr = int(N * train_frac)
    return idx[:n_tr], idx[n_tr:]


