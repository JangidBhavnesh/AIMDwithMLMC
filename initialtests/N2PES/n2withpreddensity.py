import numpy as np
import scipy
import warnings
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
from functools import reduce
from AIMDwithMLMC.src.dm_util import orthonormalize_dmlo, orthonormalize
from AIMDwithMLMC.src.loc_util import get_localized_orbitals


'''
Objective: Scan N2 scan based on the orbitals obtained from the saved Fock matrices.
'''

def get_mole(b, basis='cc-pvdz'):
    mol = gto.Mole()
    mol.atom = [
        ['N',(  0.000000,  0.000000, -b/2)],
        ['N',(  0.000000,  0.000000,  b/2)],
    ]
    mol.basis = basis
    mol.max_memory = 120000
    mol.verbose = 4
    mol.spin = 0
    mol.charge = 0
    mol.build()
    return mol

basis = 'cc-pvdz'
dis = 0.9
mol = get_mole(dis, basis=basis)

# Note: just initiating the mean-field object not optimizing the orbitals
mf = scf.RHF(mol)
mf.max_cycle = 0
mf.kernel()

def get_mo_coeff(mf, dm_lo):
    '''
    Get the molecular orbitals from the predicted 1-RDM matrices.
    args:
        mf: mean-field object
        dm: 1-RDM matrix
        basis: basis set used for the calculation
    return:
        natorbs: natural orbitals
    '''
    ao2lo = get_localized_orbitals(mf)
    assert dm_lo.shape == ao2lo.shape, "Dimension mismatch between dm and ao2lo!"
    ovlp = mf.get_ovlp()
    noons, natorbs = orthonormalize_dmlo(dm_lo, ovlp, ao2lo)
    if not np.allclose(noons.sum(), mol.nelectron):
        warnings.warn("Number of electrons do not match!")
    return natorbs

# Load the predicted 1-RDM matrix and get the molecular orbitals
dm_lo = np.load('path_to_dmlo.npy')  # Load the predicted 1-RDM matrix
mo_coeff = get_mo_coeff(mf, dm_lo)

# CASCI calculation with appropriate orbitals
mc = mcscf.CASCI(mf, 6, 6)
mc.fcisolver = csf_solver(mol, smult=1)
mc.kernel(mo_coeff)[0]

