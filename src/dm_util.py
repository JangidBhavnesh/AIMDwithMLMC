import numpy as np
from pyscf import lo
import scipy
from functools import reduce
from AIMDwithMLMC.src.loc_util import get_basis_transform
from AIMDwithMLMC.src.loc_util import Localization

def construct_dm(mcscanner, ci=None, fcisolver=None, mol=None):
    '''
    Get the 1-RDM
    '''
    if ci is None:
        ci = mcscanner.ci
    
    if fcisolver is None:
        fcisolver = mcscanner.fcisolver
    
    if mol is None:
        mol = mcscanner._scf.mol

    mo_coeff = mcscanner.mo_coeff
    ncore = mcscanner.ncore
    ncas = mcscanner.ncas
    nocc = ncore + ncas
    ovlp = mcscanner._scf.get_ovlp()

    casdm1 = fcisolver.make_rdm1(ci, mcscanner.ncas, mcscanner.nelecas)
    casdm1 = get_basis_transform(casdm1, mo_coeff[:, ncore:nocc].T)

    coredm = np.diag([2. for _ in range(ncore)])
    coredm = get_basis_transform(coredm, mo_coeff[:, :ncore].T)
    dm1 = coredm + casdm1

    # Sanity check
    nelec = np.einsum('ij,ji->', dm1, ovlp)
    assert abs(nelec - mol.nelectron) < 1e-6, "DM1 construction is incorrect!"

    return dm1

def get_dm(mcscanner, states=1):
    '''
    Get the 1-RDM for multiple states
    '''
    if states == 1:
        return construct_dm(mcscanner)
    else:
        dm1 = {i: construct_dm(mcscanner, fcisolver=mcscanner.fcisolver) for i in range(states)}
        dm1['avg'] = sum(dm1[i] for i in range(states)) / states
        return dm1

def get_dm_lo(mcscanner, lo_method='meta-lowdin', states=1):
    '''
    Get the 1-RDM in localized basis for multiple states
    '''
    if states == 1:
        dm_ao = construct_dm(mcscanner)
        loc = Localization(mcscanner._scf, dm_ao, lo_method=lo_method)
        ao2lo, dm_lo = loc(mcscanner._scf, dm_ao)
        return ao2lo, dm_lo, dm_ao
    else:
        dm_ao = {i: construct_dm(mcscanner, fcisolver=mcscanner.fcisolver) for i in range(states)}
        dm_lo = {}
        for state in range(states):
            loc = Localization(mcscanner._scf, dm_ao[state], lo_method=lo_method)
            ao2lo, dm_lo_state = loc(mcscanner._scf, dm_ao[state])
            dm_lo[state] = dm_lo_state
        dm_lo['avg'] = sum(dm_lo[i] for i in range(states)) / states
        return ao2lo, dm_lo, dm_ao

def orthonormalize(dm, ovlp):
    '''
    Orthonormalize the density matrix to get natural orbitals and occupation numbers.
    '''
    dm = reduce(np.dot, (ovlp, dm, ovlp))
    w, v = scipy.linalg.eigh(dm, b=ovlp)
    noons = np.flip(w)
    natorbs = np.flip(v, axis=1)
    return noons, natorbs

def orthonormalize_dmlo(dm, ovlp, ao2lo):
    '''
    Orthonormalize the density matrix to get natural orbitals and occupation numbers.
    '''
    dmao = get_basis_transform(dm, ao2lo.T)
    dm = reduce(np.dot, (ovlp, dmao, ovlp))
    w, v = scipy.linalg.eigh(dm, b=ovlp)
    noons = np.flip(w)
    natorbs = np.flip(v, axis=1)
    return noons, natorbs
