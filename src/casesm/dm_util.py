import numpy as np
import scipy.linalg
from functools import reduce

from .loc_util import get_basis_transform, Localization


def construct_dm(mcscanner, ci=None, fcisolver=None, mol=None):
    """Build the AO-basis 1-RDM from a PySCF MCSCF object."""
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

    coredm = np.diag([2.0] * ncore)
    coredm = get_basis_transform(coredm, mo_coeff[:, :ncore].T)
    dm1 = coredm + casdm1

    nelec = np.einsum("ij,ji->", dm1, ovlp)
    assert abs(nelec - mol.nelectron) < 1e-6, "DM1 construction failed electron count."
    return dm1


def get_dm(mcscanner, states=1):
    """Return the 1-RDM (AO basis).  For states>1 returns a dict + 'avg' key."""
    if states == 1:
        return construct_dm(mcscanner)
    dm1 = {i: construct_dm(mcscanner, fcisolver=mcscanner.fcisolver) for i in range(states)}
    dm1["avg"] = sum(dm1[i] for i in range(states)) / states
    return dm1


def get_dm_lo(mcscanner, lo_method="meta-lowdin", states=1):
    """Return (ao2lo, dm_lo, dm_ao) all in AO→LO transformed form."""
    if states == 1:
        dm_ao = construct_dm(mcscanner)
        loc = Localization(mcscanner._scf, dm_ao, lo_method=lo_method)
        ao2lo, dm_lo = loc(mcscanner._scf, dm_ao)
        return ao2lo, dm_lo, dm_ao

    dm_ao = {i: construct_dm(mcscanner, fcisolver=mcscanner.fcisolver) for i in range(states)}
    dm_lo = {}
    for state in range(states):
        loc = Localization(mcscanner._scf, dm_ao[state], lo_method=lo_method)
        _, dm_lo_state = loc(mcscanner._scf, dm_ao[state])
        dm_lo[state] = dm_lo_state
    
    ao2lo = loc(mcscanner._scf, dm_ao[0])[0]
    dm_lo["avg"] = sum(dm_lo[i] for i in range(states)) / states
    return ao2lo, dm_lo, dm_ao


def orthonormalize(dm, ovlp):
    """Return (occupation numbers, natural orbitals) from AO-basis 1-RDM."""
    dm_s = reduce(np.dot, (ovlp, dm, ovlp))
    w, v = scipy.linalg.eigh(dm_s, b=ovlp)
    return np.flip(w), np.flip(v, axis=1)


def orthonormalize_dmlo(dm_lo, ovlp, ao2lo):
    """Return (occupation numbers, natural orbitals) from a LO-basis 1-RDM."""
    dm_ao = get_basis_transform(dm_lo, ao2lo.T)
    dm_s = reduce(np.dot, (ovlp, dm_ao, ovlp))
    w, v = scipy.linalg.eigh(dm_s, b=ovlp)
    return np.flip(w), np.flip(v, axis=1)
