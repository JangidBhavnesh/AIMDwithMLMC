import numpy as np
from pyscf import lo
from functools import reduce


def get_basis_transform(operator, basis):
    """Transform operator into a new basis: basis^H @ operator @ basis."""
    assert operator.ndim == 2
    return reduce(np.dot, (basis.conj().T, operator, basis))


def get_localized_orbitals(mf, lo_method="meta-lowdin"):
    """Return the AO→LO transformation matrix (nao × nao) via PySCF."""
    ovlp = mf.get_ovlp()
    return lo.orth_ao(mf, method=lo_method, s=ovlp)


class Localization:
    """Compute localized orbitals and transform the 1-RDM to the LO basis."""

    def __init__(self, mf, dm, lo_method="meta-lowdin"):
        self.mf = mf
        self.dm = dm
        self.lo_method = lo_method

    def get_localized_orbitals(self):
        return get_localized_orbitals(self.mf, self.lo_method)

    def localized_rdm1(self, ao2lo):
        """Transform dm from AO to LO basis.  Returns dm_lo."""
        dm = self.dm
        s = self.mf.get_ovlp()
        lo2ao = ao2lo.T @ s

        if dm.ndim > 2:
            dm_lo = np.asarray([get_basis_transform(dm_, lo2ao.T) for dm_ in dm])
            nelecs = np.trace(dm_lo[0]) + np.trace(dm_lo[1])
        else:
            dm_lo = get_basis_transform(dm, lo2ao.T)
            nelecs = np.trace(dm_lo)

        assert (nelecs - self.mf.mol.nelectron) < 1e-7, (
            "Localization error: electron count does not converge."
        )
        return dm_lo

    def __call__(self, mf, dm, lo_method="meta-lowdin"):
        self.mf = mf
        self.dm = dm
        self.lo_method = lo_method
        ao2lo = self.get_localized_orbitals()
        dm_lo = self.localized_rdm1(ao2lo)
        return ao2lo, dm_lo
