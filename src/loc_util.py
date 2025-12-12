import numpy as np
from pyscf import lo
from functools import reduce

def get_basis_transform(operator, basis):
    '''
    Transform the operator to the new basis
    Args:
        operator : np.array
            Operator in the old basis
        basis : np.array
            Transformation matrix
    Returns:
        operator : np.array
            Operator in the new basis
    '''
    assert operator.ndim == 2, "Operator should be a 2D array"
    operator = reduce(np.dot, (basis.conj().T, operator, basis))
    return operator

def get_localized_orbitals(mf, lo_method='meta-lowdin'):
    '''
    Perform the localization/orthogonalization of the orbitals.
    Args:
        mf : SCF object
            SCF object for the molecule
        lo_method : str
            Localization method
    Returns:
        ao2lo : np.array of shape N*N (ao*lo)
    '''
    ovlp = mf.get_ovlp()
    ao2lo = lo.orth_ao(mf, method=lo_method, s=ovlp)
    return ao2lo

class Localization:
    '''
    To obtain the Localized orbitals and transform the 
    density matrix to the localized basis.
    '''
    def __init__(self, mf, dm, lo_method='meta-lowdin'):
        self.mf = mf
        self.dm = dm
        self.lo_method = lo_method
        
    def get_localized_orbitals(self):
        '''
        Perform the localization/orthogonalization of the orbitals.
        '''
        mf = self.mf
        lo_method = self.lo_method 
        return get_localized_orbitals(mf, lo_method)

    def localized_rdm1(self, ao2lo):
        '''
        Transform the dm from ao to lo basis.
        Kwargs:
            dm : np.array of shape N*N (ao*ao)
                Density matrix in ao basis.
        Returns:
            dm_lo : np.array of shape N*N (lo*lo)
                Transformed dm in lo basis.
        '''
        dm = self.dm
        s = self.mf.get_ovlp()
        
        lo2ao = ao2lo.T @ s
        
        if dm.ndim > 2:
            dm_lo = np.asarray([get_basis_transform(dm_, lo2ao.T) for dm_ in dm])
            nelecs = np.trace(dm_lo[0]) + np.trace(dm_lo[1])
        else:
            dm_lo = get_basis_transform(dm, lo2ao.T)
            nelecs = np.trace(dm_lo)
        
        # Sanity Check
        assert (nelecs- self.mf.mol.nelectron) < 1e-7,\
        "Localization has some problem, nelectrons are not converged."

        return dm_lo
    
    def __call__(self, mf, dm, lo_method='meta-lowdin'):
        '''
        Args:
            mf : SCF object
                SCF object for the molecule
            lo : str
                Localization method
            verbose : int
                Print level
        Returns:
            localized orbitals: np.array of shape N*N (ao*lo)
                Where N is the number of basis functions.
                These orbitals will be used to transform the ao to lo basis.
        '''
        self.mf = mf
        self.dm = dm
        self.lo_method = lo_method
        ao2lo = self.get_localized_orbitals()
        dm_lo = self.localized_rdm1(ao2lo)
        return ao2lo, dm_lo
