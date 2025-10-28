import numpy as np
import scipy
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
from functools import reduce
from AIMDwithMLMC.src.dm_util import orthonormalize_dmlo,orthonormalize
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

def get_mo_coeff(b, mol, basis='cc-pvdz'):
    '''
    Get the molecular orbitals from the saved Fock matrices.
    '''
    with open(f'N2DM1.{basis}.npy', 'rb') as fin:
        DMdata = np.load(fin, allow_pickle=True).item()
    try:
        ao2lo = DMdata['AO2MO'][round(b, 3)]
        dmao  = DMdata['DM1_AO'][round(b, 3)]
        dm_lo = DMdata['DM1_LO'][round(b, 3)]
        dm_ao = reduce(np.dot, (ao2lo, dm_lo, ao2lo.T))
        assert np.allclose(dmao, dm_ao), "DM transformation mismatch!"
    except KeyError:
        raise ValueError(f'Density matrix for bond length {round(b, 3)} not found.')


    ovlp = mol.intor_symmetric('int1e_ovlp')
    noons, natorbs = orthonormalize_dmlo(dm_lo, ovlp, ao2lo)
    # noons, natorbs = orthonormalize(dmao, ovlp)
    # Sanity check
    assert np.allclose(noons.sum(), mol.nelectron), "Number of electrons do not match!"
    return natorbs

mo_coeff = get_mo_coeff(dis, mol, basis=basis)

# CASCI calculation with appropriate orbitals
mc = mcscf.CASCI(mf, 6, 6)
mc.fcisolver = csf_solver(mol, smult=1)
mc.kernel(mo_coeff)[0]

mcscanner = mc.as_scanner()
    
# reacoord = np.arange(0.9, 5.01, 0.5)
reacoord = np.arange(0.9, 8.01, 0.5)
ecasci = {}
for b in reacoord:
    mol = get_mole(b, basis=basis)
    mcscanner(mol, mo_coeff=get_mo_coeff(b, mol=mol, basis=basis))
    ecasci[round(b, 3)] = mcscanner.e_tot

# Save energies
with open(f'N2EPred.{basis}.npy', 'wb') as fout:
    np.save(fout, (ecasci))

# Retrieve the data
with open(f'N2EPred.{basis}.npy', 'rb') as fin:
    ecasci = np.load(fin, allow_pickle=True).item()
    reacoordcheck = list(ecasci.keys())
    ecasci = list(ecasci.values())

with open(f'N2E.{basis}.npy', 'rb') as fin:
    _ehf, _emc = np.load(fin, allow_pickle=True)
    ehf = [_ehf[round(b, 3)] for b in reacoordcheck]
    emc = [_emc[round(b, 3)] for b in reacoordcheck]

# Plotting the results
x = reacoordcheck
emc = np.array(emc) - min(emc)
ehf = np.array(ehf) - min(ehf)
ecasci = np.array(ecasci) - min(ecasci)

import matplotlib.pyplot as plt
plt.plot(x, 27.21139*emc, color='red', linestyle='-', label='CASSCF')
plt.plot(x, 27.21139*ehf, color='blue', linestyle='--', label='HF')
plt.plot(x, 27.21139*ecasci, color='green', linestyle='-.', label='CASCI')
plt.xlabel('N-N Bond length (Angstrom)')
plt.ylabel('Energy (eV)')
plt.legend()
plt.tight_layout()
plt.savefig('n2.png', dpi=300)
