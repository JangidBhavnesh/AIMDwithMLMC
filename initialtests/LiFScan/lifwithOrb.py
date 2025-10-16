import numpy as np
import scipy
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
from functools import reduce

'''
Objective: Scan LiF scan based on the orbitals obtained from the saved DM matrices.
'''

def _orthonormalize(dm, ovlp):
    '''
    Orthonormalize the density matrix to get natural orbitals and occupation numbers.
    '''
    dm = reduce(np.dot, (ovlp, dm, ovlp))
    w, v = scipy.linalg.eigh(dm, b=ovlp)
    noons = np.flip(w)
    natorbs = np.flip(v, axis=1)
    return noons, natorbs

def get_mole(b, basis='cc-pvdz'):
    mol = gto.Mole()
    mol.atom = [
        ['Li',(  0.000000,  0.000000, -b/2)],
        ['F',(  0.000000,  0.000000,  b/2)],
    ]
    mol.basis = basis
    mol.max_memory = 120000
    mol.verbose = 4
    mol.spin = 0
    mol.symmetry = True
    mol.symmetry_subgroup = 'C2v'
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
    with open(f'LiFDM1.{basis}.npy', 'rb') as fin:
        DMdata = np.load(fin, allow_pickle=True).item()
    try:
        dm = DMdata[round(b, 3)]['avg']
        print(dm.shape)
    except KeyError:
        raise ValueError(f'Density matrix for bond length {round(b, 3)} not found.')
    
    ovlp = mol.intor_symmetric('int1e_ovlp')
    noons, natorbs = _orthonormalize(dm, ovlp)

    # Sanity check
    assert np.allclose(noons.sum(), mol.nelectron), "Number of electrons do not match!"
    return natorbs

mo_coeff = get_mo_coeff(dis, mol, basis=basis)

# CASCI calculation with appropriate orbitals
solver = csf_solver(mol, smult=1)
solver.nroots = 2

# CASSCF calculation
mc = mcscf.CASCI(mf, 5, 8)
mc.fcisolver = solver
mc = mc.state_average_mix([solver,], [0.5, 0.5])
mc.natorb=True
mc.kernel(mo_coeff)[0]
mcscanner = mc.as_scanner()

reacoord = np.arange(0.9, 8.01, 0.005)
ecasci = {}
for b in reacoord:
    mol = get_mole(b, basis=basis)
    mcscanner(mol, mo_coeff=get_mo_coeff(b, mol=mol, basis=basis))
    ecasci[round(b, 3)] = mcscanner.e_states
   
# Save energies
with open(f'LiFEPred.{basis}.npy', 'wb') as fout:
    np.save(fout, (ecasci))

# Retrieve the data
with open(f'LiFEPred.{basis}.npy', 'rb') as fin:
    ecasci = np.load(fin, allow_pickle=True).item()
    reacoordcheck = list(ecasci.keys())
    ecasci = np.array(list(ecasci.values()))

with open(f'LiFE.{basis}.npy', 'rb') as fin:
    _emc = np.load(fin, allow_pickle=True).item()
    emc = [_emc[round(b, 3)] for b in reacoordcheck]
    emc = np.array(emc)
   
# Plotting the results
x = reacoordcheck
emc = np.array(emc) - np.min(emc)
ecasci = np.array(ecasci) - np.min(ecasci)

import matplotlib.pyplot as plt
plt.plot(x, 27.21139*emc[:,0], color='teal', linestyle='-', label='CASSCF (S0)')
plt.plot(x, 27.21139*emc[:,1], color='teal', linestyle='--', label='CASSCF (S1)')
plt.plot(x, 27.21139*ecasci[:, 0], color='orange', linestyle=':', label='CASCI (S0)')
plt.plot(x, 27.21139*ecasci[:, 1], color='orange', linestyle=':', label='CASCI (S1)')

plt.xlabel('LiF Bond length (Angstrom)')
plt.ylabel('Energy (eV)')
plt.legend()
plt.tight_layout()
plt.savefig('LiF.png', dpi=300)
