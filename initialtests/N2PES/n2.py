import numpy as np
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
from functools import reduce

'''
Objective: Scan N2 molecule potential energy curve and save Fock matrices.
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
mol = get_mole(1.1, basis=basis)

# Mean-field calculation
mf = scf.RHF(mol)
mf.max_cycle = 100
mf.conv_tol = 1e-10
mf.kernel()

# Initial active space with AVAS
mo_coeff = avas.kernel(mf, ['N 2p'], minao=mol.basis)[2]

# CASSCF calculation
mc = mcscf.CASSCF(mf, 6, 6)
mc.fcisolver = csf_solver(mol, smult=1)
mc.natorb=True
mc.kernel(mo_coeff)[0]

mcscanner = mc.as_scanner()

def _basis_transform(mo_coeff, c):
    return reduce(np.dot, (mo_coeff.T, c, mo_coeff))

def get_dm1(mcscanner, ci=mcscanner.ci, fcisolver=mcscanner.fcisolver, mol=mcscanner._scf.mol):
    '''
    Get the 1-RDM
    '''
    mo_coeff = mcscanner.mo_coeff
    ncore = mcscanner.ncore
    ncas = mcscanner.ncas
    nocc = ncore + ncas
    ovlp = mcscanner._scf.get_ovlp()

    casdm1 = fcisolver.make_rdm1(ci, mcscanner.ncas, mcscanner.nelecas)
    casdm1 = _basis_transform(mo_coeff[:, ncore:nocc].T, casdm1)

    coredm = np.diag([2. for _ in range(ncore)])
    coredm = _basis_transform(mo_coeff[:, :ncore].T, coredm)
    dm1 = coredm + casdm1

    # Sanity check
    nelec = np.einsum('ij,ji->', dm1, ovlp)
    assert abs(nelec - mol.nelectron) < 1e-6, "DM1 construction is incorrect!"

    return dm1

def get_multistate_dm(mcscanner, states=1):
    '''
    Get the 1-RDM for multiple states
    '''
    if states == 1:
        return get_dm1(mcscanner)
    else:
        dm1 = {i: get_dm1(mcscanner, fcisolver=mcscanner.fcisolver[i]) for i in range(states)}
        return dm1

reacoord = np.arange(0.9, 8.01, 0.005)
ehf = {}
emc = {}
DMdata = {}
for b in reacoord:
    mcscanner(get_mole(b))
    emc[round(b, 3)] = mcscanner.e_tot
    ehf[round(b, 3)] = mcscanner._scf.e_tot
    dm1 = get_dm1(mcscanner)
    DMdata[round(b, 3)] = dm1

# Save DM1 matrices
with open(f'N2DM1.{basis}.npy', 'wb') as fout:
    np.save(fout, DMdata)

with open(f'N2E.{basis}.npy', 'wb') as fout:
    np.save(fout, (ehf, emc))

# Save geometries
def get_geom(b):
   return [['N',(  0.000000,  0.000000, -b/2)],['N',(  0.000000,  0.000000,  b/2)]]

Geom = {}
for b in reacoord:
    Geom[round(b, 3)] = get_geom(b)

# Save geometries
with open(f'N2geometry.npy', 'wb') as fout:
    np.save(fout, Geom)
