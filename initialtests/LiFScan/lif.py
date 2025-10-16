import numpy as np
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
from functools import reduce

'''
Objective: Scan LiF molecule potential energy curve and save DM matrices.
'''

mcscanner = mcscf.CASCI
def _basis_transform(mo_coeff, c):
    return reduce(np.dot, (mo_coeff.T, c, mo_coeff))

def get_dm1(mcscanner, ci, fcisolver, mol):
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
        dm1 = {i: get_dm1(mcscanner, ci=mcscanner.ci[i], fcisolver=mcscanner.fcisolver.fcisolvers[0], mol=mcscanner._scf.mol) 
               for i in range(states)}
        dm1['avg'] = sum(dm1[i] for i in range(states)) / states
        return dm1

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

mol = get_mole(2.1, basis=basis)

# Mean-field calculation
mf = scf.RHF(mol)
mf.max_cycle = 100
mf.conv_tol = 1e-10
mf.kernel()

# Initial active space with AVAS
mo_coeff = avas.kernel(mf, ['Li 2s', 'F 2s', 'F 2p'], minao=mol.basis)[2]

solver = csf_solver(mol, smult=1)
solver.nroots = 2

# CASSCF calculation
mc = mcscf.CASSCF(mf, 5, 8)
mc.fcisolver = solver
mc = mc.state_average_mix([solver,], [0.5, 0.5])
mc.natorb=True
mc.max_cycle_macro = 100
mc.kernel(mo_coeff)[0]

mcscanner = mc.as_scanner()

reacoord = np.arange(0.9, 8.01, 0.005)
emc = {}
DMdata = {}

for b in reacoord:
    mcscanner(get_mole(b))
    emc[round(b, 3)] = mcscanner.e_states
    dm1 = get_multistate_dm(mcscanner, states=2)
    DMdata[round(b, 3)] = dm1

# Save DM1 matrices
with open(f'LiFDM1.{basis}.npy', 'wb') as fout:
    np.save(fout, DMdata)

with open(f'LiFE.{basis}.npy', 'wb') as fout:
    np.save(fout, (emc))

# Save geometries
def get_geom(b):
   return [['Li',(  0.000000,  0.000000, -b/2)], ['F',(  0.000000,  0.000000,  b/2)],]

Geom = {}
for b in reacoord:
    Geom[round(b, 3)] = get_geom(b)

# Save geometries
with open(f'LiFgeometry.npy', 'wb') as fout:
    np.save(fout, Geom)
