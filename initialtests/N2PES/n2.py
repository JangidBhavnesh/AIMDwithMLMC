import numpy as np
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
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
mc.kernel(mo_coeff)[0]

mcscanner = mc.as_scanner()

def get_fockcas(mcscanner):
    '''
    Get the Fock matrix.
    '''
    dm1 = mcscanner.make_rdm1()
    fock = mcscanner.get_hcore() 
    fock += mcscanner.get_veff(mcscanner.mol, dm1)
    return fock
    
reacoord = np.arange(0.9, 8.01, 0.005)
ehf = {}
emc = {}
Fockdata = {}
for b in reacoord:
    mcscanner(get_mole(b))
    emc[round(b, 3)] = mcscanner.e_tot
    ehf[round(b, 3)] = mcscanner._scf.e_tot
    fock = get_fockcas(mcscanner)
    Fockdata[round(b, 3)] = fock

# Save Fock matrices
with open(f'N2Fock.{basis}.npy', 'wb') as fout:
    np.save(fout, Fockdata)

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
