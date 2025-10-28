import numpy as np
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
from functools import reduce
from AIMDwithMLMC.src.dm_util import get_dm_lo, orthonormalize_dmlo

'''
Objective: Scan N2 molecule potential energy curve and save density matrices
in AO and LO basis for each geometry, along with ao2lo transformation matrices.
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
mol = get_mole(0.9, basis=basis)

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
mc.max_cycle_macro = 100
mc.kernel(mo_coeff)[0]

mcscanner = mc.as_scanner()

reacoord = np.arange(0.9, 8.01, 0.005)
ehf = {}
emc = {}

AO2MOdata = {}
DMdata_ao = {}
DMdata_lo = {}
for b in reacoord:
    mcscanner(get_mole(b))
    emc[round(b, 3)] = mcscanner.e_tot
    ehf[round(b, 3)] = mcscanner._scf.e_tot
    ao2lo, dm_lo, dm_ao = get_dm_lo(mcscanner)
    AO2MOdata[round(b, 3)] = ao2lo
    DMdata_ao[round(b, 3)] = dm_ao
    DMdata_lo[round(b, 3)] = dm_lo

Finaldata = {
    'AO2MO': AO2MOdata,
    'DM1_AO': DMdata_ao,
    'DM1_LO': DMdata_lo
}

# Save DM1 matrices
with open(f'N2DM1.{basis}.npy', 'wb') as fout:
    np.save(fout, Finaldata)

# Save energies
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
