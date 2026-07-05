import numpy as np
from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver
from functools import reduce
from casesm.dm_util import get_dm_lo, orthonormalize_dmlo

'''
Objective: Scan N2 molecule potential energy curve and save density matrices
in AO and LO basis for each geometry, along with ao2lo transformation matrices.
'''

def get_fock(mf, dm):
    h1e = mf.get_hcore()
    vhf = mf.get_veff(mol, dm)
    return h1e + vhf

def get_mole(b, basis='cc-pvdz'):
    mol = gto.Mole()
    mol.atom = [
        ['N',(  0.000000,  0.000000, -b/2)],
        ['N',(  0.000000,  0.000000,  b/2)],
    ]
    mol.basis = basis
    mol.max_memory = 120000
    mol.verbose = 0
    mol.spin = 0
    mol.charge = 0
    mol.build()
    return mol

def runCASCI(mf, mo_coeff, ncas=6, nelecas=6):
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.fcisolver = csf_solver(mol, smult=1)
    mc.fcisolver.nroots = 2
    e_states = mc.kernel(mo_coeff)[0]
    return e_states

def orthonormality(mo, s):
    ovlp = np.einsum('pi,pq,qj->ij', mo, s, mo)
    orh = np.allclose(ovlp, np.eye(mo.shape[1]), atol=1e-6)
    # print('orthonormality = ', orh)
    return orh


def ovlptest(mo1, mo2, ovlp):
    ovlp = np.einsum('pi,pq,qj->ij', mo1, ovlp, mo2)
    s = np.linalg.svd(ovlp)[1]
    #print('max ovlp = %.6f  min ovlp = %.6f' % (max(s), min(s)))
    return 

def get_mo_coeff(mol, dm_lo, ao2lo):
    ovlp = mol.intor_symmetric('int1e_ovlp')
    noons, natorbs = orthonormalize_dmlo(dm_lo, ovlp, ao2lo)
    # Sanity 
    print(noons.sum(), mol.nelectron)
    assert np.allclose(noons.sum(), mol.nelectron, atol=1e-6), "Number of electrons do not match!"
    return natorbs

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

mc_scanner = mc.as_scanner()

reacoord = np.arange(0.9, 8.01, 3)

CASSCFEnergy = {}
CASCIEnergyFromFock = {}
CASCIEnergyFromRDM = {}
ovlp_of_cas = {}
FockData = {}
ovlp_of_rdm = {}

for b in reacoord:
    mol = get_mole(b)
    mc_scanner(mol)
    CASSCFEnergy[round(b, 3)] = mc_scanner.e_tot
    fock = mcscf.casci.get_fock(mc_scanner, )
    mo_coeff = mf.eig(fock, mc_scanner._scf.get_ovlp())[1]
    e_state = runCASCI(mc_scanner._scf, mo_coeff)
    CASCIEnergyFromFock[round(b, 3)] = e_state

    s = ovlptest(mc_scanner.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], 
                 mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], mc_scanner._scf.get_ovlp())
    ovlp_of_cas[round(b, 3)] = s
    FockData[round(b, 3)] = fock

    ao2lo, dm_lo, _ = get_dm_lo(mc_scanner,)
    print(dm_lo.shape)
    mo_coeff = get_mo_coeff(mol, dm_lo, ao2lo)
    e_state = runCASCI(mc_scanner._scf, mo_coeff)
    CASCIEnergyFromRDM[round(b, 3)] = e_state
    s = ovlptest(mc_scanner.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], 
                 mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], mc_scanner._scf.get_ovlp())
    ovlp_of_rdm[round(b, 3)] = s

Finaldata = {}
Finaldata['CASSCFEnergy'] = CASSCFEnergy
Finaldata['CASCIEnergyFromFock'] = CASCIEnergyFromFock
Finaldata['CASCIEnergyFromRDM'] = CASCIEnergyFromRDM
Finaldata['OVLP_Fock'] = ovlp_of_cas
Finaldata['OVLP_RDM'] = ovlp_of_rdm
Finaldata['FockData'] = FockData


with open('N2_data.npy', 'wb') as fout:
    np.save(fout, Finaldata)

# Save geometries
def get_geom(b):
   return [['N',(  0.000000,  0.000000, -b/2)],['N',(  0.000000,  0.000000,  b/2)]]

Geom = {}
for b in reacoord:
    Geom[round(b, 3)] = get_geom(b)

# Save geometries
with open(f'N2geometry.npy', 'wb') as fout:
    np.save(fout, Geom)
