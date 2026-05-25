import dis

import numpy as np
from functools import reduce
import scipy

from ase import Atoms
from ase.calculators.emt import EMT
from ase.io import write
from ase.io.trajectory import Trajectory
from ase.io import read

from pyscf import gto, scf, mcscf, lo, mcpdft
from pyscf.mcscf import avas
from pyscf.csf_fci import csf_solver

from casesm.dm_util import get_dm_lo, orthonormalize_dmlo

def get_geom_from_dihedral(base_geom, dihedral_angle):
    '''
    From the base fulvene geometry get the geometry corresponds to a given dihedral angle
    args:
        base_geom: str, 
            path to the base geometry file (e.g. fulvene.xyz)
        dihedral_angle: float, 
            the desired dihedral angle in degrees
    '''
    mol0 = read(base_geom)
    mol = mol0.copy()
    a1 = 6   # one CH2 hydrogen
    a2 = 0   # exocyclic CH2 carbon
    a3 = 1   # ring carbon attached to CH2
    a4 = 2   # neighboring ring carbon
    rotate_group = [6, 7]  # rotate only CH2 hydrogens
    mol.set_dihedral(
        a1, a2, a3, a4,
        angle=dihedral_angle,
        indices=rotate_group
    )
    return mol.get_chemical_symbols(), mol.get_positions()

def get_mol(dihedral_angle, verbose=4):
    symbols, spos = get_geom_from_dihedral('fulvene.xyz', dihedral_angle)

    mol = gto.Mole()
    mol.atom = list(zip(symbols, spos))
    mol.verbose = verbose
    mol.basis = '6-31G'
    mol.max_memory = 120000
    mol.spin = 0
    mol.build()
    return mol

def runSCF(mol):
    mf = scf.RHF(mol).density_fit().newton()
    mf.max_cycle = 100
    mf.conv_tol = 1e-10
    mf.kernel()
    return mf

def runCASSCF(mol, mf, ncas=6, nelecas=6):
    mo_coeff = avas.kernel(mf, ['C 2py'], minao=mol.basis)[2]
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    mc.max_cycle_macro = 200
    mc.fcisolver = csf_solver(mol, smult=1)
    mc.fcisolver.nroots = 2
    mc = mcscf.state_average_(mc, [1./2, ]*2)
    mc.kernel(mo_coeff)
    return mc

def runLPDFT(mol, mf, ncas=6, nelecas=6):
    mo_coeff = avas.kernel(mf, ['C 2py'], minao=mol.basis)[2]
    mc = mcpdft.CASSCF(mf, 'tPBE', ncas, nelecas)
    mc.max_cycle_macro = 200
    mc.fcisolver = csf_solver(mol, smult=1)
    mc.fcisolver.nroots = 2
    mc = mc.multi_state ([0.5, 0.5], "lin")
    mc.kernel(mo_coeff)
    return mc

def ovlptest(mo1, mo2, ovlp):
    ovlp = np.einsum('pi,pq,qj->ij', mo1, ovlp, mo2)
    s = np.linalg.svd(ovlp)[1]
    #print('max ovlp = %.6f  min ovlp = %.6f' % (max(s), min(s)))
    return s

def runCASCI(mf, mo_coeff, ncas=6, nelecas=6):
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.fcisolver = csf_solver(mol, smult=1)
    mc.fcisolver.nroots = 2
    e_states = mc.kernel(mo_coeff)[0]
    return e_states

def get_orbitals(dm):
    ovlp = mf.get_ovlp()
    A = reduce(np.dot, (ovlp, dm, ovlp))
    w, v = scipy.linalg.eigh(A, b=ovlp)
    noons = np.flip(w)
    natorbs = np.flip(v, axis=1)
    return noons, natorbs

def get_fock(mf, dm):
    h1e = mf.get_hcore()
    vhf = mf.get_veff(mol, dm)
    return h1e + vhf

def orthonormality(mo, s):
    ovlp = np.einsum('pi,pq,qj->ij', mo, s, mo)
    orh = np.allclose(ovlp, np.eye(mo.shape[1]), atol=1e-6)
    # print('orthonormality = ', orh)
    return orh


def get_mo_coeff(mol, dm_lo, ao2lo):
    ovlp = mol.intor_symmetric('int1e_ovlp')
    noons, natorbs = orthonormalize_dmlo(dm_lo, ovlp, ao2lo)
    # Sanity check
    assert np.allclose(noons.sum(), mol.nelectron), "Number of electrons do not match!"
    return natorbs

mol = get_mol(0, verbose=4)

mf = runSCF(mol)
mc = runCASSCF(mol, mf)

mc_scanner = mc.as_scanner()

CASSCFEnergy = {}
CASCIEnergyFromFock = {}
CASCIEnergyFromRDM = {}
ovlp_of_cas = {}
FockData = {}
ovlp_of_rdm = {}

for angle in np.arange(0, 180.1, 0.5):
    mol = get_mol(angle, verbose=4)
    mc_scanner(mol)
    CASSCFEnergy[round(angle, 3)] = mc_scanner.e_states
    avgcasdm1s = mcpdft._dms.make_weighted_casdm1s(mc_scanner)
    avgcasdm1 = np.sum(avgcasdm1s, axis=0)
    fock = mcscf.casci.get_fock(mc_scanner, casdm1=avgcasdm1)
    mo_coeff = mf.eig(fock, mc_scanner._scf.get_ovlp())[1]
    e_state = runCASCI(mc_scanner._scf, mo_coeff)
    CASCIEnergyFromFock[round(angle, 3)] = e_state

    s = ovlptest(mc_scanner.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], 
                 mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], mc_scanner._scf.get_ovlp())
    ovlp_of_cas[round(angle, 3)] = s
    FockData[round(angle, 3)] = fock

    ao2lo, dm_lo, _ = get_dm_lo(mc_scanner, states=2)
    mo_coeff = get_mo_coeff(mol, dm_lo['avg'], ao2lo)
    e_state = runCASCI(mc_scanner._scf, mo_coeff)
    CASCIEnergyFromRDM[round(angle, 3)] = e_state
    s = ovlptest(mc_scanner.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], 
                 mo_coeff[:, mc.ncore:mc.ncore+mc.ncas], mc_scanner._scf.get_ovlp())
    ovlp_of_rdm[round(angle, 3)] = s


# Finaldata
Finaldata = {}
Finaldata['CASSCFEnergy'] = CASSCFEnergy
Finaldata['CASCIEnergyFromFock'] = CASCIEnergyFromFock
Finaldata['CASCIEnergyFromRDM'] = CASCIEnergyFromRDM
Finaldata['OVLP_Fock'] = ovlp_of_cas
Finaldata['OVLP_RDM'] = ovlp_of_rdm
Finaldata['FockData'] = FockData

with open('Fulvene_CASCIdata.npy', 'wb') as fout:
    np.save(fout, Finaldata)

