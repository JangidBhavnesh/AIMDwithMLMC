import numpy as np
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
    # mol.output = 'fulvene.log'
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

mol = get_mol(0, verbose=4)
mol.build()

mf = runSCF(mol)
mc = runCASSCF(mol, mf)

mc_scanner = mc.as_scanner()

Energy = {}
CASEnergy = {}
Geom = {}
AO2MOdata = {}
DMdata_ao = {}
DMdata_lo = {}
for angle in np.arange(0, 180.1, 0.5):
    mc_scanner(get_mol(angle, verbose=4))
    e_states = mc_scanner.e_states
    # e_mcscf = mc_scanner.e_mcscf
    e_scf = mc_scanner._scf.e_tot
    if not mc_scanner.converged:
        print("Didn't converged", mc_scanner.converged)
    Energy[round(angle, 3)] = [e_scf, list(e_states)]
    # CASEnergy[round(angle, 3)] = e_mcscf
    Geom[round(angle, 3)] = mc_scanner.mol.atom_coords()
    ao2lo, dm_lo, dm_ao = get_dm_lo(mc_scanner, states=2)
    AO2MOdata[round(angle, 3)] = ao2lo
    DMdata_lo[round(angle, 3)] = dm_lo
    DMdata_ao[round(angle, 3)] = dm_ao
    
Finaldata = {
    'Symbols': [mol.atom_symbol(i) for i in range(mol.natm)],
    'Geom': Geom,
    'Energy': Energy,
    # 'CASEnergy': CASEnergy,
    'AO2MO': AO2MOdata,
    'DM1_AO': DMdata_ao,
    'DM1_LO': DMdata_lo,
}

# Save DM1 matrices
with open(f'Fulvene.SA2CASSCF.631G.npy', 'wb') as fout:
    np.save(fout, Finaldata)

