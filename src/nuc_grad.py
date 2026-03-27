import numpy as np
from functools import reduce

from pyscf import gto, scf, lib
from pyscf import ao2mo
from pyscf.grad.mp2 import _shell_prange

logger = lib.logger

# Time to implement the nuclear gradients.

# There would be three variants of the gradients. 
# Level-1a: consider the CAS-ML as the variaitional method, so just consider 
#           the Hamiltonian response, without the Pulay's contribution.
# Level-1b: Level-1a + Pulay's term
# Level-2: Since the orbital were computed from the diagonalization of the 1-RDM predicted
#.         from the NN model. Therefore, it is necessary to add the response of the orbitals 
#          rotations.

# Today, let us implement the first two levels.

# Level-1a and Level-1b
# Taken from PySCF and modified whereever required.

def grad_elect_term(mc_grad, mo_coeff=None, ci=None, atmlst=None, verbose=None, level=2):
    '''
    Basically, use the mc object generate the RDM1- and RDM-2. Contract that with
    relevant integrals.
    args:
        mc_grad: mcscf grad instance
             ...
        mo_coeff: np.array (nmo, nmo)
            mo_coeff obtained from the 
        ci: 

        atmlst:

        verbose:

    '''
    mc = mc_grad.base
    assert mc.fcisolver.nroots == 1, \
        "Not implemented for the SA-CAS-ML"

    if mo_coeff is None: 
        mo_coeff = mc.mo_coeff
    
    if ci is None:
        ci = mc.ci
    
    if mc.frozen is not None:
        '''
        This is doable, would be interesting to implement this.
        '''
        raise NotImplementedError

    time0 = logger.process_clock(), logger.perf_counter()
    log = logger.new_logger(mc_grad, verbose)

    mol = mc_grad.mol
    ncore = mc.ncore
    ncas = mc.ncas
    nocc = ncore + ncas
    (neleca, nelecb) = mc.nelecas
    nao, nmo = mo_coeff.shape
    nao_pair = nao * (nao+1) // 2

    mo_occ  = mo_coeff[:,:nocc]
    mo_core = mo_coeff[:,:ncore]
    mo_cas  = mo_coeff[:,ncore:ncore+ncas]

    casdm1, casdm2 = mc.fcisolver.make_rdm12(ci, ncas, (neleca, nelecb))

    dm_core = 2.0 * np.dot(mo_core, mo_core.conj().T)
    dm_cas = reduce(np.dot, (mo_cas, casdm1, mo_cas.conj().T))
    
    aapa = ao2mo.kernel(mol, (mo_cas, mo_cas, mo_occ, mo_cas), compact=False)
    aapa = aapa.reshape(ncas,ncas,nocc,ncas)
    vj, vk = mc._scf.get_jk(mol, (dm_core, dm_cas))

    hcore = mc.get_hcore()

    if level == 2:
        vhf_c = vj[0] - 0.5 * vk[0]
        vhf_a = vj[1] - 0.5 * vk[1]
        gfock = np.zeros((nocc, nocc), dtype=mo_coeff.dtype)
        
        # Generalized Fock
        gfock[:,:ncore] = 2.0 * reduce(np.dot, (mo_occ.T, hcore + vhf_c + vhf_a, mo_core))
        gfock[:,ncore:ncore+ncas] = reduce(np.dot, (mo_occ.T, hcore + vhf_c, mo_cas)) @ casdm1
        gfock[:,ncore:ncore+ncas] += np.einsum('uviw,vuwt->it', aapa, casdm2)
        
        dme0 = reduce(np.dot, (mo_occ, (gfock + gfock.conj().T)*0.5, mo_occ.conj().T)) # AO basis

    # Total density in the AO basis.
    dm1 = dm_core + dm_cas
    vj, vk = mc_grad.get_jk(mol, (dm_core, dm_cas))
    vhf1c, vhf1a = vj - vk * 0.5
    
    hcore_deriv = mc_grad.hcore_generator(mol) # (3, nao, nao)
    if level==2: s1 = mc_grad.get_ovlp(mol) # (3, nao, nao)
    diag_idx = np.arange(nao)
    diag_idx = diag_idx * (diag_idx+1) // 2 + diag_idx
    casdm2_cc = casdm2 + casdm2.transpose(0,1,3,2)
    dm2buf = ao2mo._ao2mo.nr_e2(casdm2_cc.reshape(ncas**2,ncas**2), mo_cas.T,
                                (0, nao, 0, nao)).reshape(ncas**2,nao,nao)
    
    dm2buf = lib.pack_tril(dm2buf)
    dm2buf[:,diag_idx] *= .5
    dm2buf = dm2buf.reshape(ncas,ncas,nao_pair)
    casdm2 = casdm2_cc = None

    if atmlst is None:
        atmlst = range(mol.natm)
    
    aoslices = mol.aoslice_by_atom()
    
    # This is gradient.
    de = np.zeros((len(atmlst),3))

    # Memory checks:
    max_memory = mc_grad.max_memory - lib.current_memory()[0]
    blksize = int(max_memory*.9e6/8 / (4*(aoslices[:,3]-aoslices[:,2]).max()*nao_pair))
    blksize = min(nao, max(2, blksize))

    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = aoslices[ia]
        h1ao = hcore_deriv(ia)
        de[k] += np.array([np.einsum('ij,ij->', h1ao[tau], dm1) 
                           for tau in range(3)])
        if level==2:
            # Pulay's term
            de[k] -= np.einsum('xij,ij->x', s1[:,p0:p1], dme0[p0:p1]) * 2.0

        q1 = 0
        for b0, b1, nf in _shell_prange(mol, 0, mol.nbas, blksize):
            q0, q1 = q1, q1 + nf
            dm2_ao = lib.einsum('ijw,pi,qj->pqw', dm2buf, mo_cas[p0:p1], mo_cas[q0:q1])
            shls_slice = (shl0,shl1,b0,b1,0,mol.nbas,0,mol.nbas)
            eri1 = mol.intor('int2e_ip1', comp=3, aosym='s2kl',
                             shls_slice=shls_slice).reshape(3,p1-p0,nf,nao_pair)
            de[k] -= np.einsum('xijw,ijw->x', eri1, dm2_ao) * 2
            eri1 = None
        de[k] += np.einsum('xij,ij->x', vhf1c[:,p0:p1], dm1[p0:p1]) * 2
        de[k] += np.einsum('xij,ij->x', vhf1a[:,p0:p1], dm_core[p0:p1]) * 2

    log.timer('CAS-ML nuclear gradients', *time0)
    return de


from pyscf.grad import casscf

class CASMLGrad(casscf.Gradients):
   '''
   Gradients for the CAS-ML Method.
   Based on various levels of gradient approximations one can use
   this class to compute the gradients.
   '''
   grad_elec = grad_elect_term



if __name__ == "__main__":
    from pyscf import gto, scf, mcscf
    from pyscf.mcscf import avas
    from pyscf.csf_fci import csf_solver
    from AIMDwithMLMC.src.loc_util import get_localized_orbitals
    from AIMDwithMLMC.src.dm_util import get_dm_lo, orthonormalize_dmlo

    get_dm_lo
    mol = gto.M(
        atom = '''
        N 0 0 0; 
        N 0 0 1.2''',
        basis = 'ccpvdz',
        spin = 0)

    mf = scf.RHF(mol).run()

    mo_coeff = avas.kernel(mf, ['N 2s', 'N 2p'], minao=mol.basis)[2]
    mc = mcscf.CASSCF(mf, 6, (3,3))
    mc.fcisolver = csf_solver(mol, smult=1)
    mc.kernel(mo_coeff)


    # Construct the 1-RDM
    ao2lo, dm_lo, dm_ao = get_dm_lo(mc)

    def get_mo_coeff(mol, ao2lo, dm_lo):
        '''
        Get the molecular orbitals from the saved Fock matrices.
        '''
        ovlp = mol.intor_symmetric('int1e_ovlp')
        noons, natorbs = orthonormalize_dmlo(dm_lo, ovlp, ao2lo)
        assert np.allclose(noons.sum(), mol.nelectron), "Number of electrons do not match!"
        return natorbs

    mc2 = mcscf.CASCI(mf, 6, (3,3))
    mc2.fcisolver = csf_solver(mol, smult=1)
    mo_coeff = get_mo_coeff(mol, ao2lo, dm_lo)
    mc2.kernel(mo_coeff)[0]

    print("Energy comparison:")
    print(f"CASSCF: {mc.e_tot}")
    print(f"CAS-ML: {mc2.e_tot}")

    mc_grad = mc.nuc_grad_method()
    grad = mc_grad.kernel()
    
    mc2_grad = CASMLGrad(mc2)
    grad2 = mc2_grad.kernel(mo_coeff=mo_coeff)
    
    print("Gradient:\n", grad)
    print("Gradient:\n", grad2)

    '''
    Energy comparison:
CASSCF: -109.07506373240473
CAS-ML: -109.07506373240476
--------------- CASSCF gradients ---------------
         x                y                z
0 N    -0.0000000000    -0.0000000000    -0.1747944950
1 N     0.0000000000     0.0000000000     0.1747944950
----------------------------------------------
--------------- CASCI gradients ---------------
         x                y                z
0 N    -0.0000000000     0.0000000000    -0.1747944950
1 N     0.0000000000    -0.0000000000     0.1747944950
----------------------------------------------
Gradient:
 [[-0.    -0.    -0.175]
 [ 0.     0.     0.175]]
Gradient:
 [[-0.     0.    -0.175]
 [ 0.    -0.     0.175]]
    '''