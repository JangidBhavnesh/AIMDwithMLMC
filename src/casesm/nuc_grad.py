"""Nuclear gradients for the CAS-ML method (predicted 1-RDM orbitals)."""
import numpy as np
from functools import reduce

from pyscf import gto, scf, lib
from pyscf import ao2mo
from pyscf.grad.mp2 import _shell_prange
from pyscf.grad import casscf

logger = lib.logger


def grad_elect_term(mc_grad, mo_coeff=None, ci=None, atmlst=None, verbose=None, level=2):
    """Electronic gradient for CAS-ML.

    level=1 : Hamiltonian response only (no Pulay).
    level=2 : Full gradient including Pulay term.
    """
    mc = mc_grad.base
    assert mc.fcisolver.nroots == 1, "SA-CAS-ML gradients not implemented."

    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    if ci is None:
        ci = mc.ci
    if mc.frozen is not None:
        raise NotImplementedError("Frozen-core CAS-ML gradients not implemented.")

    time0 = logger.process_clock(), logger.perf_counter()
    log = logger.new_logger(mc_grad, verbose)

    mol = mc_grad.mol
    ncore = mc.ncore
    ncas = mc.ncas
    nocc = ncore + ncas
    (neleca, nelecb) = mc.nelecas
    nao, nmo = mo_coeff.shape
    nao_pair = nao * (nao + 1) // 2

    mo_occ = mo_coeff[:, :nocc]
    mo_core = mo_coeff[:, :ncore]
    mo_cas = mo_coeff[:, ncore : ncore + ncas]

    casdm1, casdm2 = mc.fcisolver.make_rdm12(ci, ncas, (neleca, nelecb))

    dm_core = 2.0 * np.dot(mo_core, mo_core.conj().T)
    dm_cas = reduce(np.dot, (mo_cas, casdm1, mo_cas.conj().T))

    aapa = ao2mo.kernel(mol, (mo_cas, mo_cas, mo_occ, mo_cas), compact=False)
    aapa = aapa.reshape(ncas, ncas, nocc, ncas)
    vj, vk = mc._scf.get_jk(mol, (dm_core, dm_cas))
    hcore = mc.get_hcore()

    if level == 2:
        vhf_c = vj[0] - 0.5 * vk[0]
        vhf_a = vj[1] - 0.5 * vk[1]
        gfock = np.zeros((nocc, nocc), dtype=mo_coeff.dtype)
        gfock[:, :ncore] = 2.0 * reduce(np.dot, (mo_occ.T, hcore + vhf_c + vhf_a, mo_core))
        gfock[:, ncore : ncore + ncas] = reduce(np.dot, (mo_occ.T, hcore + vhf_c, mo_cas)) @ casdm1
        gfock[:, ncore : ncore + ncas] += np.einsum("uviw,vuwt->it", aapa, casdm2)
        dme0 = reduce(np.dot, (mo_occ, (gfock + gfock.conj().T) * 0.5, mo_occ.conj().T))

    dm1 = dm_core + dm_cas
    vj, vk = mc_grad.get_jk(mol, (dm_core, dm_cas))
    vhf1c, vhf1a = vj - vk * 0.5

    hcore_deriv = mc_grad.hcore_generator(mol)
    if level == 2:
        s1 = mc_grad.get_ovlp(mol)
    diag_idx = np.arange(nao)
    diag_idx = diag_idx * (diag_idx + 1) // 2 + diag_idx
    casdm2_cc = casdm2 + casdm2.transpose(0, 1, 3, 2)
    dm2buf = ao2mo._ao2mo.nr_e2(
        casdm2_cc.reshape(ncas**2, ncas**2), mo_cas.T, (0, nao, 0, nao)
    ).reshape(ncas**2, nao, nao)
    dm2buf = lib.pack_tril(dm2buf)
    dm2buf[:, diag_idx] *= 0.5
    dm2buf = dm2buf.reshape(ncas, ncas, nao_pair)
    casdm2 = casdm2_cc = None

    if atmlst is None:
        atmlst = range(mol.natm)
    aoslices = mol.aoslice_by_atom()

    de = np.zeros((len(atmlst), 3))
    max_memory = mc_grad.max_memory - lib.current_memory()[0]
    blksize = int(max_memory * 0.9e6 / 8 / (4 * (aoslices[:, 3] - aoslices[:, 2]).max() * nao_pair))
    blksize = min(nao, max(2, blksize))

    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = aoslices[ia]
        h1ao = hcore_deriv(ia)
        de[k] += np.array([np.einsum("ij,ij->", h1ao[tau], dm1) for tau in range(3)])
        if level == 2:
            de[k] -= np.einsum("xij,ij->x", s1[:, p0:p1], dme0[p0:p1]) * 2.0

        q1 = 0
        for b0, b1, nf in _shell_prange(mol, 0, mol.nbas, blksize):
            q0, q1 = q1, q1 + nf
            dm2_ao = lib.einsum("ijw,pi,qj->pqw", dm2buf, mo_cas[p0:p1], mo_cas[q0:q1])
            shls_slice = (shl0, shl1, b0, b1, 0, mol.nbas, 0, mol.nbas)
            eri1 = mol.intor(
                "int2e_ip1", comp=3, aosym="s2kl", shls_slice=shls_slice
            ).reshape(3, p1 - p0, nf, nao_pair)
            de[k] -= np.einsum("xijw,ijw->x", eri1, dm2_ao) * 2
            eri1 = None
        de[k] += np.einsum("xij,ij->x", vhf1c[:, p0:p1], dm1[p0:p1]) * 2
        de[k] += np.einsum("xij,ij->x", vhf1a[:, p0:p1], dm_core[p0:p1]) * 2

    log.timer("CAS-ML nuclear gradients", *time0)
    return de


class CASMLGrad(casscf.Gradients):
    """Gradients for the CAS-ML method (predicted-DM orbitals)."""

    grad_elec = grad_elect_term
