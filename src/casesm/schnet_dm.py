"""
Lightweight SchNet for predicting density matrices.

Uses PyTorch Geometric (torch_geometric) — no SchNetPack dependency.

Typical usage::

    from casesm.schnet_dm import LightSchNet, make_dataset, train_dm, predict_dm

    model   = LightSchNet(nao=28)
    dataset = make_dataset(positions, atomic_numbers=[7, 7],
                           targets=dm_lo.reshape(N, -1))
    losses  = train_dm(model, dataset)
    dm_pred = predict_dm(model, make_dataset(positions, atomic_numbers=[7, 7]))
    # dm_pred shape: (N, 28, 28)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from scipy.spatial.transform import Rotation

from torch_geometric.nn.models import SchNet
from torch_geometric.nn import global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ElectronicPairSchNet(nn.Module):
    """
    Atom SchNet encoder + AO-pair electronic head.

    Predicts gamma_{mu,nu} from:
      h_atom(mu), h_atom(nu),
      AO metadata,
      S_mu_nu, hcore_mu_nu, vext_mu_nu,
      interatomic distance.
    """

    def __init__(
        self,
        nao,
        ao_atom_index,
        ao_l,
        ao_m,
        hidden=64,
        n_filters=64,
        n_interactions=4,
        n_gaussians=50,
        cutoff=6.0,
        ao_emb_dim=16,
        pair_hidden=128,
    ):
        super().__init__()

        self.nao = nao

        self.register_buffer("ao_atom_index", torch.tensor(ao_atom_index, dtype=torch.long))
        self.register_buffer("ao_l", torch.tensor(ao_l, dtype=torch.long))
        self.register_buffer("ao_m", torch.tensor(ao_m, dtype=torch.long))

        iu, ju = torch.triu_indices(nao, nao)
        self.register_buffer("iu", iu)
        self.register_buffer("ju", ju)

        self.schnet = SchNet(
            hidden_channels=hidden,
            num_filters=n_filters,
            num_interactions=n_interactions,
            num_gaussians=n_gaussians,
            cutoff=cutoff,
        )

        self.l_emb = nn.Embedding(5, ao_emb_dim)      # s,p,d,f,g
        self.m_emb = nn.Embedding(11, ao_emb_dim)     # shifted m index

        pair_in = (
            2 * hidden          # atom embeddings
            + 4 * ao_emb_dim    # l_mu, l_nu, m_mu, m_nu
            + 4                 # S, hcore, vext, distance
        )

        self.pair_head = nn.Sequential(
            nn.Linear(pair_in, pair_hidden),
            nn.SiLU(),
            nn.Linear(pair_hidden, pair_hidden),
            nn.SiLU(),
            nn.Linear(pair_hidden, 1),
        )

    def forward(self, data):
        z, pos, batch = data.z, data.pos, data.batch

        h = self.schnet.embedding(z)
        edge_index, edge_weight = self.schnet.interaction_graph(pos, batch)
        edge_attr = self.schnet.distance_expansion(edge_weight)

        for interaction in self.schnet.interactions:
            h = h + interaction(h, edge_index, edge_weight, edge_attr)

        n_graphs = int(batch.max().item()) + 1
        n_atoms = pos.shape[0] // n_graphs

        h = h.reshape(n_graphs, n_atoms, -1)
        pos = pos.reshape(n_graphs, n_atoms, 3)

        ai = self.ao_atom_index[self.iu]
        aj = self.ao_atom_index[self.ju]

        hi = h[:, ai, :]
        hj = h[:, aj, :]

        ri = pos[:, ai, :]
        rj = pos[:, aj, :]
        dij = torch.linalg.norm(ri - rj, dim=-1, keepdim=True)

        l_i = self.l_emb(self.ao_l[self.iu])
        l_j = self.l_emb(self.ao_l[self.ju])

        m_i = self.m_emb(self.ao_m[self.iu] + 5)
        m_j = self.m_emb(self.ao_m[self.ju] + 5)

        l_i = l_i.unsqueeze(0).expand(n_graphs, -1, -1)
        l_j = l_j.unsqueeze(0).expand(n_graphs, -1, -1)
        m_i = m_i.unsqueeze(0).expand(n_graphs, -1, -1)
        m_j = m_j.unsqueeze(0).expand(n_graphs, -1, -1)

        S_pair     = data.S_pair.reshape(n_graphs, -1, 1)
        hcore_pair = data.hcore_pair.reshape(n_graphs, -1, 1)
        vext_pair  = data.vext_pair.reshape(n_graphs, -1, 1)

        pair_feat = torch.cat(
            [hi, hj, l_i, l_j, m_i, m_j, S_pair, hcore_pair, vext_pair, dij],
            dim=-1,
        )

        upper = self.pair_head(pair_feat).squeeze(-1)

        out = torch.zeros(
            n_graphs,
            self.nao,
            self.nao,
            device=upper.device,
            dtype=upper.dtype,
        )

        out[:, self.iu, self.ju] = upper
        out[:, self.ju, self.iu] = upper

        return out.reshape(n_graphs, -1)

'''
This model uses the radial distance message passing and global pooling head. There is
no angular handling hence it's not a equivariant model.
'''
class LightSchNet(nn.Module):
    """SchNet encoder + linear head for predicting nao×nao density matrices.

    Default settings (~35K parameters) are suitable for small molecules
    with hundreds of training frames.  Scale ``hidden`` / ``n_interactions``
    for larger systems or datasets.

    Parameters
    ----------
    nao            : number of AOs; output is ``(nao, nao)`` per sample
    hidden         : SchNet hidden channels (default 32)
    n_filters      : SchNet filter channels (default 32)
    n_interactions : message-passing layers (default 2)
    n_gaussians    : radial basis functions (default 25)
    cutoff         : radial cutoff in Å (default 6.0)
    """

    def __init__(
        self,
        nao: int,
        hidden: int = 32,
        n_filters: int = 32,
        n_interactions: int = 2,
        n_gaussians: int = 25,
        cutoff: float = 6.0,
    ):
        super().__init__()
        self.nao = nao
        self.schnet = SchNet(
            hidden_channels  = hidden,
            num_filters      = n_filters,
            num_interactions = n_interactions,
            num_gaussians    = n_gaussians,
            cutoff           = cutoff,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.SiLU(),
            nn.Linear(64, nao * nao),
        )

    def forward(self, data):
        z, pos, batch           = data.z, data.pos, data.batch
        h                       = self.schnet.embedding(z)
        edge_index, edge_weight = self.schnet.interaction_graph(pos, batch)
        edge_attr               = self.schnet.distance_expansion(edge_weight)
        for interaction in self.schnet.interactions:
            h = h + interaction(h, edge_index, edge_weight, edge_attr)
        h_mol = global_mean_pool(h, batch)   # (B, hidden)
        return self.head(h_mol)              # (B, nao*nao)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def make_dataset(
    positions,
    atomic_numbers: list[int] | None = None,
    targets=None,
    overlaps=None,
    nelec=None,
) -> list[Data]:

    try:
        from ase import Atoms as _AseAtoms
        _ase_ok = True
    except ImportError:
        _ase_ok = False

    if targets is not None:
        targets = np.asarray(targets).reshape(len(positions), -1)

    if overlaps is not None:
        overlaps = np.asarray(overlaps)

    dataset = []

    for i, item in enumerate(positions):
        if _ase_ok and isinstance(item, _AseAtoms):
            z = torch.tensor(item.numbers, dtype=torch.long)
            pos = torch.tensor(item.positions, dtype=torch.float32)
        else:
            if atomic_numbers is None:
                raise ValueError("atomic_numbers required when positions are np.ndarray")
            z = torch.tensor(atomic_numbers, dtype=torch.long)
            pos = torch.tensor(np.asarray(item), dtype=torch.float32)

        d = Data(z=z, pos=pos)

        if targets is not None:
            d.y = torch.tensor(targets[i], dtype=torch.float32)

        if overlaps is not None:
            d.S = torch.tensor(overlaps[i], dtype=torch.float32)

        if nelec is not None:
            if np.ndim(nelec) == 0:
                d.nelec = torch.tensor(float(nelec), dtype=torch.float32)
            else:
                d.nelec = torch.tensor(float(nelec[i]), dtype=torch.float32)

        dataset.append(d)

    return dataset

def dm_loss(pred, target, batch, lambda_N: float = 0.0):
    B = batch.num_graphs
    nao = int(round(pred.shape[1] ** 0.5))

    P = pred.reshape(B, nao, nao)
    T = target.reshape(B, nao, nao)

    P = 0.5 * (P + P.transpose(1, 2))
    T = 0.5 * (T + T.transpose(1, 2))

    mse_gamma = nn.functional.mse_loss(P, T)

    if lambda_N == 0.0:
        return mse_gamma

    if not hasattr(batch, "S") or not hasattr(batch, "nelec"):
        raise ValueError("lambda_N > 0 requires each Data object to have .S and .nelec")

    S = batch.S.reshape(B, nao, nao).to(P.device)
    nelec = batch.nelec.reshape(B).to(P.device)

    n_pred = torch.einsum("bij,bji->b", P, S)
    loss_N = torch.mean((n_pred - nelec) ** 2)

    return mse_gamma + lambda_N * loss_N



def make_dataset_with_h1e(
    positions,
    atomic_numbers: list[int] | None = None,
    h1e_lo=None,
    targets=None,
) -> list[Data]:
    """Build a list of PyG Data objects from positions and optional targets.

    Parameters
    ----------
    positions     : list of (n_atoms, 3) np.ndarray  OR  list of ASE Atoms
    atomic_numbers: list[int] of atomic numbers, required when *positions*
                    contains np.ndarray (ignored for ASE Atoms)
    h1e_lo        : list of (N, nao, nao) or (N, nao*nao,) arrays; optional h1e features
    targets       : np.ndarray (N, nao*nao) or (N, nao, nao), or list of
                    flat (nao*nao,) arrays; omit for inference

    Returns
    -------
    list of Data (each has .z, .pos, and optionally .y)
    """
    try:
        from ase import Atoms as _AseAtoms
        _ase_ok = True
    except ImportError:
        _ase_ok = False

    if targets is not None:
        targets = np.asarray(targets).reshape(len(positions), -1)

    dataset = []
    for i, item in enumerate(positions):
        if _ase_ok and isinstance(item, _AseAtoms):
            z   = torch.tensor(item.numbers,   dtype=torch.long)
            pos = torch.tensor(item.positions, dtype=torch.float64)
        else:
            if atomic_numbers is None:
                raise ValueError("atomic_numbers required when positions are np.ndarray")
            z   = torch.tensor(atomic_numbers,      dtype=torch.long)
            pos = torch.tensor(np.asarray(item),    dtype=torch.float64)
        d = Data(z=z, pos=pos)
        if h1e_lo is not None:
            d.h1e = torch.tensor(h1e_lo[i], dtype=torch.float64)
        if targets is not None:
            d.y = torch.tensor(targets[i], dtype=torch.float64)
        dataset.append(d)
    return dataset



# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_dm(
    model: LightSchNet,
    dataset: list[Data],
    *,
    n_epochs: int = 500,
    lr: float = 1e-3,
    batch_size: int = 32,
    val_frac: float = 0.1,
    patience: int = 40,
    lambda_N: float = 0.0,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Train *model* with Adam + ReduceLROnPlateau and early stopping.

    Each Data in *dataset* must have a ``.y`` attribute (flat nao² target).

    Parameters
    ----------
    model      : LightSchNet
    dataset    : training data (from :func:`make_dataset` with targets)
    n_epochs   : maximum epochs
    lr         : initial learning rate
    batch_size : DataLoader batch size
    val_frac   : fraction held out for validation
    patience   : early stopping patience in epochs
    verbose    : print progress every 50 epochs and on early stop

    Returns
    -------
    train_losses, val_losses : np.ndarray (n_epochs_run,) each
    """
    n_val   = max(1, int(len(dataset) * val_frac))
    idx     = np.random.permutation(len(dataset))
    tr_data = [dataset[i] for i in idx[n_val:]]
    va_data = [dataset[i] for i in idx[:n_val]]

    tr_loader = DataLoader(tr_data, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_data, batch_size=batch_size, shuffle=False)

    opt   = Adam(model.parameters(), lr=lr)
    sched = ReduceLROnPlateau(opt, factor=0.5, patience=15, min_lr=1e-6)

    best_val, best_state, wait = float('inf'), None, 0
    tr_losses, val_losses      = [], []

    for epoch in range(1, n_epochs + 1):
        model.train()
        tot = 0
        for batch in tr_loader:
            opt.zero_grad()
            pred = model(batch)
            #loss = nn.functional.mse_loss(pred, batch.y.reshape(batch.num_graphs, -1))
            loss = dm_loss(pred, batch.y.reshape(batch.num_graphs, -1), batch, lambda_N)
            loss.backward()
            opt.step()
            tot += loss.item() * batch.num_graphs
        tr_mse = tot / len(tr_data)

        model.eval()
        v_tot = 0
        with torch.no_grad():
            for batch in va_loader:
                pred  = model(batch)
                #v_tot += (nn.functional.mse_loss(pred, batch.y.reshape(batch.num_graphs, -1)).item()
                #          * batch.num_graphs)
                v_tot += dm_loss(pred, batch.y.reshape(batch.num_graphs, -1), batch, lambda_N).item() * batch.num_graphs
        val_mse = v_tot / len(va_data)

        sched.step(val_mse)
        tr_losses.append(tr_mse)
        val_losses.append(val_mse)

        if val_mse < best_val:
            best_val   = val_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f'  Early stop epoch {epoch}  best val MSE={best_val:.6f}')
                break

        if verbose and epoch % 50 == 0:
            print(f'  epoch {epoch:5d}  train {tr_mse:.6f}  val {val_mse:.6f}')

    model.load_state_dict(best_state)
    return np.array(tr_losses), np.array(val_losses)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_dm(
    model: LightSchNet,
    dataset: list[Data],
    *,
    batch_size: int = 32,
) -> np.ndarray:
    """Predict density matrices for a list of geometries.

    Parameters
    ----------
    model   : trained LightSchNet
    dataset : list of Data (from :func:`make_dataset`, no .y needed)

    Returns
    -------
    ndarray (N, nao, nao), float64, symmetrized
    """
    model.eval()
    nao    = model.nao
    preds  = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for batch in loader:
        preds.append(model(batch).cpu().numpy())
    flat = np.concatenate(preds, axis=0).reshape(-1, nao, nao)
    return 0.5 * (flat + flat.transpose(0, 2, 1)).astype(np.float64)


# ---------------------------------------------------------------------------
# Rotation helpers (kept for rotation-invariance tests)
# ---------------------------------------------------------------------------

def random_rotation(seed: int | None = None) -> np.ndarray:
    """Sample a uniform random rotation matrix from SO(3)."""
    return Rotation.random(random_state=seed).as_matrix()


def rotate_positions(
    positions: list[np.ndarray], rot: np.ndarray
) -> list[np.ndarray]:
    """Apply rotation matrix *rot* to each (n_atoms, 3) position array."""
    return [np.asarray(p) @ rot.T for p in positions]




import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.nn.models import SchNet


class H1SchNetInteraction(MessagePassing):
    """
    SchNet-like interaction block that uses both radial distance features
    and h1e-derived edge features.

    Message from j -> i:

        m_ij = W(edge_ij) * Linear(h_j)

    where edge_ij contains:
        [Gaussian distance expansion, h1e edge embedding]
    """

    def __init__(self, hidden, n_filters, edge_dim):
        super().__init__(aggr="add")
        self.lin_in = nn.Linear(hidden, n_filters)

        self.filter_net = nn.Sequential(
            nn.Linear(edge_dim, n_filters),
            nn.SiLU(),
            nn.Linear(n_filters, n_filters),
        )

        self.lin_out = nn.Sequential(
            nn.Linear(n_filters, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, h, edge_index, edge_attr):
        h_proj = self.lin_in(h)
        edge_filter = self.filter_net(edge_attr)
        out = self.propagate(edge_index, x=h_proj, edge_filter=edge_filter)
        out = self.lin_out(out)
        return out

    def message(self, x_j, edge_filter):
        return x_j * edge_filter


class LightSchNetH1(nn.Module):
    """
    SchNet-style model for predicting nao x nao density matrices,
    using h1e = int1e_nuc as extra node and edge information.

    Assumptions
    -----------
    1. data.z     : atomic numbers, shape (total_atoms,)
    2. data.pos   : atomic positions, shape (total_atoms, 3)
    3. data.batch : graph index for each atom, shape (total_atoms,)
    4. data.h1e   : one-electron matrix, shape either:
                    (B, nao, nao) or (B, nao*nao)

    5. ao_atom maps each AO/LO index to the local atom index.

       Example:
       If atom 0 has 5 orbitals, atom 1 has 4 orbitals, atom 2 has 5 orbitals:

           ao_atom = [0,0,0,0,0, 1,1,1,1, 2,2,2,2,2]

    The model builds:
        node h1e features from h1e[A,A] blocks
        edge h1e features from h1e[A,B] blocks
    """

    def __init__(
        self,
        nao: int,
        ao_atom,
        hidden: int = 32,
        n_filters: int = 32,
        n_interactions: int = 2,
        n_gaussians: int = 25,
        cutoff: float = 6.0,
        h1_node_feat_dim: int = 3,
        h1_edge_feat_dim: int = 4,
        h1_edge_emb_dim: int = 16,
        symmetrize_output: bool = True,
    ):
        super().__init__()

        self.nao = nao
        self.cutoff = cutoff
        self.n_gaussians = n_gaussians
        self.symmetrize_output = symmetrize_output

        ao_atom = torch.as_tensor(ao_atom, dtype=torch.long)
        self.register_buffer("ao_atom", ao_atom)

        self.n_local_atoms = int(ao_atom.max().item()) + 1

        # We use SchNet utilities for:
        #   1. atomic embedding
        #   2. radius graph construction
        #   3. Gaussian distance expansion
        #
        # But we replace the original SchNet interactions with our h1e-aware ones.
        self.schnet = SchNet(
            hidden_channels=hidden,
            num_filters=n_filters,
            num_interactions=n_interactions,
            num_gaussians=n_gaussians,
            cutoff=cutoff,
        )

        # Embed atom-node features derived from h1e diagonal AO blocks.
        self.h1_node_mlp = nn.Sequential(
            nn.Linear(h1_node_feat_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        # Embed atom-edge features derived from h1e AO-pair blocks.
        self.h1_edge_mlp = nn.Sequential(
            nn.Linear(h1_edge_feat_dim, h1_edge_emb_dim),
            nn.SiLU(),
            nn.Linear(h1_edge_emb_dim, h1_edge_emb_dim),
        )

        # Edge input to message passing is:
        # Gaussian distance expansion + h1e edge embedding
        edge_dim = n_gaussians + h1_edge_emb_dim

        self.interactions = nn.ModuleList(
            [
                H1SchNetInteraction(
                    hidden=hidden,
                    n_filters=n_filters,
                    edge_dim=edge_dim,
                )
                for _ in range(n_interactions)
            ]
        )

        # Optional global h1e embedding for the final prediction head.
        self.h1_global_mlp = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        # Final head predicts flattened density matrix.
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, 64),
            nn.SiLU(),
            nn.Linear(64, nao * nao),
        )

    def _prepare_h1e(self, h1e):
        """
        Accept h1e as either (B, nao, nao) or (B, nao*nao).
        Return shape (B, nao, nao).
        """
        print(h1e.shape)
        if h1e.dim() == 2:
            h1e = h1e.view(-1, self.nao, self.nao)
        elif h1e.dim() == 3:
            pass
        else:
            raise ValueError(
                f"Expected h1e shape (B, nao*nao) or (B, nao, nao), got {h1e.shape}"
            )

        return h1e

    def _h1e_node_features(self, h1e):
        """
        Build atom-level node features from h1e AO blocks.

        For atom A, use the diagonal block h1e[A,A] and row block h1e[A,:].

        Returns
        -------
        node_feat : shape (B, n_local_atoms, 3)

        Features:
        1. mean of h1e[A,A]
        2. mean absolute value of h1e[A,A]
        3. mean absolute value of h1e[A,:]
        """
        B = h1e.shape[0]
        device = h1e.device
        dtype = h1e.dtype

        node_feats = torch.zeros(
            B, self.n_local_atoms, 3, device=device, dtype=dtype
        )

        for A in range(self.n_local_atoms):
            idx_A = self.ao_atom == A

            block_AA = h1e[:, idx_A][:, :, idx_A]   # (B, nAO_A, nAO_A)
            row_A = h1e[:, idx_A, :]                # (B, nAO_A, nao)

            node_feats[:, A, 0] = block_AA.mean(dim=[1, 2])
            node_feats[:, A, 1] = block_AA.abs().mean(dim=[1, 2])
            node_feats[:, A, 2] = row_A.abs().mean(dim=[1, 2])

        return node_feats

    def _h1e_pair_features(self, h1e):
        """
        Build atom-pair edge features from h1e AO blocks.

        For atom pair A,B, use block h1e[A,B].

        Returns
        -------
        pair_feat : shape (B, n_local_atoms, n_local_atoms, 4)

        Features:
        1. mean of h1e[A,B]
        2. mean absolute value of h1e[A,B]
        3. RMS value of h1e[A,B]
        4. max absolute value of h1e[A,B]
        """
        B = h1e.shape[0]
        device = h1e.device
        dtype = h1e.dtype

        pair_feats = torch.zeros(
            B,
            self.n_local_atoms,
            self.n_local_atoms,
            4,
            device=device,
            dtype=dtype,
        )

        eps = 1.0e-12

        for A in range(self.n_local_atoms):
            idx_A = self.ao_atom == A

            for B_atom in range(self.n_local_atoms):
                idx_B = self.ao_atom == B_atom

                block_AB = h1e[:, idx_A][:, :, idx_B]  # (B, nAO_A, nAO_B)

                pair_feats[:, A, B_atom, 0] = block_AB.mean(dim=[1, 2])
                pair_feats[:, A, B_atom, 1] = block_AB.abs().mean(dim=[1, 2])
                pair_feats[:, A, B_atom, 2] = torch.sqrt(
                    (block_AB ** 2).mean(dim=[1, 2]) + eps
                )
                pair_feats[:, A, B_atom, 3] = block_AB.abs().amax(dim=[1, 2])

        return pair_feats

    def _h1e_global_features(self, h1e):
        """
        Build simple global h1e features for the final head.

        Returns shape (B, 4).
        """
        diag = torch.diagonal(h1e, dim1=1, dim2=2)

        feats = torch.stack(
            [
                h1e.mean(dim=[1, 2]),
                h1e.abs().mean(dim=[1, 2]),
                torch.sqrt((h1e ** 2).mean(dim=[1, 2]) + 1.0e-12),
                diag.mean(dim=1),
            ],
            dim=-1,
        )

        return feats

    def forward(self, data):
        z, pos, batch = data.z, data.pos, data.batch

        h1e = self._prepare_h1e(data.h1e)

        # ------------------------------------------------------------
        # 1. Initial atom embedding from atomic numbers
        # ------------------------------------------------------------
        h = self.schnet.embedding(z)  # (total_atoms, hidden)

        # ------------------------------------------------------------
        # 2. Add h1e-derived node embedding
        # ------------------------------------------------------------
        h1_node_feat = self._h1e_node_features(h1e)  # (B, n_local_atoms, 3)

        total_atoms = z.shape[0]
        local_atom_index = torch.arange(
            total_atoms, device=z.device
        ) % self.n_local_atoms

        h1_node_feat_global = h1_node_feat[batch, local_atom_index]
        h = h + self.h1_node_mlp(h1_node_feat_global)

        # ------------------------------------------------------------
        # 3. Build SchNet distance graph
        # ------------------------------------------------------------
        edge_index, edge_weight = self.schnet.interaction_graph(pos, batch)

        radial_edge_attr = self.schnet.distance_expansion(edge_weight)
        # shape: (num_edges, n_gaussians)

        # ------------------------------------------------------------
        # 4. Add h1e-derived edge embedding
        # ------------------------------------------------------------
        h1_pair_feat = self._h1e_pair_features(h1e)
        # shape: (B, n_local_atoms, n_local_atoms, 4)

        src, dst = edge_index

        src_local = local_atom_index[src]
        dst_local = local_atom_index[dst]
        edge_batch = batch[src]

        h1_edge_feat = h1_pair_feat[edge_batch, src_local, dst_local]
        h1_edge_emb = self.h1_edge_mlp(h1_edge_feat)

        edge_attr = torch.cat([radial_edge_attr, h1_edge_emb], dim=-1)

        # ------------------------------------------------------------
        # 5. SchNet-style message passing with geometry + h1e edge info
        # ------------------------------------------------------------
        for interaction in self.interactions:
            h = h + interaction(h, edge_index, edge_attr)

        # ------------------------------------------------------------
        # 6. Pool atom embeddings to molecular embedding
        # ------------------------------------------------------------
        h_mol = global_mean_pool(h, batch)

        # ------------------------------------------------------------
        # 7. Add global h1e embedding to final head
        # ------------------------------------------------------------
        h1_global_feat = self._h1e_global_features(h1e)
        h1_global_emb = self.h1_global_mlp(h1_global_feat)

        h_final = torch.cat([h_mol, h1_global_emb], dim=-1)

        out = self.head(h_final)  # (B, nao*nao)

        # Optional: enforce symmetric density matrix.
        if self.symmetrize_output:
            out_mat = out.view(-1, self.nao, self.nao)
            out_mat = 0.5 * (out_mat + out_mat.transpose(1, 2))
            out = out_mat.reshape(-1, self.nao * self.nao)

        return out
