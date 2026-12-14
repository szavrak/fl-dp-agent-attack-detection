"""Dense GraphSAGE for DP-SGD.

Opacus cannot compute per-sample gradients through PyG's scatter-based
SAGEConv. This module computes the same function as the base detector code's
GNNClassifier(arch="sage") with padded dense tensors, so every trainable
layer is a torch.nn.Linear whose input has the graph (= DP record) as its
leading dimension. Opacus' standard Linear grad sampler then gives exact
per-graph gradients.

SAGEConv (aggr="mean", root_weight=True):  h_i = lin_l(mean_{j->i} x_j) + lin_r(x_i)
Duplicate edges are counted, as in PyG (to_dense_adj sums them).
Equivalence with the PyG model is checked by `python paper2/scripts/dense_sage.py`.
"""
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj, to_dense_batch


class DenseSAGEConv(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin_l = torch.nn.Linear(in_dim, out_dim)               # neighbours (bias here, as PyG)
        self.lin_r = torch.nn.Linear(in_dim, out_dim, bias=False)   # root

    def forward(self, x, adj):
        # x: [B, N, d]; adj[b, i, j] = number of edges j -> i
        deg = adj.sum(-1, keepdim=True).clamp(min=1)
        agg = torch.bmm(adj, x) / deg
        return self.lin_l(agg) + self.lin_r(x)


class DenseSAGEClassifier(torch.nn.Module):
    """Same architecture and parameter names as GNNClassifier(arch='sage')."""

    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.conv1 = DenseSAGEConv(in_dim, hidden_dim)
        self.conv2 = DenseSAGEConv(hidden_dim, hidden_dim)
        self.lin1 = torch.nn.Linear(hidden_dim * 2, hidden_dim)
        self.lin2 = torch.nn.Linear(hidden_dim, 2)
        self.dropout = torch.nn.Dropout(0.3)

    def forward(self, data):
        x, mask = to_dense_batch(data.x, data.batch)                  # [B, N, d], [B, N]
        # PyG edges point source -> target; adj[b, target, source]
        adj = to_dense_adj(data.edge_index[[1, 0]], data.batch, max_num_nodes=x.size(1))
        x = F.elu(self.conv1(x, adj))
        x = self.dropout(x)
        x = F.elu(self.conv2(x, adj))

        m = mask.unsqueeze(-1).to(x.dtype)
        x_mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        x_max = x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        x = torch.cat([x_mean, x_max], dim=1)

        x = F.elu(self.lin1(x))
        x = self.dropout(x)
        return self.lin2(x)


if __name__ == "__main__":
    # Equivalence check: copy weights from the PyG model and compare outputs.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from graph_supervised import GNNClassifier
    from _cache import cached_encode
    from torch_geometric.loader import DataLoader

    graphs, _, in_dim = cached_encode("data/raw/ras_eval", "content", True)
    torch.manual_seed(0)
    ref = GNNClassifier(in_dim, 128, arch="sage").eval()
    dense = DenseSAGEClassifier(in_dim, 128).eval()
    missing = dense.load_state_dict(ref.state_dict(), strict=True)
    worst = 0.0
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=64):
            worst = max(worst, (ref(batch) - dense(batch)).abs().max().item())
    sizes = [g.num_nodes for g in graphs]
    print(f"graphs={len(graphs)} max_nodes={max(sizes)} max|diff|={worst:.2e}")
    assert worst < 1e-4, "dense SAGE does not match PyG SAGE"
    print("OK: dense GraphSAGE matches PyG GraphSAGE")
