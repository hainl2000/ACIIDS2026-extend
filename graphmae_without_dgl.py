"""GraphMAE (Hou et al., "GraphMAE: Self-Supervised Masked Graph Autoencoders", KDD 2022) without DGL, and its training
on our heterogeneous lncRNA / disease / miRNA graph.

Source: https://github.com/THUDM/GraphMAE (MIT licence, Copyright (c) 2022 THUDM), cloned in third_party/GraphMAE at
commit b14f080. The first part copies graphmae/models/edcoder.py (PreModel), gat.py (GAT, GATConv), loss_func.py
(sce_loss) and utils.py (create_activation, create_norm) with the authors' names, arguments and order of operations, so
it stays comparable with their code. DGL is not installed in this environment (torch 2.15, macOS arm64), so:
  - a DGL graph becomes an EdgeListGraph (edge lists source -> target, self-loops included, as their preprocessing
    adds them) with the three DGL methods GraphMAE calls: num_nodes(), in_degrees(), clone();
  - GATConv.forward: DGL's apply_edges(u_add_v), edge_softmax and update_all(u_mul_e, sum) become indexing on the edge
    lists, edge_softmax() below and index_add. When in_feats < out_feats (the decoder), the attention-weighted sum is
    taken before the projection instead of after it (fc has no bias, so the value is the same, up to rounding). Same
    values as a dense reference (checked to ~1e-6, gradients ~1e-5); the random draws of dropout differ from DGL's;
  - only the parts our setting uses are ported: GAT encoder and decoder (no GIN / GCN / DotGAT), homogeneous features
    (no bipartite blocks), drop_edge_rate = 0 (DGL's drop_edge is not ported; their transductive configs use 0.0),
    norm None / layernorm / batchnorm (no graphnorm);
  - the tensors created inside edge_softmax and GATConv.forward get the device of their inputs (for CUDA runs).
The second part (build_message_passing_graph, train_graphmae, compute_graphmae_node_embeddings) is ours and follows this
repository's naming rules.
"""
from functools import partial
from itertools import chain
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import masked_vgae


# ================================================================== stand-ins for the DGL parts GraphMAE uses
class EdgeListGraph:
    """The DGL graph GraphMAE reads: edges source_node_ids[k] -> target_node_ids[k] (int64 tensors)."""

    def __init__(self, source_node_ids, target_node_ids, n_nodes):
        self.source_node_ids = source_node_ids
        self.target_node_ids = target_node_ids
        self.n_nodes = n_nodes

    def num_nodes(self):
        return self.n_nodes

    def in_degrees(self):
        return torch.bincount(self.target_node_ids, minlength=self.n_nodes)

    def clone(self):
        return EdgeListGraph(self.source_node_ids.clone(), self.target_node_ids.clone(), self.n_nodes)


def edge_softmax(graph, edge_scores):
    """dgl.ops.edge_softmax: softmax of edge_scores (n_edges, ...) over the in-edges of every target node."""
    target_node_ids = graph.target_node_ids
    scatter_indices = target_node_ids.view(-1, *([1] * (edge_scores.dim() - 1))).expand_as(edge_scores)
    with torch.no_grad():      # the shift does not change the softmax, so it needs no gradient
        max_score_by_target = torch.full((graph.num_nodes(),) + edge_scores.shape[1:], -float("inf"),
                                         device=edge_scores.device).scatter_reduce(
            0, scatter_indices, edge_scores, reduce="amax")
    exponentiated_scores = torch.exp(edge_scores - max_score_by_target[target_node_ids])
    exponentiated_score_sum_by_target = torch.zeros((graph.num_nodes(),) + edge_scores.shape[1:],
                                                    device=edge_scores.device).index_add(
        0, target_node_ids, exponentiated_scores)
    return exponentiated_scores / exponentiated_score_sum_by_target[target_node_ids]


# ================================================================== port of GraphMAE (authors' names)
def create_activation(name):
    if name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU()
    elif name == "prelu":
        return nn.PReLU()
    elif name is None:
        return nn.Identity()
    elif name == "elu":
        return nn.ELU()
    else:
        raise NotImplementedError(f"{name} is not implemented.")


def create_norm(name):
    if name == "layernorm":
        return nn.LayerNorm
    elif name == "batchnorm":
        return nn.BatchNorm1d
    elif name == "graphnorm":
        raise NotImplementedError("graphnorm (NormLayer) is not ported")
    else:
        return nn.Identity


def sce_loss(x, y, alpha=3):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    loss = (1 - (x * y).sum(dim=-1)).pow_(alpha)
    loss = loss.mean()
    return loss


class GATConv(nn.Module):
    def __init__(self,
                 in_feats,
                 out_feats,
                 num_heads,
                 feat_drop=0.,
                 attn_drop=0.,
                 negative_slope=0.2,
                 residual=False,
                 activation=None,
                 allow_zero_in_degree=False,
                 bias=True,
                 norm=None,
                 concat_out=True):
        super(GATConv, self).__init__()
        self._num_heads = num_heads
        self._in_src_feats = self._in_dst_feats = in_feats
        self._out_feats = out_feats
        self._allow_zero_in_degree = allow_zero_in_degree
        self._concat_out = concat_out

        self.fc = nn.Linear(self._in_src_feats, out_feats * num_heads, bias=False)
        self.attn_l = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.attn_r = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_feats)))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(size=(num_heads * out_feats,)))
        else:
            self.register_buffer('bias', None)
        if residual:
            if self._in_dst_feats != out_feats * num_heads:
                self.res_fc = nn.Linear(
                    self._in_dst_feats, num_heads * out_feats, bias=False)
            else:
                self.res_fc = nn.Identity()
        else:
            self.register_buffer('res_fc', None)
        self.reset_parameters()
        self.activation = activation

        self.norm = norm
        if norm is not None:
            self.norm = norm(num_heads * out_feats)

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

    def set_allow_zero_in_degree(self, set_value):
        self._allow_zero_in_degree = set_value

    def forward(self, graph, feat, get_attention=False):
        if not self._allow_zero_in_degree:
            if (graph.in_degrees() == 0).any():
                raise RuntimeError('There are 0-in-degree nodes in the graph, '
                                   'output for those nodes will be invalid. '
                                   'Add self-loops to the graph.')

        src_prefix_shape = dst_prefix_shape = feat.shape[:-1]
        h_src = h_dst = self.feat_drop(feat)
        feat_src = feat_dst = self.fc(h_src).view(
            *src_prefix_shape, self._num_heads, self._out_feats)
        el = (feat_src * self.attn_l).sum(dim=-1).unsqueeze(-1)
        er = (feat_dst * self.attn_r).sum(dim=-1).unsqueeze(-1)
        # apply_edges(fn.u_add_v('el', 'er', 'e')): one score per edge and head, (n_edges, heads, 1)
        e = self.leaky_relu(el[graph.source_node_ids] + er[graph.target_node_ids])
        # compute softmax
        a = self.attn_drop(edge_softmax(graph, e))
        # update_all(fn.u_mul_e('ft', 'a', 'm'), fn.sum('m', 'ft'))
        if self._in_src_feats < self._out_feats:
            # the same sum in the smaller space (fc has no bias): sum_u a_uv W h_u = W (sum_u a_uv h_u); avoids an
            # (n_edges, heads, out_feats) message tensor in the decoder, whose out_feats is the feature size
            aggregated_inputs = torch.zeros(*dst_prefix_shape, self._num_heads, self._in_src_feats,
                                            device=feat.device).index_add(
                0, graph.target_node_ids, h_src[graph.source_node_ids][:, None, :] * a)
            rst = torch.einsum("nhi,hoi->nho", aggregated_inputs,
                               self.fc.weight.view(self._num_heads, self._out_feats, self._in_src_feats))
        else:
            rst = torch.zeros(*dst_prefix_shape, self._num_heads, self._out_feats, device=feat.device).index_add(
                0, graph.target_node_ids, feat_src[graph.source_node_ids] * a)

        # bias
        if self.bias is not None:
            rst = rst + self.bias.view(
                *((1,) * len(dst_prefix_shape)), self._num_heads, self._out_feats)

        # residual
        if self.res_fc is not None:
            resval = self.res_fc(h_dst).view(*dst_prefix_shape, -1, self._out_feats)
            rst = rst + resval

        if self._concat_out:
            rst = rst.flatten(1)
        else:
            rst = torch.mean(rst, dim=1)

        if self.norm is not None:
            rst = self.norm(rst)

        # activation
        if self.activation:
            rst = self.activation(rst)

        if get_attention:
            return rst, a
        else:
            return rst


class GAT(nn.Module):
    def __init__(self,
                 in_dim,
                 num_hidden,
                 out_dim,
                 num_layers,
                 nhead,
                 nhead_out,
                 activation,
                 feat_drop,
                 attn_drop,
                 negative_slope,
                 residual,
                 norm,
                 concat_out=False,
                 encoding=False
                 ):
        super(GAT, self).__init__()
        self.out_dim = out_dim
        self.num_heads = nhead
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.activation = activation
        self.concat_out = concat_out

        last_activation = create_activation(activation) if encoding else None
        last_residual = (encoding and residual)
        last_norm = norm if encoding else None

        if num_layers == 1:
            self.gat_layers.append(GATConv(
                in_dim, out_dim, nhead_out,
                feat_drop, attn_drop, negative_slope, last_residual, norm=last_norm, concat_out=concat_out))
        else:
            # input projection (no residual)
            self.gat_layers.append(GATConv(
                in_dim, num_hidden, nhead,
                feat_drop, attn_drop, negative_slope, residual, create_activation(activation), norm=norm,
                concat_out=concat_out))
            # hidden layers
            for l in range(1, num_layers - 1):
                # due to multi-head, the in_dim = num_hidden * num_heads
                self.gat_layers.append(GATConv(
                    num_hidden * nhead, num_hidden, nhead,
                    feat_drop, attn_drop, negative_slope, residual, create_activation(activation), norm=norm,
                    concat_out=concat_out))
            # output projection
            self.gat_layers.append(GATConv(
                num_hidden * nhead, out_dim, nhead_out,
                feat_drop, attn_drop, negative_slope, last_residual, activation=last_activation, norm=last_norm,
                concat_out=concat_out))

        self.head = nn.Identity()

    def forward(self, g, inputs, return_hidden=False):
        h = inputs
        hidden_list = []
        for l in range(self.num_layers):
            h = self.gat_layers[l](g, h)
            hidden_list.append(h)
        # output projection
        if return_hidden:
            return self.head(h), hidden_list
        else:
            return self.head(h)


def setup_module(m_type, enc_dec, in_dim, num_hidden, out_dim, num_layers, dropout, activation, residual, norm, nhead,
                 nhead_out, attn_drop, negative_slope=0.2, concat_out=True) -> nn.Module:
    if m_type == "gat":
        mod = GAT(
            in_dim=in_dim,
            num_hidden=num_hidden,
            out_dim=out_dim,
            num_layers=num_layers,
            nhead=nhead,
            nhead_out=nhead_out,
            concat_out=concat_out,
            activation=activation,
            feat_drop=dropout,
            attn_drop=attn_drop,
            negative_slope=negative_slope,
            residual=residual,
            norm=create_norm(norm),
            encoding=(enc_dec == "encoding"),
        )
    else:
        raise NotImplementedError(f"{m_type} is not ported (GAT only)")
    return mod


class PreModel(nn.Module):
    def __init__(
            self,
            in_dim: int,
            num_hidden: int,
            num_layers: int,
            nhead: int,
            nhead_out: int,
            activation: str,
            feat_drop: float,
            attn_drop: float,
            negative_slope: float,
            residual: bool,
            norm: Optional[str],
            mask_rate: float = 0.3,
            encoder_type: str = "gat",
            decoder_type: str = "gat",
            loss_fn: str = "sce",
            drop_edge_rate: float = 0.0,
            replace_rate: float = 0.1,
            alpha_l: float = 2,
            concat_hidden: bool = False,
    ):
        super(PreModel, self).__init__()
        if drop_edge_rate > 0:
            raise NotImplementedError("drop_edge (DGL) is not ported; use drop_edge_rate = 0")
        self._mask_rate = mask_rate

        self._encoder_type = encoder_type
        self._decoder_type = decoder_type
        self._drop_edge_rate = drop_edge_rate
        self._output_hidden_size = num_hidden
        self._concat_hidden = concat_hidden

        self._replace_rate = replace_rate
        self._mask_token_rate = 1 - self._replace_rate

        assert num_hidden % nhead == 0
        assert num_hidden % nhead_out == 0
        if encoder_type in ("gat", "dotgat"):
            enc_num_hidden = num_hidden // nhead
            enc_nhead = nhead
        else:
            enc_num_hidden = num_hidden
            enc_nhead = 1

        dec_in_dim = num_hidden
        dec_num_hidden = num_hidden // nhead_out if decoder_type in ("gat", "dotgat") else num_hidden

        # build encoder
        self.encoder = setup_module(
            m_type=encoder_type,
            enc_dec="encoding",
            in_dim=in_dim,
            num_hidden=enc_num_hidden,
            out_dim=enc_num_hidden,
            num_layers=num_layers,
            nhead=enc_nhead,
            nhead_out=enc_nhead,
            concat_out=True,
            activation=activation,
            dropout=feat_drop,
            attn_drop=attn_drop,
            negative_slope=negative_slope,
            residual=residual,
            norm=norm,
        )

        # build decoder for attribute prediction
        self.decoder = setup_module(
            m_type=decoder_type,
            enc_dec="decoding",
            in_dim=dec_in_dim,
            num_hidden=dec_num_hidden,
            out_dim=in_dim,
            num_layers=1,
            nhead=nhead,
            nhead_out=nhead_out,
            activation=activation,
            dropout=feat_drop,
            attn_drop=attn_drop,
            negative_slope=negative_slope,
            residual=residual,
            norm=norm,
            concat_out=True,
        )

        self.enc_mask_token = nn.Parameter(torch.zeros(1, in_dim))
        if concat_hidden:
            self.encoder_to_decoder = nn.Linear(dec_in_dim * num_layers, dec_in_dim, bias=False)
        else:
            self.encoder_to_decoder = nn.Linear(dec_in_dim, dec_in_dim, bias=False)

        # * setup loss function
        self.criterion = self.setup_loss_fn(loss_fn, alpha_l)

    @property
    def output_hidden_dim(self):
        return self._output_hidden_size

    def setup_loss_fn(self, loss_fn, alpha_l):
        if loss_fn == "mse":
            criterion = nn.MSELoss()
        elif loss_fn == "sce":
            criterion = partial(sce_loss, alpha=alpha_l)
        else:
            raise NotImplementedError
        return criterion

    def encoding_mask_noise(self, g, x, mask_rate=0.3):
        num_nodes = g.num_nodes()
        perm = torch.randperm(num_nodes, device=x.device)

        # random masking
        num_mask_nodes = int(mask_rate * num_nodes)
        mask_nodes = perm[: num_mask_nodes]
        keep_nodes = perm[num_mask_nodes:]

        if self._replace_rate > 0:
            num_noise_nodes = int(self._replace_rate * num_mask_nodes)
            perm_mask = torch.randperm(num_mask_nodes, device=x.device)
            token_nodes = mask_nodes[perm_mask[: int(self._mask_token_rate * num_mask_nodes)]]
            noise_nodes = mask_nodes[perm_mask[-int(self._replace_rate * num_mask_nodes):]]
            noise_to_be_chosen = torch.randperm(num_nodes, device=x.device)[:num_noise_nodes]

            out_x = x.clone()
            out_x[token_nodes] = 0.0
            out_x[noise_nodes] = x[noise_to_be_chosen]
        else:
            out_x = x.clone()
            token_nodes = mask_nodes
            out_x[mask_nodes] = 0.0

        out_x[token_nodes] += self.enc_mask_token
        use_g = g.clone()

        return use_g, out_x, (mask_nodes, keep_nodes)

    def forward(self, g, x):
        # ---- attribute reconstruction ----
        loss = self.mask_attr_prediction(g, x)
        loss_item = {"loss": loss.item()}
        return loss, loss_item

    def mask_attr_prediction(self, g, x):
        pre_use_g, use_x, (mask_nodes, keep_nodes) = self.encoding_mask_noise(g, x, self._mask_rate)
        use_g = pre_use_g

        enc_rep, all_hidden = self.encoder(use_g, use_x, return_hidden=True)
        if self._concat_hidden:
            enc_rep = torch.cat(all_hidden, dim=1)

        # ---- attribute reconstruction ----
        rep = self.encoder_to_decoder(enc_rep)

        if self._decoder_type not in ("mlp", "linear"):
            # * remask, re-mask
            rep[mask_nodes] = 0

        if self._decoder_type in ("mlp", "liear"):
            recon = self.decoder(rep)
        else:
            recon = self.decoder(pre_use_g, rep)

        x_init = x[mask_nodes]
        x_rec = recon[mask_nodes]

        loss = self.criterion(x_rec, x_init)
        return loss

    def embed(self, g, x):
        rep = self.encoder(g, x)
        return rep

    @property
    def enc_params(self):
        return self.encoder.parameters()

    @property
    def dec_params(self):
        return chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])


# ================================================================== training on the heterogeneous graph (our names)
def build_message_passing_graph(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas, device="cpu"):
    """EdgeListGraph of the association edges (lncRNA-disease, lncRNA-miRNA, miRNA-disease; both directions) of the
    heterogeneous adjacency plus self-loops. The GAT layers attend along them; the similarity blocks enter only as node
    features."""
    association_block_mask = masked_vgae.build_association_block_mask(n_lncrnas, n_diseases, n_mirnas)
    message_passing_mask = association_block_mask & (heterogeneous_adjacency > 0.5)
    np.fill_diagonal(message_passing_mask, True)
    target_node_ids, source_node_ids = np.nonzero(message_passing_mask)
    return EdgeListGraph(torch.as_tensor(source_node_ids, dtype=torch.int64, device=device),
                         torch.as_tensor(target_node_ids, dtype=torch.int64, device=device),
                         message_passing_mask.shape[0])


def _compute_cosine_learning_rate_factor(epoch_index):
    """The authors' scheduler: learning rate x (1 + cos(pi * epoch / max_epoch)) / 2."""
    return (1 + np.cos(epoch_index * np.pi / config.GRAPHMAE_EPOCHS)) * 0.5


def train_graphmae(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas, graphmae_seed,
                   embedding_dim=config.EMBEDDING_DIM, device="cpu"):
    """PreModel trained on the heterogeneous adjacency (n_nodes, n_nodes), nodes ordered lncRNAs, diseases, miRNAs;
    the encoder outputs embedding_dim values per node (GRAPHMAE_N_HEADS heads of embedding_dim / GRAPHMAE_N_HEADS).
    Node features: the rows of the adjacency (fused similarity and association blocks; the masked VGAE's input). Each
    epoch, GRAPHMAE_MASK_RATE of the nodes get the mask token (or, for GRAPHMAE_REPLACE_RATE of them, another node's
    row) and the decoder reconstructs their rows (scaled cosine error). Trained on device; the initial weights are
    drawn on the CPU."""
    torch.manual_seed(graphmae_seed)
    node_features = torch.as_tensor(heterogeneous_adjacency, dtype=torch.float32, device=device)
    message_passing_graph = build_message_passing_graph(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas,
                                                        device)
    model = PreModel(in_dim=node_features.shape[1], num_hidden=embedding_dim,
                     num_layers=config.GRAPHMAE_N_LAYERS, nhead=config.GRAPHMAE_N_HEADS,
                     nhead_out=config.GRAPHMAE_N_OUTPUT_HEADS, activation=config.GRAPHMAE_ACTIVATION,
                     feat_drop=config.GRAPHMAE_FEATURE_DROPOUT_RATE,
                     attn_drop=config.GRAPHMAE_ATTENTION_DROPOUT_RATE, negative_slope=config.GRAPHMAE_NEGATIVE_SLOPE,
                     residual=False, norm=None, mask_rate=config.GRAPHMAE_MASK_RATE, encoder_type="gat",
                     decoder_type="gat", loss_fn="sce", drop_edge_rate=0.0, replace_rate=config.GRAPHMAE_REPLACE_RATE,
                     alpha_l=config.GRAPHMAE_COSINE_ERROR_EXPONENT, concat_hidden=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.GRAPHMAE_LEARNING_RATE,
                                 weight_decay=config.GRAPHMAE_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_compute_cosine_learning_rate_factor)
    for _ in range(config.GRAPHMAE_EPOCHS):
        model.train()
        loss, _ = model(message_passing_graph, node_features)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return model


def compute_graphmae_node_embeddings(model, heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas):
    """(n_nodes, embedding_dim) float32: the trained encoder's output for every node, on the unmasked features
    (computed on the model's device)."""
    model.eval()
    model_device = next(model.parameters()).device
    with torch.no_grad():
        node_embeddings = model.embed(
            build_message_passing_graph(heterogeneous_adjacency, n_lncrnas, n_diseases, n_mirnas, model_device),
            torch.as_tensor(heterogeneous_adjacency, dtype=torch.float32, device=model_device))
    return node_embeddings.cpu().numpy().astype(np.float32)
