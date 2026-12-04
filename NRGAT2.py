import dgl
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn
from dgl.nn.functional import edge_softmax


class NRGATLayer(nn.Module):
    def __init__(self, 
                 input_dim, 
                 output_dim, 
                 node_dict, 
                 edge_dict, 
                 num_node_heads=4,
                 num_type_heads=4,
                 dropout=0.3, 
                 alpha=0.3):
        super(NRGATLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.node_dict = node_dict
        self.edge_dict = edge_dict
        self.num_types = len(node_dict)
        self.num_relations = len(edge_dict)

        self.num_node_heads = num_node_heads
        self.num_type_heads = num_type_heads

        self.node_linear = nn.ModuleList()
        self.edge_linear = nn.ModuleList()
        self.src_attn = nn.ModuleList()
        self.dst_attn = nn.ModuleList()

      
        self.attn_relation = nn.ModuleList([
            nn.Linear(2 * num_node_heads, 1, bias=False) for _ in range(self.num_relations)
        ])
        self.rel_sem_attn = nn.ModuleList([nn.Linear(2 * output_dim, num_type_heads) 
                                           for _ in range(self.num_relations)])

        for _ in range(self.num_types):
            self.node_linear.append(nn.Linear(input_dim, output_dim))

        for _ in range(self.num_relations):
            self.edge_linear.append(nn.Linear(input_dim, output_dim))
            self.src_attn.append(nn.Linear(output_dim, num_node_heads))
            self.dst_attn.append(nn.Linear(output_dim, num_node_heads))

        self.rel_emb = nn.Parameter(torch.randn(self.num_relations, output_dim))
        nn.init.xavier_normal_(self.rel_emb, gain=1.414)

        self.alpha = alpha
        
        self.temperature = nn.Parameter(torch.tensor(0.8, dtype=torch.float))
        
        self.epsilon = nn.Parameter(torch.FloatTensor([1e-9]), requires_grad=False)
        self.drop = nn.Dropout(dropout)
        
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, G, h):
        
        with G.local_scope():

            relation_outputs = {}
            for src, e, dst in G.canonical_etypes:
                sub_graph = G[src, e, dst]
                rel_id = self.edge_dict[e]

                h_src = self.drop(self.edge_linear[rel_id](h[src]))
                h_dst = self.drop(self.node_linear[self.node_dict[dst]](h[dst]))

                src_attn = self.drop(self.src_attn[rel_id](h_src))
                dst_attn = self.drop(self.dst_attn[rel_id](h_dst))
                sub_graph.srcdata.update({'attn_src': src_attn})
                sub_graph.dstdata.update({'attn_dst': dst_attn})

                def concat_attention(edges):
                    a_input = torch.cat([edges.src['attn_src'], edges.dst['attn_dst']], dim=-1)
                    return {'a': a_input}
                
                sub_graph.apply_edges(concat_attention)

             
                a = F.leaky_relu(self.attn_relation[rel_id](sub_graph.edata['a']))

                sub_graph.srcdata[f'v_{rel_id}'] = h_src.view(-1, self.num_node_heads, self.output_dim // self.num_node_heads)
                
                a_temperature = a / self.temperature
                sub_graph.edata[f'a_{rel_id}'] = self.drop(edge_softmax(sub_graph, a_temperature))             
                
            G.multi_update_all({etype: (fn.u_mul_e(f'v_{e_id}', f'a_{e_id}', 'm'), fn.sum('m', 'z')) 
                                for etype, e_id in self.edge_dict.items()}, cross_reducer='stack')

            z = {}
            for ntype in G.ntypes:
                dst_id = self.node_dict[ntype]
                h_dst = h[ntype]

                z_src = G.nodes[ntype].data.get('z')
                if z_src is None:
                    z_src = self.drop(self.node_linear[dst_id](h_dst)).unsqueeze(1)
                    num_rel = 1
                else:
                    num_nodes, num_rel, H, d_h = z_src.shape
                    z_src = z_src.view(num_nodes, num_rel, self.output_dim)

                z_dst = self.drop(self.node_linear[dst_id](h_dst))
                sem_attn = torch.zeros(z_src.shape[0], z_src.shape[1], self.num_type_heads, device=z_src.device)

                for rel_idx in range(z_src.shape[1]):
                    relation_feature = z_src[:, rel_idx] + self.rel_emb[rel_idx]
                    concat_feat = torch.cat([relation_feature, z_dst], dim=-1)
                    sem_attn[:, rel_idx] = self.rel_sem_attn[rel_idx](concat_feat)

                sem_attn = self.drop(F.softmax(F.leaky_relu(sem_attn), dim=1))
                z_dst = torch.mul(z_src.view(z_src.shape[0], z_src.shape[1], self.num_type_heads, -1), sem_attn.unsqueeze(-1))
                z_dst = z_dst.view(z_src.shape[0], z_src.shape[1], self.output_dim)
                
                residual_weight = self.alpha
                z_dst_sum = z_dst.sum(1)
                
                if z_src.shape[1] > 1:
                    z_src_mean = z_src.mean(1)
                    z_combined = z_dst_sum + h[ntype] * residual_weight + z_src_mean * (1 - residual_weight)
                else:
                    z_combined = z_dst_sum + h[ntype] * residual_weight
                
                z_dst_activated = F.gelu(z_combined)
                z[ntype] = self.layer_norm(z_dst_activated)

            return z, {ntype: {'full': sem_attn.detach().cpu().numpy(), 'semantic': sem_attn.detach().cpu().numpy()} for ntype in G.ntypes}


class NRGAT(nn.Module):
    def __init__(self, 
                 G, 
                 node_dict, 
                 edge_dict, 
                 input_dims, 
                 hidden_dim, 
                 output_dim,
                 num_layers=2, 
                 num_node_heads=4, 
                 num_type_heads=4,
                 alpha=0.5):
        super(NRGAT, self).__init__()

        self.node_dict = node_dict
        self.edge_dict = edge_dict
        self.input_dims = input_dims
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers

        self.pre_transform = nn.ModuleList()
        for ntype, idx in node_dict.items():
            self.pre_transform.append(nn.Linear(input_dims[ntype], hidden_dim))

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                NRGATLayer(
                    input_dim=hidden_dim,
                    output_dim=hidden_dim,
                    node_dict=node_dict,
                    edge_dict=edge_dict,
                    num_node_heads=num_node_heads,
                    num_type_heads=num_type_heads,
                    alpha=alpha
                ))

        self.out = nn.Linear(hidden_dim, output_dim)
        self.final_layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, G, target):
        h = {}
        attns = []

        for ntype in G.ntypes:
            n_id = self.node_dict[ntype]
            h[ntype] = F.gelu(self.pre_transform[n_id](G.nodes[ntype].data['x']))

        for conv in self.convs:
            h, attn = conv(G, h)
            attns.append(attn)
        
        h_normalized = self.final_layer_norm(h[target])
        logits = self.out(h_normalized)
        
        return logits, h_normalized, attns
