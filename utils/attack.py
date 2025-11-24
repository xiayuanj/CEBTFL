import random
import copy

import torch
import numpy as np


def compromised_edges(args):
    max_num = max(int(args.c_edge_frac * args.num_edges), 1)

    tmp_idx = [i for i in range(args.num_edges)]

    compromised_edge_idxs = random.sample(tmp_idx, max_num)


    return compromised_edge_idxs

def compromised_clients_group(args, tmp_idx):
    print("tmp_idx:", tmp_idx)
    max_num = max(int(args.c_frac * len(tmp_idx)), 1)
    tmp_idx_list = tmp_idx.tolist()
    #tmp_idx = [i for i in range(num)]

    compromised_idxs = random.sample(tmp_idx_list, max_num)
    compromised_idxs = np.random.choice(compromised_idxs, max_num, replace=False)

    return compromised_idxs
def compromised_clients(args):
    max_num = max(int(args.c_frac * args.num_clients), 1)

    tmp_idx = [i for i in range(args.num_clients)]

    compromised_idxs = random.sample(tmp_idx, max_num)

    return compromised_idxs

def untargeted_attack(w, args):
    mpaf = copy.deepcopy(w)
    for k in w.keys():
        tmp = torch.zeros_like(mpaf[k], dtype=torch.float32).to(args.device)
        w_base = torch.randn_like(mpaf[k], dtype=torch.float32).to(args.device)
        tmp += (w[k].to(args.device) - w_base) * args.mp_lambda
        mpaf[k].copy_(tmp)

    return mpaf

