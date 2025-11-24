import torch
import copy
from models.Nets import *
import numpy as np

def compute_grad_cebtfl(old_model, new_model, lr, beta, momentums, w_g_last, w_g_now, w_last, w_now, args):
    update_model = copy.deepcopy(new_model)
    l1_lamda = 0.6
    l1_gamma = 0.4

        for i in range(len(new_model[lk])):
            raw_grad = (new_model[lk][i] - old_model[lk][i]) / (-lr)
                      grad = raw_grad + w_g_norm - g_norm

            momentums[lk][i] = beta * momentums[lk][i] + (1 - beta) * grad
            update_model[lk][i] = torch.sign(momentums[lk][i])
    return update_model, momentums


def cebtfl_edge(args, grad_updates, w_glob, w_, momentums, w_g_last, w_g_now, w_last, w_now):
    w_net_grad, momentums = compute_grad_cebtfl(w_glob, w_, args.lr, args.beta1, momentums,
                                                         w_g_last, w_g_now, w_last, w_now, args)
    for lk in w_net_grad.keys():
        w_net_grad[lk] = torch.sign(w_net_grad[lk])
        w_net_grad[lk] = w_net_grad[lk].reshape([-1]).to(args.device)
    tr_tensor = torch.stack(tr_list)
    total_sum = tr_tensor.sum()

    for lk in w_glob.keys():
        for i in range(len(grad_updates)):
            edge_global[lk] += tr_tensor[i] * grad_updates[i][lk]

        if total_sum > 0:
            edge_global[lk] = edge_global[lk] / total_sum
        else:
            edge_global[lk] = torch.zeros_like(edge_global[lk])

        edge_global[lk] = torch.sign(edge_global[lk])

    return edge_global, momentums


def cebtfl_cs(args, net_global, w_locals, w_cs, momentums, w_g_last, w_g_now, w_last, w_now,
                               dataset_val,
                               lr, residual_error=None):
    w_net_grad, momentums = compute_grad_cebtfl(net_global, w_cs, lr, args.beta1, momentums,
                                                         w_g_last, w_g_now, w_last, w_now, args)
    if residual_error is None:
        residual_error = {lk: torch.zeros_like(param) for lk, param in net_global.items()}

    # 虚拟数据
    img_size = dataset_val[0][0].shape
    if args.model == "mlp":
        len_in = np.prod(img_size)
        dummy_data = torch.empty(args.ds, *img_size).uniform_(0, 1).to(args.device)
        net1 = MLP(dim_in=len_in, dim_hidden=args.dim_hidden, dim_out=args.num_classes).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        dummy_data = torch.empty(args.ds, 1, 28, 28).uniform_(0, 1).to(args.device)
        net1 = CNNMnist_non(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'bloodmnist':
        dummy_data = torch.empty(args.ds, 3, 28, 28).uniform_(0, 1).to(args.device)
        net1 = Blood_non(args=args).to(args.device)
    elif args.model == "cnn" and args.dataset == 'cifar':
        dummy_data = torch.empty(args.ds, 3, 32, 32).uniform_(0, 1).to(args.device)
        net1 = CNNCifar_non(args=args).to(args.device)
    else:
        exit('Error: unrecognized model')

    net1.load_state_dict(w_cs)
    score_list = []


    inverted_scores = [1 / (score + 1e-8) for score in score_list]
    max_inverted_score = max(inverted_scores)
    min_inverted_score = min(inverted_scores)
    final_scores = []
    for score in inverted_scores:
        if max_inverted_score != min_inverted_score:
            normalized_scores = (score - min_inverted_score) / (max_inverted_score - min_inverted_score)
            adjusted_score = 2 * normalized_scores - 1
        else:
            adjusted_score = torch.tensor(1.0)
        final_scores.append(adjusted_score)

    for lk in w_net_grad.keys():
        w_net_grad[lk] = w_net_grad[lk].reshape([-1]).to(args.device)
    vectors = copy.deepcopy(w_locals)
    for i, v in enumerate(vectors):
        for name in v:
            v[name] = v[name].reshape([-1]).to(args.device)
        vectors[i] = torch.cat(list(v.values()))

    w = copy.deepcopy(w_locals[0])

    for lk in w.keys():
        for i in range(len(sign_gradients)):
            aggregated[lk] += tr_combined_tensor[i] * sign_gradients[i][lk]
        aggregated_grad[lk] = aggregated[lk] / total_sum

    error_decay = getattr(args, 'error_decay', 0.5)
    final_update = {}
    for lk in aggregated.keys():
        final_update[lk] = torch.sign(aggregated_grad[lk] + residual_error[lk])

    lr_scaled = -lr * 0.1
    for lk in net_global.keys():
        net_global[lk] += lr_scaled * final_update[lk]
    return net_global, momentums, residual_error