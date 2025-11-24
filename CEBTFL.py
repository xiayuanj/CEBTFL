import matplotlib
import time
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy
import numpy as np
from torchvision import datasets, transforms
import torch
import torch.nn.functional as F
from utils.sampling_dirichlet import *
from torch.utils.data import Subset
from utils.sampling import mnist_iid, mnist_noniid, cifar_iid, mnist_noniid_unequal, medmnist_iid, medmnist_noniid, \
    cifar_noniid
from utils.options import args_parser
from utils.attack import compromised_clients, untargeted_attack, compromised_edges
from models.Update import *
from models.Nets import MLP, CNNMnist, CNNCifar, CNNBlood, CNNMnist_non, CNNCifar_non, Blood_non
from models.test import test_img
import medmnist
from utils.compute_grad import *
from medmnist import INFO
import math


def edge_server(args, num_user, num_edge):
    selected_edges = max(int(args.frac_edge * args.num_edges), 1)
    users = []
    m = int(num_user / num_edge)
    n = num_user % num_edge
    num_users = list(range(num_user))

    np.random.shuffle(num_users)

    for _ in range(selected_edges):
        if len(num_users) >= m:
            idxs_users = num_users[:m]
            num_users = num_users[m:]
        else:
            idxs_users = num_users
            num_users = []

        id = np.random.choice(range(num_edge), 1, replace=False)[0]
        users.append((id, idxs_users))

    if n != 0 and num_users:
        id = np.random.choice(range(num_edge), 1, replace=False)[0]
        users.append((id, num_users))

    return users


if __name__ == '__main__':
    args = args_parser()
    args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    if args.dataset == 'mnist':
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST('../../../data/mnist/', train=True, download=True, transform=trans_mnist)
        dataset_test = datasets.MNIST('../../../data/mnist/', train=False, download=True, transform=trans_mnist)
        indices = torch.randperm(len(dataset_train))[:100]
        subset_dataset = Subset(dataset_train, indices)
        if args.iid == 1:
            dict_users = mnist_iid(dataset_train, args.num_clients)
        else:
            #dict_users = mnist_noniid(dataset_train, args.num_clients)
            dict_users = dirichlet_mnist_noniid(dataset_train, 0.1, args.num_clients)
    elif args.dataset == 'cifar':
        trans_cifar = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset_train = datasets.CIFAR10('../../../data/cifar', train=True, download=True, transform=trans_cifar)
        dataset_test = datasets.CIFAR10('../../../data/cifar', train=False, download=True, transform=trans_cifar)
        indices = torch.randperm(len(dataset_train))[:100]
        subset_dataset = Subset(dataset_train, indices)
        if args.iid:
            dict_users = cifar_iid(dataset_train, args.num_clients)
        else:
            #dict_users = cifar_noniid(dataset_train, args.num_clients)
            dict_users = dirichlet_cifar_noniid(dataset_train, 0.1, args.num_clients)

    elif args.dataset == 'bloodmnist':
        info = INFO[args.dataset]
        DataClass = getattr(medmnist, info['python_class'])
        trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[.5], std=[.5])])
        dataset_train = DataClass(split='train', transform=trans, download=True, as_rgb=True)
        dataset_test = DataClass(split='test', transform=trans, download=True, as_rgb=True)
        dataset_val = DataClass(split='val', transform=trans, download=True, as_rgb=True)
        indices = torch.randperm(len(dataset_train))[:100]
        subset_dataset = Subset(dataset_train, indices)
        if args.iid == 1:
            dict_users = medmnist_iid(dataset_train, args)
        else:
            #dict_users = medmnist_noniid(dataset_train, args)
            dict_users = dirichlet_bloodmnist_noniid(dataset_train, 0.1, args.num_clients)
    else:
        exit('Error: unrecognized dataset')

    img_size = dataset_train[0][0].shape

    if args.model == 'cnn' and args.dataset == 'cifar':
        net_glob = CNNCifar_non(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        net_glob = CNNMnist_non(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'bloodmnist':
        net_glob = Blood_non(args=args).to(args.device)
    elif args.model == 'mlp':
        len_in = 1
        for x in img_size:
            len_in *= x
        net_glob = MLP(dim_in=len_in, dim_hidden=args.dim_hidden, dim_out=args.num_classes).to(args.device)
    else:
        exit('Error: unrecognized model')

    net_glob.train()
    w_glob = net_glob.state_dict()
    if args.c_edge_frac > 0:
        compromised_edge_idxs = compromised_edges(args)
    else:
        compromised_edge_idxs = []
    print("compromised_edge_idxs:", compromised_edge_idxs)

    if args.c_frac > 0:
        compromised_idxs = compromised_clients(args)
    else:
        compromised_idxs = []
    print('compromised_idxs:', compromised_idxs)

    loss_train = []
    acc_test = []
    w_glob_0 = {k: torch.zeros_like(v) for k, v in net_glob.state_dict().items()}
    w_0 = copy.deepcopy(w_glob_0)
    w_glob_list = [w_glob_0]
    w_glob_edge_list = [w_glob_0]
    user_w_list = {i: [w_0] for i in range(args.num_clients)}
    w_edge_list = {i: [w_0] for i in range(args.num_edges)}
    momentums_list = {i: [w_glob_0] for i in range(args.num_clients)}
    momentums_edge_list = {i: [w_glob_0] for i in range(args.num_edges)}
    w_cs_list = [w_glob_0]
    w_glob_cs_list = [w_glob_0]
    residual_error = {lk: torch.zeros_like(param) for lk, param in w_glob.items()}

    for iter in range(args.epochs):
        w_glob_update = net_glob.state_dict()
        edge_grads = []
        edge_user = edge_server(args, args.num_clients, args.num_edges)

        for edge_id, idxs in edge_user:
            local_grads, loss_locals = [], []
            id_list = []

            for idx in idxs:
                if idx in compromised_idxs:
                    if args.p == "untarget":
                        local_grads.append(copy.deepcopy(untargeted_attack(net_glob.state_dict(), args)))
                    else:
                        if args.Flip_Labels == 1:
                            local = FlipLabelUpdate(args=args, dataset=dataset_train, idxs=dict_users[idx])
                            w, loss = local.train(net=copy.deepcopy(net_glob).to(args.device))
                            w_glob_list.append(net_glob.state_dict())
                            user_w_list[idx].append(w)
                            local_grad, momentums = compute_grad_cebtfl(net_glob.state_dict(), w, args.lr, args.beta1,
                                                                               momentums_list[idx][-1],
                                                                               w_glob_list[-2], w_glob_list[-1],
                                                                               user_w_list[idx][-2],
                                                                               user_w_list[idx][-1], args)
                            momentums_list[idx].append(momentums)
                            local_grads.append(local_grad)
                            loss_locals.append(copy.deepcopy(loss))
                        else:
                            local = CompromisedUpdate(args=args, dataset=dataset_train, idxs=dict_users[idx])
                            w, loss = local.train(net=copy.deepcopy(net_glob).to(args.device))
                            w_glob_list.append(net_glob.state_dict())
                            user_w_list[idx].append(w)
                            local_grad, momentums = compute_grad_cebtfl(net_glob.state_dict(), w, args.lr, args.beta1,
                                                                               momentums_list[idx][-1],
                                                                               w_glob_list[-2], w_glob_list[-1],
                                                                               user_w_list[idx][-2],
                                                                               user_w_list[idx][-1], args)
                            momentums_list[idx].append(momentums)

                            if args.Sign_Flip_attack == 1:
                                local_grad = Sign_Flip(local_grad)
                            elif args.Same_Value_attack == 1:
                                local_grad = Same_Value(local_grad)
                            elif args.Free_Riders == 1:
                                local_grad = Free_Riders(local_grad)
                            else:
                                local_grad = local_grad
                            local_grads.append(local_grad)
                            loss_locals.append(copy.deepcopy(loss))
                else:
                    start_ed_time = time.time()
                    local = BenignUpdate(args=args, dataset=dataset_train, idxs=dict_users[idx])
                    w, loss = local.train(net=copy.deepcopy(net_glob).to(args.device))
                    w_glob_list.append(net_glob.state_dict())
                    user_w_list[idx].append(w)
                    local_grad, momentums = compute_grad_cebtfl(net_glob.state_dict(), w, args.lr, args.beta1,
                                                                       momentums_list[idx][-1],
                                                                       w_glob_list[-2], w_glob_list[-1],
                                                                       user_w_list[idx][-2], user_w_list[idx][-1], args)
                    end_ed_time = time.time()
                    print("ED training time:", end_ed_time - start_ed_time)
                    momentums_list[idx].append(momentums)
                    local_grads.append(local_grad)
                    loss_locals.append(copy.deepcopy(loss))
                id_list.append(idx)

            start_es_time = time.time()

            local_edge = ValidationUpdate(args=args, dataset=subset_dataset)
            w_, _ = local_edge.train(net=copy.deepcopy(net_glob).to(args.device))
            w_edge_list[edge_id].append(w_)
            w_glob_edge_list.append(net_glob.state_dict())

            edge_grad, momentums_edge = cebtfl_edge(args, local_grads, net_glob.state_dict(), w_,
                                                         momentums_edge_list[edge_id][-1], w_glob_edge_list[-2],
                                                         w_glob_edge_list[-1],
                                                         w_edge_list[edge_id][-2], w_edge_list[edge_id][-1]
                                                         )
            end_es_time = time.time()
            print("ES training time:", end_es_time - start_es_time)

            momentums_edge_list[edge_id].append(momentums_edge)

            if edge_id in compromised_edge_idxs:
                if args.Sign_Flip_attack == 1:
                    edge_grad = Sign_Flip(edge_grad)
                elif args.Same_Value_attack == 1:
                    edge_grad = Same_Value(edge_grad)
                elif args.Free_Riders == 1:
                    edge_grad = Free_Riders(edge_grad)
                else:
                    edge_grad = edge_grad
                edge_grads.append(edge_grad)
            else:
                edge_grads.append(edge_grad)

        # 云服务器聚合
        start_cs_time = time.time()
        momentums_cs_list = [w_glob_0]
        local_cs = ValidationUpdate(args=args, dataset=subset_dataset)
        w_cs, _ = local_cs.train(net=copy.deepcopy(net_glob).to(args.device))
        w_cs_list.append(w_cs)
        w_glob_cs_list.append(net_glob.state_dict())

        w_glob, momentums_cs, residual_error = cebtfl_cs(args, net_glob.state_dict(), edge_grads, w_cs,
                                                                       momentums_cs_list[-1], w_glob_cs_list[-2],
                                                                       w_glob_cs_list[-1],
                                                                       w_cs_list[-2], w_cs_list[-1],
                                                                       subset_dataset, args.lr, residual_error)
        end_cs_time = time.time()
        print("CS training time:", end_cs_time - start_cs_time)
        momentums_cs_list.append(momentums_cs)
        net_glob.load_state_dict(w_glob)

        loss_avg = sum(loss_locals) / len(loss_locals) if loss_locals else 0
        net_glob.eval()
        acc_t, loss_t = test_img(net_glob, dataset_test, args)
        print("Round {:3d}, Testing accuracy: {:.4f}, loss {:.4f}".format(iter, acc_t, loss_t))
        acc_test.append(acc_t)
        loss_train.append(loss_t)
