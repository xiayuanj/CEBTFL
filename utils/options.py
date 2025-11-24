
import argparse

def args_parser():
    parser = argparse.ArgumentParser()
    # federated arguments
    parser.add_argument('--epochs', type=int, default=100, help="rounds of training")
    parser.add_argument('--num_clients', type=int, default=25, help="number of users: K")
    parser.add_argument('--num_edges', type=int, default=5, help="number of users: G")
    parser.add_argument('--frac', type=float, default=1, help="the fraction of clients: C")
    parser.add_argument('--frac_edge', type=float, default=1, help="the fraction of edges: C_edge")
    parser.add_argument('--local_ep', type=int, default=5, help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=64, help="local batch size: B")
    parser.add_argument('--bs', type=int, default=64, help="test batch size")
    parser.add_argument('--lr', type=float, default=0.015, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.5, help="SGD momentum (default: 0.5)")
    parser.add_argument('--split', type=str, default='user', help="train-test split type, user or sample")
    parser.add_argument('--beta1', type=float, default=0.9, help='beta1 for Adam')
    parser.add_argument('--beta2', type=float, default=0.99, help='beta2 for Adam')
    parser.add_argument('--weight_decay', type=float, default=0.001, help='Weight decay')
    parser.add_argument('--l1_lamda', type=float, default=0.6, help='l1_norm')
    parser.add_argument('--l1_gamma', type=float, default=0.4, help='l1_norm_g')
    parser.add_argument('--alpha', default=10.0, type=float, help="random distribution fraction alpha")
    parser.add_argument('--num_data', type=int, default=100, help="number of data per client for label skew")

    # model arguments
    #parser.add_argument('--model', type=str, default='mlp', help='model name')
    parser.add_argument('--model', type=str, default='cnn', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9, help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to use for convolution')
    parser.add_argument('--norm', type=str, default='batch_norm', help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32, help="number of filters for conv nets")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than strided convolutions")
    parser.add_argument('--ds', type=int, default=20, help="dummy batch size")

    # other arguments
    parser.add_argument('--dataset', type=str, default='mnist', help="name of dataset")
    parser.add_argument('--iid', type=int, default=0, help='Default set to IID. Set to 0 for non-IID.')
    parser.add_argument('--num_classes', type=int, default=10, help="number of classes")
    parser.add_argument('--num_channels', type=int, default=1, help="number of channels of imges")
    parser.add_argument('--gpu', type=int, default=0, help="GPU ID, -1 for CPU")
    parser.add_argument('--verbose', action='store_true', help='verbose print')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')

    parser.add_argument('--method', type=str, default='fedavg',
                        help="aggregation method: fedavg|krum|multi-krum|trimmed_mean|fang|dca|cs|cs_dca")
    parser.add_argument('--c_frac', default=0.0, type=float, help="fraction of compromised clients")
    parser.add_argument('--c_edge_frac', default=0.0, type=float, help="fraction of compromised edges")

    parser.add_argument('--dim_hidden', type=int, default=64, help='number of dim_hidden')
    parser.add_argument('--Sign_Flip_attack', type=int, default=0, help='the type of attack')
    parser.add_argument('--Same_Value_attack', type=int, default=0, help='the type of attack')
    parser.add_argument('--Free_Riders', type=int, default=0, help='the type of attack')
    parser.add_argument('--Flip_Labels', type=int, default=0, help='the type of attack')

    args = parser.parse_args()
    return args
