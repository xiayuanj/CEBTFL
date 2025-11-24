import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def test_img(net_g, datatest, args):
    device = torch.device("cuda:0" if args.gpu != -1 and torch.cuda.is_available() else "cpu")
    net_g.eval()
    # testing
    test_loss = 0
    correct = 0
    net_g.to(device)
    data_loader = DataLoader(datatest, batch_size=args.bs)
    l = len(data_loader)
    for idx, (data, target) in enumerate(data_loader):
        if args.gpu == -1:
            data, target = data.cpu(), target.cpu()
        else:
            data, target = data.to(device), target.to(device)
        log_probs = net_g(data)
        test_loss += F.cross_entropy(log_probs, target.long().squeeze(dim=-1), reduction='sum').item()
        y_pred = log_probs.data.max(1, keepdim=True)[1]
        correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()


    test_loss /= len(data_loader.dataset)
    accuracy = 100.00 * correct / len(data_loader.dataset)
    if args.verbose:
        print('\nTest set: Average loss: {:.4f} \nAccuracy: {}/{} ({:.2f}%)\n'.format(
            test_loss, correct, len(data_loader.dataset), accuracy))
    return accuracy, test_loss

