import numpy as np
from torchvision import datasets, transforms
from utils.options import args_parser
from torch.utils.data import DataLoader, Subset
args = args_parser()


def dirichlet_mnist_noniid(train_data, alpha, n_clients):
    min_size_per_client = 10
    seed = 42
    np.random.seed(seed)

    # 获取标签
    if hasattr(train_data, 'targets'):
        train_labels = np.array(train_data.targets)
    elif hasattr(train_data, 'labels'):
        train_labels = np.array(train_data.labels)
    else:
        train_labels = np.array([train_data[i][1] for i in range(len(train_data))])

    n_classes = train_labels.max() + 1
    min_size = 0
    attempt = 0

    while min_size < min_size_per_client:
        attempt += 1
        if attempt > 50:
            raise RuntimeError("Too many resampling attempts, try increasing alpha or reducing n_clients.")

        label_distribution = np.random.dirichlet([alpha] * n_clients, n_classes)
        class_idcs = [np.where(train_labels == y)[0] for y in range(n_classes)]
        client_idcs = [[] for _ in range(n_clients)]
        for k_idcs, fracs in zip(class_idcs, label_distribution):
            np.random.shuffle(k_idcs)
            proportions = fracs / fracs.sum()
            num_samples = len(k_idcs)
            client_samples = np.floor(proportions * num_samples).astype(int)
            remainder = num_samples - client_samples.sum()
            if remainder > 0:
                top_clients = np.argsort(proportions)[-remainder:]
                for client_id in top_clients:
                    client_samples[client_id] += 1
            start_idx = 0
            for i, count in enumerate(client_samples):
                if count > 0:
                    client_idcs[i].extend(k_idcs[start_idx:start_idx + count])
                    start_idx += count
        client_idcs = [np.array(idcs) for idcs in client_idcs]

        sizes = [len(idcs) for idcs in client_idcs]
        min_size = min(sizes)
        if attempt % 10 == 0:
            print(f"attemple {attempt}: min samples={min_size}, mean samples={np.mean(sizes):.1f}")

    print(f"✅ Dirichlet successful: attempt numbers={attempt}, min numbers of clients={min_size}, mean samples={np.mean(sizes):.1f}")
    print(f" Sample number distribution: min={min(sizes)}, max={max(sizes)}, Standard deviation={np.std(sizes):.1f}")
    for i, idcs in enumerate(client_idcs):
        if len(idcs) == 0:
            print(f" error: client {i} no samples！")

    return client_idcs


def dirichlet_cifar_noniid(train_data, alpha, n_clients):
    min_size_per_client = 10
    seed = 42
    np.random.seed(seed)

    if hasattr(train_data, 'targets'):
        train_labels = np.array(train_data.targets)
    elif hasattr(train_data, 'labels'):
        train_labels = np.array(train_data.labels)
    else:
        train_labels = np.array([train_data[i][1] for i in range(len(train_data))])

    n_classes = len(np.unique(train_labels))

    min_size = 0
    attempt = 0
    while min_size < min_size_per_client:
        attempt += 1
        if attempt > 50:
            raise RuntimeError("Too many resampling attempts, try increasing alpha or reducing n_clients.")
        label_distribution = np.random.dirichlet([alpha] * n_clients, n_classes)
        class_idcs = [np.where(train_labels == y)[0] for y in range(n_classes)]
        client_idcs = [[] for _ in range(n_clients)]

        for k_idcs, fracs in zip(class_idcs, label_distribution):
            np.random.shuffle(k_idcs)
            split_points = (np.cumsum(fracs)[:-1] * len(k_idcs)).astype(int)
            split_subsets = np.split(k_idcs, split_points)
            if sum(len(s) for s in split_subsets) != len(k_idcs):
                missing = len(k_idcs) - sum(len(s) for s in split_subsets)
                if missing > 0:
                    split_subsets[-1] = np.concatenate([split_subsets[-1], k_idcs[-missing:]])

            for i, idcs in enumerate(split_subsets):
                client_idcs[i].extend(idcs)

        client_idcs = [np.array(idcs) for idcs in client_idcs]
        sizes = [len(idcs) for idcs in client_idcs]
        min_size = min(sizes)

    print(f"✅ Dirichlet successful: attempt number={attempt}, min number of clients={min_size}, min samples={np.mean(sizes):.1f}")
    return client_idcs


def dirichlet_bloodmnist_noniid(dataset, alpha, n_clients):
    min_size_per_client = 10
    seed = 42
    np.random.seed(seed)
    labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        labels.append(label)
    train_labels = np.array(labels).flatten()

    n_classes = train_labels.max() + 1
    min_size = 0
    attempt = 0

    print(f" BloodMNIST information: total samples={len(dataset)}, class number={n_classes}, client number={n_clients}, alpha={alpha}")

    while min_size < min_size_per_client:
        attempt += 1
        if attempt > 50:
            raise RuntimeError(
                f"Too many resampling attempts ({attempt}), try increasing alpha (current: {alpha}) or reducing n_clients (current: {n_clients})."
            )
        label_distribution = np.random.dirichlet([alpha] * n_clients, n_classes)
        class_idcs = [np.where(train_labels == y)[0] for y in range(n_classes)]
        client_idcs = [[] for _ in range(n_clients)]
        for k_idcs, fracs in zip(class_idcs, label_distribution):
            np.random.shuffle(k_idcs)
            proportions = fracs / fracs.sum()
            num_samples = len(k_idcs)
            client_samples = np.floor(proportions * num_samples).astype(int)
            remainder = num_samples - client_samples.sum()
            if remainder > 0:
                top_clients = np.argsort(proportions)[-remainder:]
                for client_id in top_clients:
                    client_samples[client_id] += 1
            start_idx = 0
            for i, count in enumerate(client_samples):
                if count > 0:
                    client_idcs[i].extend(k_idcs[start_idx:start_idx + count])
                    start_idx += count
        client_idcs = [np.array(idcs, dtype='int64') for idcs in client_idcs]
        sizes = [len(idcs) for idcs in client_idcs]
        min_size = min(sizes)

        if attempt % 10 == 0:
            print(f"{attempt}: min size={min_size}, mean samples={np.mean(sizes):.1f}")

    print(f" Dirichlet successful: attempt number={attempt}, min number of clients={min_size}, mean samples={np.mean(sizes):.1f}")
    print(f" Sample number distribution: min={min(sizes)}, max={max(sizes)}, Standard deviation={np.std(sizes):.1f}")

    dict_users = {i: client_idcs[i] for i in range(n_clients)}
    for i, idcs in dict_users.items():
        if len(idcs) == 0:
            print(f"error: client {i} no sample！")
    if args.verbose if hasattr(args, 'verbose') else False:
        for i in range(min(5, n_clients)):
            client_labels = train_labels[dict_users[i]]
            label_counts = np.bincount(client_labels, minlength=n_classes)
            print(f" client {i}: {label_counts}")

    return dict_users






