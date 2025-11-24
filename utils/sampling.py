import numpy as np
from torchvision import datasets, transforms

def mnist_iid(dataset, num_users):
    """
    Sample I.I.D. client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def mnist_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """
    num_shards, num_imgs = 200, 300
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    labels = dataset.train_labels.numpy()

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:,idxs_labels[1,:].argsort()]
    idxs = idxs_labels[0,:]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate((dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users

def mnist_noniid_unequal(dataset, num_users):
    """
    Sample non-I.I.D client data from MNIST dataset s.t clients
    have unequal amount of data
    :param dataset:
    :param num_users:
    :returns a dict of clients with each clients assigned certain
    number of training imgs
    """
    # 60,000 training imgs --> 50 imgs/shard X 1200 shards
    num_shards, num_imgs = 1200, 50
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([]) for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    labels = dataset.train_labels.numpy()

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # Minimum and maximum shards assigned per client:
    min_shard = 1
    max_shard = 30

    # Divide the shards into random chunks for every client
    # s.t the sum of these chunks = num_shards
    random_shard_size = np.random.randint(min_shard, max_shard+1,
                                          size=num_users)
    random_shard_size = np.around(random_shard_size /
                                  sum(random_shard_size) * num_shards)
    random_shard_size = random_shard_size.astype(int)

    # Assign the shards randomly to each client
    if sum(random_shard_size) > num_shards:

        for i in range(num_users):
            # First assign each client 1 shard to ensure every client has
            # atleast one shard of data
            rand_set = set(np.random.choice(idx_shard, 1, replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)

        random_shard_size = random_shard_size-1

        # Next, randomly assign the remaining shards
        for i in range(num_users):
            if len(idx_shard) == 0:
                continue
            shard_size = random_shard_size[i]
            if shard_size > len(idx_shard):
                shard_size = len(idx_shard)
            rand_set = set(np.random.choice(idx_shard, shard_size,
                                            replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)
    else:

        for i in range(num_users):
            shard_size = random_shard_size[i]
            rand_set = set(np.random.choice(idx_shard, shard_size,
                                            replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)

        if len(idx_shard) > 0:
            # Add the leftover shards to the client with minimum images:
            shard_size = len(idx_shard)
            # Add the remaining shard to the client with lowest data
            k = min(dict_users, key=lambda x: len(dict_users.get(x)))
            rand_set = set(np.random.choice(idx_shard, shard_size,
                                            replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[k] = np.concatenate(
                    (dict_users[k], idxs[rand*num_imgs:(rand+1)*num_imgs]),
                    axis=0)

    return dict_users

def cifar_iid(dataset, num_users):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

def cifar_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return:
    """
    num_shards, num_imgs = 200, 250
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([]) for i in range(num_users)}
    idxs = np.arange(num_shards*num_imgs)
    #labels = dataset.train_labels.numpy()
    #labels = np.array(dataset.train_labels)
    labels = np.array(dataset.targets)

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    return dict_users

def medmnist_noniid(dataset, args):
    """
    Sample non-I.I.D client data from MedMNIST dataset (e.g., BloodMNIST)
    :param dataset: MedMNIST dataset object
    :param args:命令行参数
    :return: dict of client index -> sample indices
    """
    num_users = args.num_clients
    total_samples = len(dataset)

    # 计算碎片数量和每个碎片的样本数
    num_shards = 2 * num_users  # 每个客户端分配2个碎片
    num_imgs = total_samples // num_shards  # 每个碎片的样本数

    # 创建客户端索引字典
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}

    # 获取所有样本的标签
    labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        labels.append(label)
    labels = np.array(labels).flatten()  # 确保标签是一维数组

    # 创建索引数组并按键排序
    idxs = np.arange(total_samples)
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]  # 按标签排序
    sorted_idxs = idxs_labels[0, :].astype(int)  # 排序后的索引

    # 准备碎片索引
    idx_shard = [i for i in range(num_shards)]

    # 分配碎片给客户端
    for i in range(num_users):
        # 随机选择2个碎片
        rand_set = set(np.random.choice(idx_shard, 2, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)  # 移除已选碎片

        for rand in rand_set:
            # 计算当前碎片的起止位置
            start_idx = rand * num_imgs
            end_idx = (rand + 1) * num_imgs

            # 将碎片中的样本添加到客户端
            dict_users[i] = np.concatenate(
                (dict_users[i], sorted_idxs[start_idx:end_idx]),
                axis=0
            )

    return dict_users


def medmnist_noniid1(dataset, args):
    idxs = np.arange(len(dataset))
    labels = np.transpose(np.array(dataset.labels))

    dict_users = {i: list() for i in range(args.num_clients)}
    dict_labels = dict()

    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]

    idxs = list(idxs_labels[0])
    labels = idxs_labels[1]

    if args.quantity_skew:
        min_num, max_num = 500, 1000
        num_rand = np.random.randint(min_num, max_num + 1, size=args.num_clients)

    if args.alpha > 0:
        proportions = np.random.dirichlet(np.ones(args.num_classes) * args.alpha, args.num_clients)
    else:
        rand_class_num = np.random.randint(0, 10, size=args.num_clients)

    for i in range(args.num_classes):
        specific_class = set(np.extract(labels == i, idxs))
        dict_labels.update({i: specific_class})

    if args.alpha > 0:
        for i, prop in enumerate(proportions):

            if args.quantity_skew:
                prop = num_rand[i] * prop
            else:
                prop = args.num_data * prop

            rand_set = list()
            for c in range(args.num_classes):
                try:
                    rand_class = list(np.random.choice(list(dict_labels[c]), int(prop[c])))
                    dict_labels[c] = dict_labels[c] - set(rand_class)
                    rand_set = rand_set + rand_class
                except ValueError as v:
                    pass
            dict_users[i] = set(rand_set)
    else:
        rand_set = list()

        for i, class_num in enumerate(rand_class_num):
            rand_set = list()
            if args.quantity_skew:
                rand_class = list(np.random.choice(list(dict_labels[class_num]), num_rand[i]))
            else:
                rand_class = list(np.random.choice(list(dict_labels[class_num]), args.num_data))
            dict_labels[class_num] = dict_labels[class_num] - set(rand_class)

            rand_set = rand_set + rand_class
            dict_users[i] = set(rand_set)
    print("set(rand_set):", len(set(rand_set)))
    return dict_users


def medmnist_iid(dataset, args):
    num_items = int(len(dataset) / args.num_clients)
    print("num_items:", num_items)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(args.num_clients):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

if __name__ == '__main__':
    dataset_train = datasets.MNIST('../data/mnist/', train=True, download=True,
                                   transform=transforms.Compose([
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.1307,), (0.3081,))
                                   ]))
    num = 100
    d = mnist_noniid(dataset_train, num)
