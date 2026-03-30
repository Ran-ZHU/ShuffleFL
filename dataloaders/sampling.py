import numpy as np
from torchvision import datasets, transforms
import os
import json
import torch
import string
import random
from collections import defaultdict
from .language_utils import word_to_indices, letter_to_vec

def cifar_iid(dataset, num_users, motivation=False):
    """
    Sample I.I.D. client data from CIFAR10 dataset or CIFAR100 dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    if motivation:
        num_items = 500
        dict_users, all_idxs = {}, [i for i in range(int(num_items*num_users))]
    else:
        num_items = int(len(dataset)/num_users)
        dict_users, all_idxs = {}, [i for i in range(len(dataset))]

    for i in range(num_users):
        dict_users[i] = np.random.choice(all_idxs, num_items, replace=False)
        all_idxs = list(set(all_idxs) - set(dict_users[i]))
    return dict_users

def noniid_uniform(dataset, num_users, n_class, hold_class):
    np.random.seed(333)
    num_shards = int(num_users * hold_class)
    num_imgs = int((len(dataset)) / (num_shards))
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([]) for i in range(num_users)}
    idxs = np.arange(len(dataset))
    # labels = dataset.train_labels.numpy()
    labels = np.array(dataset.targets)

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # divide and assign
    for i in range(num_users):
        rand_set = []
        shard_per_class = num_shards/n_class
        rand_list_tmp = []
        ## randomly select several shards with different label
        for j in range(hold_class):
            rand = np.random.choice(idx_shard, 1)
            while j != 0 and (int(rand / shard_per_class) == int(rand_list_tmp[-1] / shard_per_class)):
                rand = np.random.choice(idx_shard, 1)
            rand_list_tmp.append(rand)
            rand_set.extend(rand)
            idx_shard = list(set(idx_shard) - set(rand))
        ###################################################
        for rand in rand_set:
            dict_users[i] = np.concatenate((dict_users[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0).astype(np.int)

    return dict_users

def unison_shuffled_copies(a, b):
    np.random.seed(333)
    assert len(a) == len(b)
    p = np.random.permutation(len(a))
    return a[p], b[p]

def dirichlet_distribution_fashion(dataset, n_class, num_users, concentration):
    np.random.seed(333)
    x, y = dataset.data, np.array(dataset.targets)
    n_sample = y.shape[0]
    n_max_sample = int(n_sample / num_users)
    idx_sample_to_client = [[] for _ in range(num_users)]
    for idx_class in range(n_class):
        sample_in_idx_class = np.where(y == idx_class)[0]
        np.random.shuffle(sample_in_idx_class)
        initial_dirichlet = np.random.dirichlet(np.repeat(concentration, num_users))
        dirichlet = np.array([p * (len(idx_client) < n_max_sample) for p, idx_client in zip(initial_dirichlet, idx_sample_to_client)])
        weight = dirichlet / np.sum(dirichlet)
        n_sample_per_client = (np.cumsum(weight) * len(sample_in_idx_class)).astype(int)[:-1]
        idx_sample_to_client = [idx_client + idx_sample.tolist() for idx_client, idx_sample in zip(idx_sample_to_client, np.split(sample_in_idx_class, n_sample_per_client))]

    dict_users = {i: np.array(idx_sample).astype(int) for i, idx_sample in zip(np.arange(num_users), idx_sample_to_client)}
    return dict_users

def select_numbers(num_users, num_devices, lowest_devices_num, greatest_devices_num):
    random.seed(333)
    numbers = [random.randint(lowest_devices_num, greatest_devices_num) for _ in range(num_users)]
    current_sum = np.sum(numbers)
    while current_sum != num_devices:
        index = random.randint(0, num_users-1)
        if current_sum > num_devices:
            numbers[index] -= 1
        else:
            numbers[index] += 1

        current_sum = np.sum(numbers)
    return numbers

def cifar10_devices_allocation(dataset, user_dict, num_devices, concentration):
    np.random.seed(333)
    user_num = len(user_dict)
    labels = np.array(dataset.targets)
    num_devices_for_each_user = select_numbers(user_num, num_devices, 3, 7)
    print ("The number of devices for each user:", num_devices_for_each_user)
    dict_devices = {i: np.array([]) for i in range(num_devices)}
    for i in range(user_num):
        y = labels[user_dict[i]]
        n_sample = y.shape[0]
        n_device = num_devices_for_each_user[i]
        n_max_sample = int(n_sample / n_device)
        idx_sample_to_device = [[] for _ in range(n_device)]
        for idx_class in set(y):
            sample_idx_in_y = np.where(y == idx_class)[0]
            sample_in_idx_class = user_dict[i][sample_idx_in_y]
            np.random.shuffle(sample_in_idx_class)
            initial_dirichlet = np.random.dirichlet(np.repeat(concentration, n_device))
            dirichlet = np.array([p * (len(idx_client) < n_max_sample) for p, idx_client in zip(initial_dirichlet, idx_sample_to_device)])
            weight = dirichlet / np.sum(dirichlet)
            np.random.shuffle(weight)
            n_sample_per_device = (np.cumsum(weight) * len(sample_in_idx_class)).astype(int)[:-1]
            idx_sample_to_device = [idx_client + idx_sample.tolist() for idx_client, idx_sample in zip(idx_sample_to_device, np.split(sample_in_idx_class, n_sample_per_device))]

        for idx_device, idx_sample in zip(np.arange(np.sum(num_devices_for_each_user[:i]), np.sum(num_devices_for_each_user[:i + 1])).astype(int), idx_sample_to_device):
            dict_devices[idx_device] = np.concatenate((dict_devices[idx_device], np.array(idx_sample)), axis=0).astype(int)
    return np.cumsum(num_devices_for_each_user), dict_devices

def client_inner_dirichlet_partition(dataset, n_class, num_users, dir_alpha, client_sample_nums):
    """Non-iid Dirichlet partition.

    The method is from The method is from paper `Federated Learning Based on Dynamic Regularization <https://openreview.net/forum?id=B7v4QMR6Z9w>`_.
    This function can be used by given specific sample number for all clients ``client_sample_nums``.
    It's different from :func:`hetero_dir_partition`.

    Args:
        targets (list or numpy.ndarray): Sample targets.
        num_clients (int): Number of clients for partition.
        num_classes (int): Number of classes in samples.
        dir_alpha (float): Parameter alpha for Dirichlet distribution.
        client_sample_nums (numpy.ndarray): A numpy array consisting ``num_clients`` integer elements, each represents sample number of corresponding clients.

    Returns:
        dict: ``{ client_id: indices}``.

    """

    targets = np.array(dataset.targets)

    rand_perm = np.random.permutation(targets.shape[0])
    targets = targets[rand_perm]

    class_priors = np.random.dirichlet(alpha=[dir_alpha] * n_class, size=num_users)
    prior_cumsum = np.cumsum(class_priors, axis=1)
    idx_list = [np.where(targets == i)[0] for i in range(n_class)]
    class_amount = [len(idx_list[i]) for i in range(n_class)]

    client_indices = [np.zeros(client_sample_nums[cid]).astype(np.int64) for cid in
                      range(num_users)]

    while np.sum(client_sample_nums) != 0:
        curr_cid = np.random.randint(num_users)
        # If current node is full resample a client
        print('Remaining Data: %d' % np.sum(client_sample_nums))
        if client_sample_nums[curr_cid] <= 0:
            continue
        client_sample_nums[curr_cid] -= 1
        curr_prior = prior_cumsum[curr_cid]
        while True:
            curr_class = np.argmax(np.random.uniform() <= curr_prior)
            # Redraw class label if no rest in current class samples
            if class_amount[curr_class] <= 0:
                continue
            class_amount[curr_class] -= 1
            client_indices[curr_cid][client_sample_nums[curr_cid]] = \
                idx_list[curr_class][class_amount[curr_class]]
            break
    client_dict = {cid: client_indices[cid] for cid in range(num_users)}

    return client_dict


# =================== Google Speech ===================
def dirichlet_distribution_speech(label_file_path, n_class, num_users, concentration):
    np.random.seed(333)
    y = torch.load(label_file_path).numpy()
    n_sample = y.shape[0]
    n_max_sample = int(n_sample / num_users)
    idx_sample_to_client = [[] for _ in range(num_users)]
    for idx_class in range(n_class):
        sample_in_idx_class = np.where(y == idx_class)[0]
        np.random.shuffle(sample_in_idx_class)
        initial_dirichlet = np.random.dirichlet(np.repeat(concentration, num_users))
        dirichlet = np.array([p * (len(idx_client) < n_max_sample) for p, idx_client in zip(initial_dirichlet, idx_sample_to_client)])
        weight = dirichlet / np.sum(dirichlet)
        n_sample_per_client = (np.cumsum(weight) * len(sample_in_idx_class)).astype(int)[:-1]
        idx_sample_to_client = [idx_client + idx_sample.tolist() for idx_client, idx_sample in zip(idx_sample_to_client, np.split(sample_in_idx_class, n_sample_per_client))]

    dict_users = {i: np.array(idx_sample).astype(int) for i, idx_sample in zip(np.arange(num_users), idx_sample_to_client)}
    return dict_users

def speech_devices_allocation(label_file_path, user_dict, num_devices, concentration):
    np.random.seed(333)
    user_num = len(user_dict)
    labels = torch.load(label_file_path).numpy()
    num_devices_for_each_user = select_numbers(user_num, num_devices, 3, 7)
    print ("The number of devices for each user:", num_devices_for_each_user)
    dict_devices = {i: np.array([]) for i in range(num_devices)}
    for i in range(user_num):
        y = labels[user_dict[i]]
        n_sample = y.shape[0]
        n_device = num_devices_for_each_user[i]
        n_max_sample = int(n_sample / n_device)
        idx_sample_to_device = [[] for _ in range(n_device)]
        for idx_class in set(y):
            sample_idx_in_y = np.where(y == idx_class)[0]
            sample_in_idx_class = user_dict[i][sample_idx_in_y]
            np.random.shuffle(sample_in_idx_class)
            initial_dirichlet = np.random.dirichlet(np.repeat(concentration, n_device))
            dirichlet = np.array([p * (len(idx_client) < n_max_sample) for p, idx_client in zip(initial_dirichlet, idx_sample_to_device)])
            weight = dirichlet / np.sum(dirichlet)
            np.random.shuffle(weight)
            n_sample_per_device = (np.cumsum(weight) * len(sample_in_idx_class)).astype(int)[:-1]
            idx_sample_to_device = [idx_client + idx_sample.tolist() for idx_client, idx_sample in zip(idx_sample_to_device, np.split(sample_in_idx_class, n_sample_per_device))]

        for idx_device, idx_sample in zip(np.arange(np.sum(num_devices_for_each_user[:i]), np.sum(num_devices_for_each_user[:i + 1])).astype(int), idx_sample_to_device):
            dict_devices[idx_device] = np.concatenate((dict_devices[idx_device], np.array(idx_sample)), axis=0).astype(int)
    return np.cumsum(num_devices_for_each_user), dict_devices

# ======================== FEMNIST =====================
def read_femnist_json(conf, data_dir):
    user_group_train = {}
    user_group_test = {}
    users_list = []
    data_x_train = []
    data_y_train = []
    data_x_test = []
    data_y_test = []
    num_users_train_total = 0
    num_sample_train_total = 0
    num_users_test_total = 0
    num_sample_test_total = 0
    files_final_use = []
    data_dir = os.path.join(data_dir, 'data')
    # handle train data first
    files = os.listdir(os.path.join(data_dir, 'train'))
    files = [f for f in files if f.endswith('.json')]
    for f in files:
        if num_users_train_total < conf['no_models']:
            files_final_use.append(f)
            file_path = os.path.join(data_dir, 'train', f)
            # handle json files
            with open(file_path, 'r') as inf:
                cdata = json.load(inf)
            # users in this json file
            users = cdata.get('users')
            raw_data = cdata.get('user_data')
            users_list.extend(users)
            for i in range(len(users)):
                # handle each user
                if num_users_train_total < conf['no_models']:
                    data_x_train.extend(raw_data.get(users[i]).get('x'))
                    data_y_train.extend(raw_data.get(users[i]).get('y'))
                    user_group_train[num_users_train_total] = [i + num_sample_train_total for i in
                                                               range(cdata.get('num_samples')[i])]
                    assert cdata.get('num_samples')[i] == len(raw_data.get(users[i]).get('x'))
                    num_users_train_total += 1
                    num_sample_train_total += cdata.get('num_samples')[i]
                    # print (cdata.get('num_samples')[i])
                else:
                    break
        else:
            break
    print (num_users_train_total, num_sample_train_total)
    #handle test data
    # files = os.listdir(os.path.join(data_dir, 'test'))
    # files = [f for f in files if f.endswith('.json')]
    test_files_final_use = [f.replace('train', 'test') for f in files_final_use]
    for f in test_files_final_use:
        if num_users_test_total < conf['no_models']:
            file_path = os.path.join(data_dir, 'test', f)
            #handle json files
            with open(file_path, 'r') as inf:
                cdata = json.load(inf)
            #users in this json file
            users = cdata.get('users')
            raw_data = cdata.get('user_data')
            for i in range(len(users)):
                #handle each user
                if num_users_test_total < conf['no_models']:
                    data_x_test.extend(raw_data.get(users[i]).get('x'))
                    data_y_test.extend(raw_data.get(users[i]).get('y'))
                    user_group_test[users_list.index(users[i])] = [i + num_sample_test_total for i in range(cdata.get('num_samples')[i])]
                    assert cdata.get('num_samples')[i] == len(raw_data.get(users[i]).get('x'))
                    num_users_test_total += 1
                    num_sample_test_total += cdata.get('num_samples')[i]
                else:
                    break
        else:
            break
    print (num_users_test_total, num_sample_test_total)
    assert len(user_group_train) == len(user_group_test)
    print("there are {} users\n".format(len(user_group_train)))
    assert len(data_x_train) == len(data_y_train)
    assert len(data_x_test) == len(data_y_test)

    return data_x_train, data_y_train, user_group_train, data_x_test, data_y_test, user_group_test

class FemnistDataset(torch.utils.data.Dataset):
    def __init__(self, data_x, data_y, transform = None):
        self.data = np.asarray(data_x, dtype=np.float32).reshape(-1, 28, 28, 1)
        self.targets = torch.LongTensor(data_y)
        self.transform = transform
    def __getitem__(self,  index):
        image = self.data[index]
        if(self.transform is not None):
            image = self.transform(image)
        targets = self.targets[index]
        return image, targets
    def __len__(self):
        return len(self.targets)

def femnist_devices_allocation(user_num, num_devices):
    np.random.seed(333)
    num_devices_for_each_user = select_numbers(user_num, num_devices, 3, 7)
    print ("The number of devices for each user:", num_devices_for_each_user)
    return np.cumsum(num_devices_for_each_user)

# ====================== Shakespeare ===================
def read_dir(data_dir):
    clients = []
    groups = []
    data = defaultdict(lambda: None)

    files = os.listdir(data_dir)
    files = [f for f in files if f.endswith('.json')]
    for f in files:
        file_path = os.path.join(data_dir, f)
        with open(file_path, 'r') as inf:
            cdata = json.load(inf)
        clients.extend(cdata['users'])
        if 'hierarchies' in cdata:
            groups.extend(cdata['hierarchies'])
        data.update(cdata['user_data'])

    clients = list(sorted(data.keys()))
    return clients, groups, data

def read_data(data_dir):
    train_data_dir = os.path.join(data_dir, 'data/train')
    test_data_dir = os.path.join(data_dir, 'data/test')
    train_clients, train_groups, train_data = read_dir(train_data_dir)
    test_clients, test_groups, test_data = read_dir(test_data_dir)

    assert train_clients == test_clients
    assert train_groups == test_groups

    return train_clients, train_groups, train_data, test_data

class ShakeSpeare(torch.utils.data.Dataset):
    def __init__(self, conf, dir, train=True):
        super(ShakeSpeare, self).__init__()
        train_clients, train_groups, train_data_temp, test_data_temp = read_data(dir)
        self.train = train
        self.conf = conf

        if self.train:
            self.dic_users = {}
            train_data_x = []
            train_data_y = []
            m = 0
            for i in range(len(train_clients)):
                if len(train_data_temp[train_clients[i]]['x']) < 23500:
                    continue
                if m == self.conf['no_users']:
                    break
                self.dic_users[m] = []
                l = len(train_data_x)
                cur_x = train_data_temp[train_clients[i]]['x']
                cur_y = train_data_temp[train_clients[i]]['y']
                for j in range(len(cur_x)):
                    self.dic_users[m].append(j + l)
                    train_data_x.append(cur_x[j])
                    train_data_y.append(cur_y[j])
                m += 1
            self.data = train_data_x
            self.targets = train_data_y
        else:
            test_data_x = []
            test_data_y = []
            for i in range(len(train_clients)):
                cur_x = test_data_temp[train_clients[i]]['x']
                cur_y = test_data_temp[train_clients[i]]['y']
                for j in range(len(cur_x)):
                    test_data_x.append(cur_x[j])
                    test_data_y.append(cur_y[j])
            self.data = test_data_x
            self.targets = test_data_y

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sentence, target = self.data[index], self.targets[index]
        indices = word_to_indices(sentence)
        target = letter_to_vec(target)
        # y = indices[1:].append(target)
        # target = indices[1:].append(target)
        indices = torch.LongTensor(np.array(indices))
        # y = torch.Tensor(np.array(y))
        # target = torch.LongTensor(np.array(target))
        return indices, target

    def get_client_dic(self):
        if self.train:
            return self.dic_users
        else:
            exit("The test dataset do not have dic_users!")

def shakespeare_devices_allocation(dataset, user_dict, num_devices, concentration):
    np.random.seed(333)
    user_num = len(user_dict)
    labels = np.array(dataset.targets)
    num_devices_for_each_user = select_numbers(user_num, num_devices, 3, 7)
    print ("The number of devices for each user:", num_devices_for_each_user)
    dict_devices = {i: np.array([]) for i in range(num_devices)}
    for i in range(user_num):
        y = labels[user_dict[i]]
        n_sample = y.shape[0]
        n_device = num_devices_for_each_user[i]
        n_max_sample = int(n_sample / n_device)
        idx_sample_to_device = [[] for _ in range(n_device)]
        for idx_class in set(y):
            sample_idx_in_y = np.where(y == idx_class)[0]
            sample_in_idx_class = np.array(user_dict[i])[sample_idx_in_y]
            np.random.shuffle(sample_in_idx_class)
            initial_dirichlet = np.random.dirichlet(np.repeat(concentration, n_device))
            dirichlet = np.array([p * (len(idx_client) < n_max_sample) for p, idx_client in zip(initial_dirichlet, idx_sample_to_device)])
            weight = dirichlet / np.sum(dirichlet)
            np.random.shuffle(weight)
            n_sample_per_device = (np.cumsum(weight) * len(sample_in_idx_class)).astype(int)[:-1]
            idx_sample_to_device = [idx_client + idx_sample.tolist() for idx_client, idx_sample in zip(idx_sample_to_device, np.split(sample_in_idx_class, n_sample_per_device))]

        for idx_device, idx_sample in zip(np.arange(np.sum(num_devices_for_each_user[:i]), np.sum(num_devices_for_each_user[:i + 1])).astype(int), idx_sample_to_device):
            dict_devices[idx_device] = np.concatenate((dict_devices[idx_device], np.array(idx_sample)), axis=0).astype(int)
    return np.cumsum(num_devices_for_each_user), dict_devices

# =================== HAR box dataset ===================
def sliding_window(original_data, window_length, step):
	samples = []
	for i in range(0, len(original_data), step):
		if i+100 <= len(original_data):
			sample = np.array(original_data[i:i+window_length][:,1:])
			samples.append(sample)

	samples = np.array(samples)
	return samples

def load_data_with_sliding_window(user_id, window_length, step):
	# dataset append and split

	class_set = ['Call','Hop','typing','Walk','Wave']

	buffer_sample = []
	buffer_label = []
	for class_id in range(5):
		read_path = './data/HARBox/' +  str(user_id) + '/' + str(class_set[class_id]) + '_train' + '.txt'
		if os.path.exists(read_path):
			#temp_original_data -> (num_sample * 10) 10=[time_stamp, 9-axis IMU]
			temp_original_data = np.loadtxt(read_path)
			temp_sample = sliding_window(temp_original_data, window_length, step)

			num_sample = temp_sample.shape[0]
			temp_label = (class_id * np.ones(num_sample)).astype(int)
			buffer_sample.append(temp_sample)
			buffer_label.append(temp_label)

	samples = np.concatenate([np.array(j) for j in buffer_sample])
	labels = np.concatenate([np.array(j) for j in buffer_label])

	return samples, labels, len(labels)

def load_HARbox_data(train, train_client_num, test_client_num, window_length, step):
    if train:
        client_start = 1
        client_end = train_client_num + 1
    else:
        client_start = train_client_num + 1
        client_end = train_client_num + test_client_num + 1

    data = []; label = []; data_label = []
    length_each_subject = []
    dict_users = {i: np.array([]) for i in range(int(client_end - client_start))}
    i = 0
    for current_user_id in range(client_start, client_end):
        print("USER:", current_user_id)
        client_samples, client_labels, sample_num = load_data_with_sliding_window(current_user_id, window_length, step)
        length_each_subject.append(sample_num)
        dict_users[i] = np.concatenate((dict_users[i], np.arange(np.sum(length_each_subject[:-1]), np.sum(length_each_subject[:]))), axis=0).astype(np.int)
        i += 1

        data.append(client_samples)
        label.append(client_labels)

    data = np.concatenate([np.array(j) for j in data])
    label = np.concatenate([np.array(j) for j in label])

    for j in range(len(label)):
        data_label.append((data[j], label[j]))
    data_label = np.array(data_label)

    return data_label, dict_users

def load_HARbox_data_double(train, train_client_num, test_client_num, window_length, step):
    np.random.seed(333)
    if train:
        client_start = 1
        client_end = train_client_num + 1
        dict_users = {i: np.array([]) for i in range(int(2*(client_end - client_start)))}
    else:
        client_start = train_client_num + 1
        client_end = train_client_num + test_client_num + 1
        dict_users = {i: np.array([]) for i in range(int(client_end - client_start))}

    data = []; label = []; data_label = []
    length_each_subject = []
    i = 0
    for current_user_id in range(client_start, client_end):
        print("USER:", current_user_id)
        client_samples, client_labels, sample_num = load_data_with_sliding_window(current_user_id, window_length, step)
        data.append(client_samples)
        label.append(client_labels)
        length_each_subject.append(sample_num)
        if train:
            client_all_index = [i for i in range(sample_num)]
            index_s1 = []; index_s2 = []
            index_s1_tmp = []; index_s2_tmp = []
            for m in set(client_labels):
                index_subject = [j for j in client_all_index if client_labels[j] == m]
                num_per_class = np.random.choice(np.arange(0, len(index_subject), 1), 1)
                index_s1_tmp = np.random.choice(index_subject, num_per_class, replace=False)
                index_s2_tmp = list(set(index_subject) - set(index_s1_tmp))

                index_s1.extend(index_s1_tmp)
                index_s2.extend(index_s2_tmp)
                index_s1_tmp = []; index_s2_tmp = []
            for c in range(2):
                if c == 0:
                    print(">>>>>Split two clients")
                    half_index = index_s1
                elif c == 1:
                    half_index = index_s2
                dict_users[i] = np.concatenate(
                    (dict_users[i], half_index+np.sum(length_each_subject[:-1])),
                    axis=0).astype(np.int)
                i += 1
        else:
            dict_users[i] = np.concatenate((dict_users[i], np.arange(np.sum(length_each_subject[:-1]), np.sum(length_each_subject[:]))), axis=0).astype(np.int)
            i += 1


    data = np.concatenate([np.array(j) for j in data])
    label = np.concatenate([np.array(j) for j in label])

    for j in range(len(label)):
        data_label.append((data[j], label[j]))
    data_label = np.array(data_label)

    return data_label, dict_users

def load_HARbox_data_double_v2(train, train_client_num, test_client_num, window_length, step):
    """
      This function loads data of each subject in list_of_subjects
      and split the date of each user into two shards holding in two clients,
      and returns the list of subjects data.
      """
    np.random.seed(333)
    if train:
        client_start = 1
        client_end = train_client_num + 1
        dict_users = {i: np.array([]) for i in range(int(2*(client_end - client_start)))}
    else:
        client_start = train_client_num + 1
        client_end = train_client_num + test_client_num + 1
        dict_users = {i: np.array([]) for i in range(int(client_end - client_start))}

    data = []; label = []; data_label = []
    length_each_subject = []
    i = 0
    for current_user_id in range(client_start, client_end):
        print("USER:", current_user_id)
        client_samples, client_labels, sample_num = load_data_with_sliding_window(current_user_id, window_length, step)
        data.append(client_samples)
        label.append(client_labels)
        length_each_subject.append(sample_num)
        if train:
            client_all_index = [i for i in range(sample_num)]
            classes_list = np.random.choice(np.arange(0, 5, 1), 2, replace=False)
            half_index_c1 = [j for j in client_all_index if client_labels[j] in classes_list]
            half_index_c2 = list(set(client_all_index) - set(half_index_c1))

            for c in range(2):
                if c == 0:
                    print(">>>>>Split two clients")
                    half_index = half_index_c1
                elif c == 1:
                    half_index = half_index_c2
                dict_users[i] = np.concatenate(
                    (dict_users[i], half_index+np.sum(length_each_subject[:-1])),
                    axis=0).astype(np.int)
                i += 1
        else:
            dict_users[i] = np.concatenate((dict_users[i], np.arange(np.sum(length_each_subject[:-1]), np.sum(length_each_subject[:]))), axis=0).astype(np.int)
            i += 1


    data = np.concatenate([np.array(j) for j in data])
    label = np.concatenate([np.array(j) for j in label])

    for j in range(len(label)):
        data_label.append((data[j], label[j]))
    data_label = np.array(data_label)

    return data_label, dict_users

if __name__ == '__main__':
    # transform_train = transforms.Compose([
    #     transforms.RandomCrop(32, padding=4),
    #     transforms.RandomHorizontalFlip(),
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    # ])
    # transform_test = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    # ])
    #
    # train_datasets = datasets.CIFAR10('../data/cifar10', train=True, download=True, transform=transform_train)
    # eval_datasets = datasets.CIFAR10('../data/cifar10', train=False, download=True, transform=transform_test)
    # dict_users = dirichlet_distribution_fashion(dataset=train_datasets, n_class=10, num_users=20, concentration=0.5)
    # num_devices_for_each_user, dict_devices = cifar10_devices_allocation(dataset=train_datasets, user_dict=dict_users, num_devices=100, concentration=0.5)
    #
    # labels = np.array(train_datasets.targets)
    # for j in range(len(dict_devices)):
    #     print (">>>>>>Device ", j)
    #     original_labels = labels[list(dict_devices[j])].tolist()
    #     for item in sorted(set(original_labels)):
    #         print('Class %d has found %d' % (item, original_labels.count(item)))
    #     if j > 6:
    #         break
    train_clients, train_groups, train_data_temp, test_data_temp = read_data("../data/shakespeare/")









