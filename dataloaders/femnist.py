# -*- coding: utf-8 -*-
"""
@Time: 2023/4/26 5:37 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import numpy as np
from torchvision import datasets, transforms
import os
import json
import torch
import string
import random
from collections import defaultdict
from .utils_data import read_data

class FEMNIST(torch.utils.data.Dataset):
    """
    This dataset is derived from the Leaf repository
    (https://github.com/TalwalkarLab/leaf) pre-processing of the Extended MNIST
    dataset, grouping examples by writer. Details about Leaf were published in
    "LEAF: A Benchmark for Federated Settings" https://arxiv.org/abs/1812.01097.
    """

    def __init__(self, conf, dir, train=True, transform=None, target_transform=None):
        super(FEMNIST, self).__init__()
        self.transform = transform
        self.target_transform = target_transform
        self.train = train
        self.conf = conf
        train_clients, train_groups, train_data_temp, test_data_temp = read_data(dir)

        if self.train:
            self.dic_users = {}
            train_data_x = []
            train_data_y = []
            m = 0
            for i in range(len(train_clients)):
                if len(train_data_temp[train_clients[i]]['x']) < 300:
                    continue
                if m == self.conf['no_models']:
                    break
                self.dic_users[m] = []
                l = len(train_data_x)
                cur_x = train_data_temp[train_clients[i]]['x']
                cur_y = train_data_temp[train_clients[i]]['y']
                for j in range(len(cur_x)):
                    self.dic_users[m].append(j + l)
                    train_data_x.append(np.array(cur_x[j]).reshape(28, 28))
                    train_data_y.append(cur_y[j])
                m += 1
            self.data = train_data_x
            self.targets = train_data_y
        else:
            test_data_x = []
            test_data_y = []
            m = 0
            for i in range(len(train_clients)):
                if len(train_data_temp[train_clients[i]]['x']) < 300:
                    continue
                if m == self.conf['no_models']:
                    break
                cur_x = test_data_temp[train_clients[i]]['x']
                cur_y = test_data_temp[train_clients[i]]['y']
                for j in range(len(cur_x)):
                    test_data_x.append(np.array(cur_x[j]).reshape(28, 28))
                    test_data_y.append(cur_y[j])
                m += 1
            self.data = test_data_x
            self.targets = test_data_y

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = np.array([img])
        # img = Image.fromarray(img, mode='L')
        # if self.transform is not None:
        #     img = self.transform(img)
        # if self.target_transform is not None:
        #     target = self.target_transform(target)
        return torch.from_numpy((0.5-img)/0.5).float(), target

    def __len__(self):
        return len(self.data)

    def get_client_dic(self):
        if self.train:
            return self.dic_users
        else:
            exit("The test dataset do not have dic_users!")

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

def femnist_devices_allocation(user_num, num_devices):
    np.random.seed(333)
    num_devices_for_each_user = select_numbers(user_num, num_devices, 3, 7)
    print ("The number of devices for each user:", num_devices_for_each_user)
    return np.cumsum(num_devices_for_each_user)

# def femnist_devices_allocation(dataset, user_dict, num_devices, concentration):
#     np.random.seed(333)
#     user_num = len(user_dict)
#     labels = np.array(dataset.targets)
#     num_devices_for_each_user = select_numbers(user_num, num_devices, 2, 4)
#     print ("The number of devices for each user:", num_devices_for_each_user)
#     dict_devices = {i: np.array([]) for i in range(num_devices)}
#     for i in range(user_num):
#         y = labels[user_dict[i]]
#         n_sample = y.shape[0]
#         n_device = num_devices_for_each_user[i]
#         n_max_sample = int(n_sample / n_device)
#         idx_sample_to_device = [[] for _ in range(n_device)]
#         for idx_class in set(y):
#             sample_idx_in_y = np.where(y == idx_class)[0]
#             sample_in_idx_class = np.array(user_dict[i])[sample_idx_in_y]
#             np.random.shuffle(sample_in_idx_class)
#             initial_dirichlet = np.random.dirichlet(np.repeat(concentration, n_device))
#             dirichlet = np.array([p * (len(idx_client) < n_max_sample) for p, idx_client in zip(initial_dirichlet, idx_sample_to_device)])
#             weight = dirichlet / np.sum(dirichlet)
#             np.random.shuffle(weight)
#             n_sample_per_device = (np.cumsum(weight) * len(sample_in_idx_class)).astype(int)[:-1]
#             idx_sample_to_device = [idx_client + idx_sample.tolist() for idx_client, idx_sample in zip(idx_sample_to_device, np.split(sample_in_idx_class, n_sample_per_device))]
#
#         for idx_device, idx_sample in zip(np.arange(np.sum(num_devices_for_each_user[:i]), np.sum(num_devices_for_each_user[:i + 1])).astype(int), idx_sample_to_device):
#             dict_devices[idx_device] = np.concatenate((dict_devices[idx_device], np.array(idx_sample)), axis=0).astype(int)
#     return np.cumsum(num_devices_for_each_user), dict_devices