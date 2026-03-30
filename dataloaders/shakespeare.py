# -*- coding: utf-8 -*-
"""
@Time: 2023/9/7 10:07 PM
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
from .language_utils import word_to_indices, letter_to_vec, list_to_indices
from .utils_data import read_data

class ShakeSpeare(torch.utils.data.Dataset):
    def __init__(self, conf, dir, sub, train=True):
        super(ShakeSpeare, self).__init__()
        train_clients, train_groups, train_data_temp, test_data_temp = read_data(dir)
        self.train = train
        self.conf = conf
        self.sub = sub

        if self.train:
            self.dic_users = {}
            train_data_x = []
            train_data_y = []
            m = 0
            for i in range(len(train_clients)):
                if len(train_data_temp[train_clients[i]]['x']) > 5000 or len(train_data_temp[train_clients[i]]['x']) < 2000:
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
            m = 0
            for i in range(len(train_clients)):
                if len(train_data_temp[train_clients[i]]['x']) > 5000 or len(train_data_temp[train_clients[i]]['x']) < 2000:
                    continue
                if m == self.conf['no_users']:
                    break
                cur_x = test_data_temp[train_clients[i]]['x']
                cur_y = test_data_temp[train_clients[i]]['y']
                for j in range(len(cur_x)):
                    test_data_x.append(cur_x[j])
                    test_data_y.append(cur_y[j])
                m += 1
            self.data = test_data_x
            self.targets = test_data_y

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sentence, target = self.data[index], self.targets[index]
        indices = word_to_indices(sentence, self.sub)
        target = letter_to_vec(target, self.sub)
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