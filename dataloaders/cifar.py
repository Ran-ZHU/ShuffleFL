# -*- coding: utf-8 -*-
"""
@Time: 2023/10/16 8:35 PM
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