# -*- coding: utf-8 -*-
"""
@Time: 2023/10/29 7:22 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import os
import numpy as np
import torch
import random
from torchvision import datasets, transforms
import pandas as pd

def sliding_window(original_data, window_length, step):
	samples = []
	for i in range(0, len(original_data), step):
		if i+100 <= len(original_data):
			sample = np.array(original_data[i:i+window_length][:,1:])
			samples.append(sample)
	return samples

def load_data_with_sliding_window(user_id, window_length, step, dir):
	# dataset append and split

	class_set = ['Call', 'Hop', 'typing', 'Walk', 'Wave']

	buffer_sample = []
	buffer_label = []
	for class_id in range(5):
		read_path = os.path.join(dir, "data/{}/{}_train.txt".format(user_id, class_set[class_id]))
		if os.path.exists(read_path):
			# temp_original_data -> (num_sample * 10) 10=[time_stamp, 9-axis IMU]
			temp_original_data = np.loadtxt(read_path)
			temp_sample = sliding_window(temp_original_data, window_length, step)

			num_sample = len(temp_sample)
			temp_label = [class_id for i in range(num_sample)]
			buffer_sample.extend(temp_sample)
			buffer_label.extend(temp_label)

	buffer_label = np.array(buffer_label).astype(int)
	return buffer_sample, buffer_label, len(buffer_label)

class HARBox(torch.utils.data.Dataset):
    def __init__(self, conf, dir, train_client_num, test_client_num, window_length, step, train=True):
        super(HARBox, self).__init__()
        self.train_client_num = train_client_num
        self.test_client_num = test_client_num
        self.train = train
        self.conf = conf
        self.step = step
        self.window_length = window_length
        self.dir = dir

        if self.train:
            client_start = 1
            client_end = self.train_client_num + 1
        else:
            client_start = self.train_client_num + 1
            client_end = self.train_client_num + test_client_num + 1

        self.dic_users = {}
        data_x = []
        data_y = []
        m = 0
        for current_user_id in range(client_start, client_end):
            client_samples, client_labels, sample_num = load_data_with_sliding_window(current_user_id, self.window_length, self.step, self.dir)
            self.dic_users[m] = []
            l = len(data_x)
            for j in range(sample_num):
                self.dic_users[m].append(j + l)
                data_x.append(client_samples[j])
                data_y.append(client_labels[j])
            m += 1
        self.data = data_x
        self.targets = data_y
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample, target = self.data[index], self.targets[index]
        return torch.from_numpy(sample), torch.from_numpy(np.array(target))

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
        if current_sum > num_devices and numbers[index] > 2:
            numbers[index] -= 1
        else:
            numbers[index] += 1

        current_sum = np.sum(numbers)
    return numbers

def HARBox_devices_allocation(dataset, user_dict, num_devices, concentration):
    np.random.seed(333)
    user_num = len(user_dict)
    labels = np.array(dataset.targets)
    num_devices_for_each_user = select_numbers(user_num, num_devices, 3, 5)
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