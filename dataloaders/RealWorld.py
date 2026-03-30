# -*- coding: utf-8 -*-
"""
@Time: 2024/1/17 5:40 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""

import os
import pickle
import numpy as np
import torch
import random
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import pandas as pd

def sliding_window(original_data, window_length, step):
	samples = []
	for i in range(0, len(original_data), step):
		if i+100 <= len(original_data):
			sample = np.array(original_data[i:i+window_length][:, 1:])
			samples.append(sample)
	return samples


def load_test_data(window_length, step, dir):
	# dataset append and split
	class_activity_dict = {
		'walking': 0,
		'running': 1,
		'sitting': 2,
		'standing': 3,
		'lying': 4,
		'jumping': 5,
		'climbingdown': 6,
		'climbingup': 7
	}
	placement_list = ['chest', 'forearm', 'head', 'shin', 'thigh', 'upperarm', 'waist']
	class_dict = {
		2: ['running', 'sitting', 'standing', 'lying', 'jumping', 'climbingdown', 'climbingup'],
		4: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping'],
		7: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping'],
		8: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping', 'climbingup'],
		9: ['walking', 'running', 'standing', 'lying', 'jumping', 'climbingdown'],
		14: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping']
	}

	data_x = []
	data_y = []
	for user_id in range(13, 16):
		if user_id in [2, 4, 7, 8, 9, 14]:
			class_set = class_dict[user_id]
		else:
			class_set = ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping', 'climbingdown', 'climbingup']
		for c in class_set:
			class_id = class_activity_dict[c]
			for device_id, place in enumerate(placement_list):
				read_path = os.path.join(dir, "{}/{}/{}.txt".format(user_id, c, place))
				print(read_path)
				if os.path.exists(read_path):
					temp_original_data = np.loadtxt(read_path)
					temp_sample = sliding_window(temp_original_data, window_length, step)

					num_sample = len(temp_sample)
					temp_label = [class_id for _ in range(num_sample)]
					print("The number of samples", num_sample)
					l = len(data_y)
					index_list = []
					for j in range(num_sample):
						index_list.append(l + j)
						data_x.append(temp_sample[j])
					data_y.extend(temp_label)

	data_y = np.array(data_y).astype(int)
	with open('../data/realworld/test_x.data', 'wb') as f:
		pickle.dump(data_x, f)
	with open('../data/realworld/test_y.data', 'wb') as f:
		pickle.dump(data_y, f)
	return data_x, data_y, len(data_y),

def device_allocation(index_list, num_users, concentration, seed):
	np.random.seed(seed)
	dict_users = {}

	n_max_sample = int(len(index_list) / num_users)
	idx_sample_to_user = [[] for _ in range(num_users)]
	np.random.shuffle(index_list)
	initial_dirichlet = np.random.dirichlet(np.repeat(concentration, num_users))
	dirichlet = np.array([p * (len(idx_client) < n_max_sample) for p, idx_client in zip(initial_dirichlet, idx_sample_to_user)])
	weight = dirichlet / np.sum(dirichlet)
	# np.random.shuffle(weight)
	n_sample_per_user = (np.cumsum(weight) * len(index_list)).astype(int)[:-1]
	idx_sample_to_user = [idx_client + idx_sample.tolist() for idx_client, idx_sample in zip(idx_sample_to_user, np.split(index_list, n_sample_per_user))]

	for u in range(num_users):
		dict_users[u+1] = idx_sample_to_user[u]

	return dict_users

def load_training_data(window_length, step, user_times, concentration, dir):
	# dataset append and split
	class_activity_dict = {
		'walking': 0,
		'running': 1,
		'sitting': 2,
		'standing': 3,
		'lying': 4,
		'jumping': 5,
		'climbingdown': 6,
		'climbingup': 7
	}
	placement_list = ['chest', 'forearm', 'head', 'shin', 'thigh', 'upperarm', 'waist']
	class_dict = {
	2: ['running', 'sitting', 'standing', 'lying', 'jumping', 'climbingdown', 'climbingup'],
	4: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping'],
	7: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping'],
	8: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping', 'climbingup'],
	9: ['walking', 'running', 'standing', 'lying', 'jumping', 'climbingdown'],
	14:['walking', 'running', 'sitting', 'standing', 'lying', 'jumping']
  }

	data_x = []
	data_y = []
	dict_users = {i: {j: [] for j in range(7)} for i in range(1, int(12*user_times+1))}
	seed_list = [i for i in range(100, 10000)]
	seed_index = 0
	for user_id in range(1, 13):
		if user_id in [2, 4, 7, 8, 9, 14]:
			class_set = class_dict[user_id]
		else:
			class_set = ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping', 'climbingdown', 'climbingup']
		for c in class_set:
			class_id = class_activity_dict[c]
			for device_id, place in enumerate(placement_list):
				read_path = os.path.join(dir, "{}/{}/{}.txt".format(user_id, c, place))
				print (read_path)
				if os.path.exists(read_path):
					temp_original_data = np.loadtxt(read_path)
					temp_sample = sliding_window(temp_original_data, window_length, step)

					num_sample = len(temp_sample)
					temp_label = [class_id for _ in range(num_sample)]
					print ("The number of samples", num_sample)
					l = len(data_y)
					index_list = []
					for j in range(num_sample):
						index_list.append(l+j)
						data_x.append(temp_sample[j])
					data_y.extend(temp_label)
					after_user_times_dict = device_allocation(index_list, user_times, concentration, seed_list[seed_index])
					seed_index += 1
					for i in range(1, user_times+1):
						dict_users[int(i+(user_id-1)*3)][device_id].extend(after_user_times_dict[i])

	data_y = np.array(data_y).astype(int)
	with open('../data/realworld/train_x_U{}.data'.format(user_times), 'wb') as f:
		pickle.dump(data_x, f)
	with open('../data/realworld/train_y_U{}.data'.format(user_times), 'wb') as f:
		pickle.dump(data_y, f)
	with open('../data/realworld/data_dict_U{}.data'.format(user_times), 'wb') as f:
		pickle.dump(dict_users, f)
	return data_x, data_y, dict_users

def plot_training_data_distribution(data_path, user=True):
	with open(os.path.join(data_path, 'data_dict_U3.data'), 'rb') as f:
		index_dict = pickle.load(f)
	with open(os.path.join(data_path, 'train_y_U3.data'), 'rb') as f:
		labels = pickle.load(f)

	if user:
		sample_num_dict = {i: [] for i in range(1, 37)}

		data_dict = {i: [] for i in range(1, 37)}
		for user_id in list(index_dict.keys()):
			user_data_dict = index_dict[user_id]
			for device_id in list(user_data_dict.keys()):
				data_dict[user_id].extend(user_data_dict[device_id])
	else:
		sample_num_dict = {i: [] for i in range(int(7 * 36))}

		data_dict = {i: [] for i in range(int(7 * 36))}
		for user_id in list(index_dict.keys()):
			user_data_dict = index_dict[user_id]
			for device_id in list(user_data_dict.keys()):
				data_dict[int(device_id+7*(user_id-1))].extend(user_data_dict[device_id])

	for id in list(sample_num_dict.keys()):
		sample_index_list = data_dict[id]
		label = labels[sample_index_list]
		for idx_class in range(8):
			sample_num_dict[id].append(len(np.where(label == idx_class)[0]))

	users = list(sample_num_dict.keys())
	num_categories = 8

	plt.figure(figsize=(18, 3))
	palette = plt.get_cmap('Paired')
	colors = [palette(i) for i in range(num_categories)]

	bar_width = 0.8
	bottom_values = np.zeros(len(users))

	for i in range(num_categories):
		category_data = [sample_num_dict[u][i] for u in users]
		plt.bar(users, category_data, width=bar_width, bottom=bottom_values, label=f'Category {i + 1}', color=colors[i])
		bottom_values += category_data

	if user:
		plt.xlabel('Users')
		plt.xlim([0.5, 36.5])
	else:
		plt.xlabel('Devices')
		plt.xlim([-0.5, 252.5])

	plt.ylabel('Sample Volume')
	# plt.legend()
	plt.show()


def realWorld_data_load(data_path, label_path, test_data_path, test_label_path, data_dict_path):
	with open(data_dict_path, 'rb') as f:
		data_dict = pickle.load(f)
	with open(data_path, 'rb') as f:
		train_data = pickle.load(f)
	with open(label_path, 'rb') as f:
		train_label = pickle.load(f)

	with open(test_data_path, 'rb') as f:
		test_data = pickle.load(f)
	with open(test_label_path, 'rb') as f:
		test_label = pickle.load(f)

	data_sample_num = 0
	data_label = []
	for i in range(len(train_data)):
		data_sample_num += 1
		data_label.append((train_data[i], train_label[i]))
	train_dataset = np.array(data_label)
	print(">>>>>>>RealWorld training dataset has {} samples".format(data_sample_num))
	data_label = []
	for i in range(len(test_data)):
		data_sample_num += 1
		data_label.append((test_data[i], test_label[i]))
	eval_dataset = np.array(data_label)
	data_label = []
	print (">>>>>>>RealWorld dataset has {} samples".format(data_sample_num))


	device_dict = {i: [] for i in range(int(7 * 36))}
	for user_id in list(data_dict.keys()):
		user_data_dict = data_dict[user_id]
		for device_id in list(user_data_dict.keys()):
			device_dict[int(device_id + 7 * (user_id - 1))].extend(user_data_dict[device_id])

	user_dict = {i: [] for i in range(36)}
	for user_id in list(data_dict.keys()):
		user_data_dict = data_dict[user_id]
		for device_id in list(user_data_dict.keys()):
			user_dict[user_id-1].extend(user_data_dict[device_id])

	return train_dataset, eval_dataset, device_dict, user_dict



# plot original data distribution
def load_original_data(window_length, step, dir):
	# dataset append and split
	class_activity_dict = {
		'walking': 0,
		'running': 1,
		'sitting': 2,
		'standing': 3,
		'lying': 4,
		'jumping': 5,
		'climbingdown': 6,
		'climbingup': 7
	}
	placement_list = ['chest', 'forearm', 'head', 'shin', 'thigh', 'upperarm', 'waist']
	class_dict = {
	2: ['running', 'sitting', 'standing', 'lying', 'jumping', 'climbingdown', 'climbingup'],
	4: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping'],
	7: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping'],
	8: ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping', 'climbingup'],
	9: ['walking', 'running', 'standing', 'lying', 'jumping', 'climbingdown'],
	14:['walking', 'running', 'sitting', 'standing', 'lying', 'jumping']
  }

	data_x = []
	data_y = []
	dict_users = {i: [] for i in range(1, 16)}
	dict_devices = {i: [] for i in range(int(15*7))}
	for user_id in range(1, 16):
		if user_id in [2, 4, 7, 8, 9, 14]:
			class_set = class_dict[user_id]
		else:
			class_set = ['walking', 'running', 'sitting', 'standing', 'lying', 'jumping', 'climbingdown', 'climbingup']
		user_index_list = []
		for device_id, place in enumerate(placement_list):
			device_index_list = []
			for c in class_set:
				class_id = class_activity_dict[c]
				read_path = os.path.join(dir, "{}/{}/{}.txt".format(user_id, c, place))
				print (read_path)

				if os.path.exists(read_path):
					temp_original_data = np.loadtxt(read_path)
					temp_sample = sliding_window(temp_original_data, window_length, step)
					num_sample = len(temp_sample)
					print("The number of samples", num_sample)

					temp_label = [class_id for _ in range(num_sample)]
					l = len(data_y)
					for j in range(num_sample):
						device_index_list.append(l+j)
						data_x.append(temp_sample[j])
					data_y.extend(temp_label)
			user_index_list.extend(device_index_list)
			dict_devices[int(device_id+(user_id-1)*7)] = device_index_list
		dict_users[user_id] = user_index_list

	data_y = np.array(data_y).astype(int)
	# with open('../data/realworld/original_x.data', 'wb') as f:
	# 	pickle.dump(data_x, f)
	# with open('../data/realworld/original_y.data', 'wb') as f:
	# 	pickle.dump(data_y, f)
	# with open('../data/realworld/original_user_dict.data', 'wb') as f:
	# 	pickle.dump(dict_users, f)
	# with open('../data/realworld/original_device_dict.data', 'wb') as f:
	# 	pickle.dump(dict_devices, f)

	return data_x, data_y, dict_users, dict_devices

def plot_original_data_distribution(data_path, user=True):
	if user:
		with open(os.path.join(data_path, 'original_user_dict.data'), 'rb') as f:
			data_dict = pickle.load(f)
		sample_num_dict = {i: [] for i in range(1, 16)}
	else:
		with open(os.path.join(data_path, 'original_device_dict.data'), 'rb') as f:
			data_dict = pickle.load(f)
		sample_num_dict = {i: [] for i in range(int(7 * 15))}

	with open(os.path.join(data_path, 'original_y.data'), 'rb') as f:
		labels = pickle.load(f)

	for id in list(sample_num_dict.keys()):
		sample_index_list = data_dict[id]
		label = labels[sample_index_list]
		for idx_class in range(8):
			sample_num_dict[id].append(len(np.where(label == idx_class)[0]))

	users = list(sample_num_dict.keys())
	num_categories = 8

	plt.figure(figsize=(18, 3))
	palette = plt.get_cmap('Paired')
	colors = [palette(i) for i in range(num_categories)]

	bar_width = 0.8
	bottom_values = np.zeros(len(users))

	for i in range(num_categories):
		category_data = [sample_num_dict[u][i] for u in users]
		plt.bar(users, category_data, width=bar_width, bottom=bottom_values, label=f'Category {i + 1}', color=colors[i])
		bottom_values += category_data

	if user:
		plt.xlabel('Users')
		plt.xlim([0.5, 15.5])
	else:
		plt.xlabel('Devices')
		plt.xlim([-0.5, 104.5])

	plt.ylabel('Sample Volume')
	# plt.legend()
	plt.show()









if __name__ == '__main__':
	# _, _, _ = load_training_data(100, 100, 3, 0.5, '../data/realworld/')
	_, _, _ = load_test_data(100, 100, '../data/realworld/')
	# plot_original_data_distribution('../data/realworld/', user=True)
	# _, _, _, _ = load_original_data(100, 100, '../data/realworld/')
	# plot_training_data_distribution('../data/realworld/', user=False)




