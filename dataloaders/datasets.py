# -*- coding: utf-8 -*-
"""
@Time: 2023/4/24 7:34 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""

import os
import sys
import torch
import pickle
import numpy as np
from torchvision import datasets, transforms
from .utils_data import get_data_transform
from .cifar import dirichlet_distribution_fashion, cifar10_devices_allocation, cifar_iid
from .femnist import FEMNIST, femnist_devices_allocation
from .shakespeare import ShakeSpeare, shakespeare_devices_allocation
from .HARBox import HARBox, HARBox_devices_allocation
from .google_speech import dirichlet_distribution_speech, speech_devices_allocation
from .RealWorld import realWorld_data_load

def get_dataset(conf, dir, name):
	if name == 'cifar10':
		train_transform, test_transform = get_data_transform(name)
		train_dataset = datasets.CIFAR10(dir, train=True, download=True, transform=train_transform)
		eval_dataset = datasets.CIFAR10(dir, train=False, transform=test_transform)
		# print(np.mean([sys.getsizeof(train_dataset.data[i]) for i in range(100)]) * 8) # bits
		if conf['distribution'] == "dir":
			dict_users = dirichlet_distribution_fashion(dataset=train_dataset, n_class=conf['n_class'], num_users=conf['no_users'], concentration=conf['concentration_user'])
			device_id_for_each_user, dict_clients = cifar10_devices_allocation(dataset=train_dataset, user_dict=dict_users, num_devices=conf['no_models'], concentration=conf['concentration_device'])
		elif conf['distribution'] == 'iid':
			dict_clients = cifar_iid(dataset=train_dataset, num_users=conf['no_models'])

	elif name == 'femnist':
		train_transform, test_transform = get_data_transform(name)
		train_dataset = FEMNIST(conf, dir, train=True, transform=train_transform)
		eval_dataset = FEMNIST(conf, dir, train=False, transform=test_transform)
		print(len(train_dataset.data))
		# dict_users = train_dataset.get_client_dic()
		# print(np.mean([sys.getsizeof(train_dataset.data[i]) for i in range(100)]) * 8) # bits
		if conf['distribution'] == "realistic":
			device_id_for_each_user = femnist_devices_allocation(user_num=conf['no_users'], num_devices=conf['no_models'])
			# device_id_for_each_user, dict_clients = femnist_devices_allocation(dataset=train_dataset,
			#                                                                        user_dict=dict_users,
			#                                                                        num_devices=conf['no_models'],
			#                                                                        concentration=conf['concentration_device'])
			dict_clients = dict_users = train_dataset.get_client_dic()
			print (len(dict_clients))

	elif name == 'shakespeare':
		train_dataset = ShakeSpeare(conf, dir, sub=True, train=True)
		eval_dataset = ShakeSpeare(conf, dir, sub=True, train=False)
		dict_users = train_dataset.get_client_dic()
		print (len(train_dataset.data))
		# print(np.mean([sys.getsizeof(train_dataset.data[i]) for i in range(100)]) * 8) # bits
		if conf['distribution'] == 'realistic':
			device_id_for_each_user, dict_clients = shakespeare_devices_allocation(dataset=train_dataset,
			                                                                       user_dict=dict_users,
			                                                                       num_devices=conf['no_models'],
			                                                                       concentration=conf[
				                                                                       'concentration_device'])

	elif name == 'speech':
		label_file_path = "./data/speech/train_target.pt"
		data_file_path = "./data/speech/train_data.pt"
		test_label_file_path = "./data/speech/test_target.pt"
		test_data_file_path = "./data/speech/test_data.pt"

		# load train dataset...
		train_data = torch.load(data_file_path).numpy()
		print(np.mean([sys.getsizeof(train_data[i]) for i in range(100)]) * 8)
		train_target = torch.load(label_file_path).numpy()
		data_label = []
		for i in range(len(train_data)):
			data_label.append((train_data[i], train_target[i]))
		if conf['no_users'] == 20:
			sample_index_test = np.random.choice(len(data_label), 4032, replace=False).tolist()
			train_target = train_target[sample_index_test]
			train_dataset = np.array(data_label)[sample_index_test]
		else:
			train_dataset = np.array(data_label)

		# load evaluation dataset...
		test_data = torch.load(test_data_file_path).numpy()

		test_target = torch.load(test_label_file_path).numpy()
		data_label = []
		for i in range(len(test_data)):
			data_label.append((test_data[i], test_target[i]))
		eval_dataset = np.array(data_label)
		data_label = []

		print ("The length of train data", len(train_target))
		print ("The length of test data", len(test_target))
		if conf['distribution'] == "dir":
			dict_users = dirichlet_distribution_speech(label=train_target, n_class=conf['n_class'], num_users=conf['no_users'], concentration=conf['concentration_user'])
			device_id_for_each_user, dict_clients = speech_devices_allocation(label=train_target, user_dict=dict_users, num_devices=conf['no_models'], concentration=conf['concentration_device'])

	elif name == 'har':
		train_dataset = HARBox(conf, dir, train_client_num=100, test_client_num=20, window_length=100, step=20, train=True)
		eval_dataset = HARBox(conf, dir, train_client_num=100, test_client_num=20, window_length=100, step=20, train=False)
		dict_users = train_dataset.get_client_dic()
		print (len(train_dataset.data))
		# print(train_dataset.data[0].shape) # 100*9
		# for i in range(len(dict_users)):
		# 	print (len(dict_users[i]))
		# print(np.mean([sys.getsizeof(train_dataset.data[i].astype(np.float16)) for i in range(100)]) * 8) # bits
		if conf['distribution'] == "realistic":
			device_id_for_each_user, dict_clients = HARBox_devices_allocation(dataset=train_dataset,
			                                                                  user_dict=dict_users,
			                                                                  num_devices=conf['no_models'],
			                                                                  concentration=conf['concentration_device'])
	elif name == 'realworld':
		label_file_path = "./data/realworld/train_y_U3.data"
		data_file_path = "./data/realworld/train_x_U3.data"
		test_label_file_path = "./data/realworld/test_y.data"
		test_data_file_path = "./data/realworld/test_x.data"

		data_dict_path = "./data/realworld/data_dict_U3.data"

		train_dataset, eval_dataset, dict_clients, dict_users = \
			realWorld_data_load(data_file_path, label_file_path, test_data_file_path, test_label_file_path, data_dict_path)
		print(np.mean([sys.getsizeof(train_dataset[i]) for i in range(100)]) * 8)  # bits
		device_id_for_each_user = np.cumsum([7 for _ in range(conf['no_users'])])


	return dict_users, dict_clients, device_id_for_each_user, train_dataset, eval_dataset