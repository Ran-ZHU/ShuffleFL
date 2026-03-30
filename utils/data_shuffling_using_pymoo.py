# -*- coding: utf-8 -*-
"""
@Time: 2023/6/28 9:45 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""

import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter
from .Initialization import calculate_JS_div


def data_shuffling(conf, train_dataset, dict_clients, client_system_profile, device_id_for_each_user):
	labels = np.array(train_dataset.targets)
	matrixs_for_each_user = {i: [] for i in range(len(device_id_for_each_user))}
	# tuple_for_each_user = {i: [] for i in range(len(device_id_for_each_user))}
	system_profile_for_each_user = {i: [] for i in range(len(device_id_for_each_user))}
	client_dict_for_each_user = {i: [] for i in range(len(device_id_for_each_user))}
	for user in range(len(device_id_for_each_user)):
		if user == 0:
			devices_id = np.arange(0, device_id_for_each_user[user])
		else:
			devices_id = np.arange(device_id_for_each_user[user-1], device_id_for_each_user[user])

		for id in devices_id:
			device_dict = {j: [] for j in range(conf['n_class'])}
			sample_index = dict_clients[id]
			label = labels[sample_index].tolist()
			for idx, l in enumerate(label):
				device_dict[l].append(sample_index[idx])
			client_dict_for_each_user[user].append(device_dict)

			system_profile_for_each_user[user].append(client_system_profile[id+1])
			# tuple_for_each_user[user].append(tuple(label.count(i) for i in range(conf['n_class'])))
			matrix = np.array([[label.count(row) if col == row else 0 for col in range(conf['n_class'])] for row in range(conf['n_class'])])
			matrixs_for_each_user[user].append(matrix)

	return matrixs_for_each_user, system_profile_for_each_user, client_dict_for_each_user

def compute_js_divergence(distribution_list):
	js_list = []
	for distribution in distribution_list:
		class_freq = []
		for j in range(len(distribution)):
			class_freq.append(distribution[j][j])
		class_freq = np.array(class_freq)
		class_freq_compare = np.ones(len(distribution)) * np.sum(class_freq) / len(distribution)
		js_list.append(calculate_JS_div(class_freq, class_freq_compare))

	return np.array(js_list)

def multilogic_create(x_params, sys_profile, known_params):
	"""
	:param x_params: Data transfer in a list after transfer matrix [n_class x n_device]
	:param sys_profile: computing ability [ms/sample] and communication ability [kbps]
	:param known_params: [batch_size, local_epochs, size of each data sample (bit)]
	:return:
	"""

	n_class = x_params[0].shape[0]
	n_device = x_params[0].shape[1]

	# get communication time
	# num_samples_comm = sending + receiving
	sys_time_comm = []
	for i in range(n_device):
		tmp_data = x_params[i]

		# the upload time of sending samples
		num_samples_send = np.sum(np.delete(tmp_data, i, axis=1))
		send_time_up = known_params[2] * num_samples_send / 1000 / sys_profile[i]['communication']  # unit: second

		# the download time of sending samples and, the time of receiving samples including upload and download
		send_time_down = 0
		receive_time_up = 0
		num_samples_receive = 0
		for j in range(n_device):
			tmp_data_1 = x_params[j]
			if j != i:
				send_sample = np.sum(tmp_data[:, j])
				send_time_down += known_params[2] * send_sample / 1000 / sys_profile[j]['communication'] # unit: second

				receive_sample = np.sum(tmp_data_1[:, i])
				receive_time_up += known_params[2] * receive_sample / 1000 / sys_profile[j]['communication']  # device transfers data to gateway
				num_samples_receive += receive_sample
		receive_time_down = known_params[2] * num_samples_receive / 1000 / sys_profile[i]['communication']  # device receives data from gateway
		send_time = send_time_up + send_time_down
		receive_time = receive_time_up + receive_time_down
		sys_time_comm.append(send_time+receive_time)

	# get new data distribution, on-device training time, JS divergence
	new_distribution_list = []; sys_time_comp = []
	new_data_distribution_for_all_devices = np.sum(x_params, axis=0)
	for m in range(n_device):
		new_distribution = np.zeros((n_class, n_class))
		for row in range(n_class):
			for column in range(n_class):
				if row == column:
					new_distribution[row][column] = new_data_distribution_for_all_devices[row, m]
		new_distribution_list.append(new_distribution)
		sys_time_comp.append(3 * (sys_profile[m]['computation'] / 1000) * known_params[0] * known_params[1] * int(
			np.sum(new_distribution) / known_params[0]))
	js_list = compute_js_divergence(new_distribution_list)

	sys_time_comm = np.array(sys_time_comm)
	sys_time_comp = np.array(sys_time_comp)

	return new_distribution_list, js_list, sys_time_comm, sys_time_comp

def objective_func(variables, data_distribution_list, sys_profile, known_params):
	"""
	:param variables: Transfer matrix, each element is a probability
	:param data_distribution_list: Data distribution for each device from one user
	:param sys_profile: System capacity in a list for each device from one user
	:param known_params: [batch_size, local_epochs, size of each data sample (bit)]
	:return:
	"""
	x_list = variables # transfer matrix
	x_params_list = []
	for i in range(len(x_list)):
		x_params = np.dot(data_distribution_list[i], x_list[i])
		x_params_list.append(x_params)

	new_distribution_list, js_list, sys_time_comm, sys_time_comp = multilogic_create(x_params_list, sys_profile, known_params)
	sys_time = sys_time_comm + sys_time_comp

	return np.max(sys_time), np.max(js_list)

def constraint_row_sum(variables):

	# Calculate the row sums for each matrix and ensure they sum to 1
	row_sums = []
	for x in variables:
		row_sum = np.sum(x, axis=1)
		row_sums.extend(row_sum - 1)
	return row_sums


class DistributionOptimization(Problem):
	def __init__(self, n_var, x, data_distribution_list, sys_profile, known_params):
		super().__init__(n_var=n_var, n_obj=2, n_constr=1, xl=0, xu=1)
		self.data_distribution_list = data_distribution_list
		self.sys_profile = sys_profile
		self.known_params = known_params
		# self.device_num = len(self.data_distribution_list)
		# self.class_num = self.data_distribution_list[0].shape[1]
		self.x = x

	def _evaluate(self, x, out, *args, **kwargs):
		if self.x is not None:
			# 使用外部传入的x变量作为初始变量
			x = self.x
		time_obj, js_obj = objective_func(x, self.data_distribution_list, self.sys_profile, self.known_params)
		out["F"] = np.array([[time_obj, js_obj]])
		# out["H"] = constraint_row_sum(x)



