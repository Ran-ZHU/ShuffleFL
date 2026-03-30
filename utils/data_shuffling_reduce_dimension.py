# -*- coding: utf-8 -*-
"""
@Time: 2023/6/28 9:45 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import time
import pickle
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from .Initialization import calculate_JS_div, calculate_JS_div_with_data_volume, generate_matrices, normalize_rows_to_one


ALL_LETTERS = "\n !\"&'(),-.0123456789:;>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz}"
NUM_LETTERS = len(ALL_LETTERS)
SUB_ALL_LETTERS = " !\"&'(),-.123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz"
SUB_NUM_LETTERS = len(SUB_ALL_LETTERS) # 76

def letter_to_vec(letter, sub=True):
	'''returns one-hot representation of given letter
	'''
	if sub:
		index = SUB_ALL_LETTERS.find(letter)
	else:
		index = ALL_LETTERS.find(letter)
	return index

def data_preprocess_wo_shuffle(conf, train_dataset, dict_clients, candidates_user, device_id_for_each_user):
	if conf["type"] == "speech":
		labels = np.array([sample[1] for sample in train_dataset])
	else:
		labels = np.array(train_dataset.targets)
	if conf['type'] == "shakespeare":
		idx_labels = [letter_to_vec(i) for i in labels]
		labels = np.array(idx_labels)
		idx_labels = []
	matrixs_for_each_user = {i: [] for i in candidates_user}
	for user in candidates_user:
		if user == 0:
			devices_id = np.arange(0, device_id_for_each_user[user])
		else:
			devices_id = np.arange(device_id_for_each_user[user-1], device_id_for_each_user[user])

		for id in devices_id:
			sample_index = dict_clients[id]
			if conf['type'] == "speech" or conf['type'] == "shakespeare":
				sample_index = sample_index.astype(int)
			label = [labels[s].astype(int) for s in sample_index]
			matrix = np.array([[label.count(row) if col == row else 0 for col in range(conf['n_class'])] for row in range(conf['n_class'])])
			matrixs_for_each_user[user].append(matrix)

	return matrixs_for_each_user

def data_preprocess(conf, train_dataset, dict_clients, candidates_user, gateway_profile_for_each_user, device_id_for_each_user):
	if conf["type"] == "speech":
		labels = np.array([sample[1] for sample in train_dataset])
	else:
		labels = np.array(train_dataset.targets)

	if conf['type'] == "shakespeare":
		idx_labels = [letter_to_vec(i) for i in labels]
		labels = np.array(idx_labels)
		idx_labels = []
	matrixs_for_each_user = {i: [] for i in candidates_user}
	after_kmeans_matrixs_for_each_user = {i: [] for i in candidates_user}
	kmeans_dict = {i: [] for i in candidates_user}
	for user in candidates_user:
		if user == 0:
			devices_id = np.arange(0, device_id_for_each_user[user])
		else:
			devices_id = np.arange(device_id_for_each_user[user-1], device_id_for_each_user[user])

		gateway_profile = gateway_profile_for_each_user[user]
		kmeans_file = './data/{}/kmeans/{}_kmeans_{}.data'.format(conf['type'], conf['type'], gateway_profile)
		with open(kmeans_file, 'rb') as fin:
			kmeans = pickle.load(fin)
		kmeans_dict[user] = kmeans
		for id in devices_id:
			sample_index = dict_clients[id]
			if conf['type'] == "speech" or conf['type'] == "shakespeare":
				sample_index = sample_index.astype(int)
			label = [labels[s].astype(int) for s in sample_index]
			matrix = np.array([[label.count(row) if col == row else 0 for col in range(conf['n_class'])] for row in range(conf['n_class'])])
			matrixs_for_each_user[user].append(matrix)
			label_to_num = np.array([label.count(row) for row in range(conf['n_class'])])
			new_label_to_num = []
			for new_l in range(gateway_profile):
				indices = [index for index, value in enumerate(kmeans) if value == new_l]
				new_label_to_num.append(np.sum(label_to_num[indices]))
			matrix_after_kmeans = np.array([[new_label_to_num[row] if col == row else 0 for col in range(gateway_profile)] for row in range(gateway_profile)])
			after_kmeans_matrixs_for_each_user[user].append(matrix_after_kmeans)

	return matrixs_for_each_user, after_kmeans_matrixs_for_each_user, kmeans_dict

def compute_js_divergence(distribution_list):
	js_list = []
	data_volume = []
	for distribution in distribution_list:
		data_volume.append(np.sum(distribution))

	for idx, distribution in enumerate(distribution_list):
		class_freq = []
		for j in range(len(distribution)):
			class_freq.append(distribution[j][j])
		class_freq = np.array(class_freq)
		class_freq_compare = np.ones(len(distribution)) * np.sum(class_freq) / len(distribution)
		js_list.append(calculate_JS_div(class_freq, class_freq_compare))
		# js_list.append(calculate_JS_div_with_data_volume(class_freq, class_freq_compare, data_volume, idx))

	return np.array(js_list)

def multilogic_create(x_params_list, sys_profile_list, known_params):
	"""
	:param x_params_list: Data transfer in a list after transfer matrix [n_class x n_device]
	:param sys_profile_list: computing ability [ms/sample] and communication ability [kbps]
	:param known_params: [batch_size, local_epochs, size of each data sample (bit)]
	:return:
	"""

	n_class = x_params_list[0].shape[0]
	n_device = x_params_list[0].shape[1]

	# get communication time
	# num_samples_comm = sending + receiving
	sys_time_comm = []
	for i in range(n_device):
		tmp_data = x_params_list[i]
		# the upload time of sending samples
		num_samples_send = np.sum(np.delete(tmp_data, i, axis=1))
		send_time_up = known_params[2] * num_samples_send / 1000 / sys_profile_list[i]['communication']  # unit: second

		# the download time of sending samples and, the time of receiving samples including upload and download
		send_time_down = 0
		receive_time_up = 0
		num_samples_receive = 0
		for j in range(n_device):
			tmp_data_1 = x_params_list[j]
			if j != i:
				send_sample = np.sum(tmp_data[:, j])
				send_time_down += known_params[2] * send_sample / 1000 / sys_profile_list[j]['communication'] # unit: second

				receive_sample = np.sum(tmp_data_1[:, i])
				receive_time_up += known_params[2] * receive_sample / 1000 / sys_profile_list[j]['communication']  # device transfers data to gateway
				num_samples_receive += receive_sample
		receive_time_down = known_params[2] * num_samples_receive / 1000 / sys_profile_list[i]['communication']  # device receives data from gateway
		send_time = send_time_up + send_time_down
		receive_time = receive_time_up + receive_time_down
		sys_time_comm.append((send_time+receive_time)/2)

	# get new data distribution, on-device training time, JS divergence
	new_distribution_list = []; sys_time_comp = []
	new_data_distribution_for_all_devices = np.sum(x_params_list, axis=0)
	for m in range(n_device):
		new_distribution = np.zeros((n_class, n_class)).astype(int)
		for row in range(n_class):
			new_distribution[row][row] = new_data_distribution_for_all_devices[row, m].astype(int)
		new_distribution_list.append(new_distribution)
		sys_time_comp.append(3 * (sys_profile_list[m]['computation'] / 1000) * known_params[0] * known_params[1] * int(
			np.sum(new_distribution) / known_params[0]))
	js_list = compute_js_divergence(new_distribution_list)

	sys_time_comm = np.array(sys_time_comm)
	sys_time_comp = np.array(sys_time_comp)

	return js_list, sys_time_comm, sys_time_comp

# optimization objestive
def objective_func(flat_variables, data_distribution_list, sys_profile_list, known_params, balance_weight, rate_balance_weight):
	"""
	:param variables: Transfer matrix, each element is a probability
	:param data_distribution_list: Data distribution for each device from one user
	:param sys_profile_list: System capacity in a list for each device from one user
	:param known_params: [batch_size, local_epochs, size of each data sample (bit)]
	:param balance_weight: balance between time cost and js divergence
	:param rate_balance_weight: ratio from sever for balance weight
	:return:
	"""
	# Reshape the flat variables back to their original shapes
	variables = np.array(flat_variables).reshape(len(data_distribution_list), -1, len(data_distribution_list))
	x_params_list = [np.dot(data_distribution_list[i], variables[i]) for i in range(len(variables))]
	js_list, sys_time_comm, sys_time_comp = multilogic_create(x_params_list, sys_profile_list, known_params)
	sys_time = sys_time_comm + sys_time_comp
	# print (np.std(sys_time), np.max(sys_time))
	# print (sys_time_comm, sys_time_comp)
	# balance_weight * np.std(sys_time) +
	# print (np.mean([np.log(i) for i in sys_time]), np.max(js_list))
	return 10*np.std(sys_time) + np.max(sys_time) + (balance_weight * rate_balance_weight) * np.max(js_list)

# constraints
def constraint_row_sum(flat_variables, device_num, class_num):
	# Reshape the flat variables back to their original shapes
	variables = flat_variables.reshape((device_num, class_num, device_num))

	# Calculate the row sums for each matrix and ensure they sum to 1
	row_sums = []
	for x in variables:
		row_sum = np.sum(x, axis=1)
		row_sums.extend(row_sum - 1.)
	return row_sums

def constraint_matrix_elements(flat_variables):
	return flat_variables
def constraint_system_efficiency(flat_variables, data_distribution_list, sys_profile, known_params):
	device_num = len(data_distribution_list)
	class_num = data_distribution_list[0].shape[0]
	result_x = flat_variables.reshape((device_num, class_num, device_num))

	# without data shuffling
	# on-device training time, JS divergence
	sys_time_comp_wo_shuffling = []
	for i in range(device_num):
		sys_time_comp_wo_shuffling.append(3 * (sys_profile[i]['computation'] / 1000) * known_params[0] * known_params[1] * int(
			np.sum(data_distribution_list[i]) / known_params[0]))
	js_list_wo_shuffling = compute_js_divergence(data_distribution_list)

	sys_time_comp_wo_shuffling = np.array(sys_time_comp_wo_shuffling)

	# get communication time
	# num_samples_comm = sending + receiving
	sys_time_comm = []
	transfer_sample_list = []
	for i in range(device_num):
		tmp_data = matrix_multiply_round(data_distribution_list[i], result_x[i])
		transfer_sample_list.append(tmp_data)

		# the upload time of sending samples
		num_samples_send = np.sum(np.delete(tmp_data, i, axis=1))
		send_time_up = known_params[2] * num_samples_send / 1000 / sys_profile[i]['communication']  # unit: second

		# the download time of sending samples and, the time of receiving samples including upload and download
		send_time_down = 0
		receive_time_up = 0
		num_samples_receive = 0
		for j in range(device_num):
			tmp_data_1 = matrix_multiply_round(data_distribution_list[j], result_x[j])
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
	# print (transfer_sample_list)
	new_data_distribution_for_all_devices = np.sum(transfer_sample_list, axis=0)
	for m in range(device_num):
		new_distribution = np.zeros((class_num, class_num)).astype(int)
		for row in range(class_num):
			for column in range(class_num):
				if row == column:
					new_distribution[row][column] = new_data_distribution_for_all_devices[row, m].astype(int)
		new_distribution_list.append(new_distribution)
		sys_time_comp.append(3 * (sys_profile[m]['computation'] / 1000) * known_params[0] * known_params[1] * int(
			np.sum(new_distribution).astype(float) / known_params[0]))
	js_list = compute_js_divergence(new_distribution_list)

	sys_time_comm = np.array(sys_time_comm)
	sys_time_comp = np.array(sys_time_comp)
	sys_time = sys_time_comm + sys_time_comp

	return np.max(sys_time_comp_wo_shuffling) + np.max(sys_time)

# Put all parts together
def perform_optimization(x0, data_distribution_list, sys_profile_list, known_params, balance_weight, rate_balance_weight):
	"""
	:param x0: Initial guess for transfer matrix
	:param data_distribution_list: Data distribution for each device from one user
	:param sys_profile_list: System capacity in a list for each device from one user
	:param known_params: [batch_size, local_epochs, size of each data sample (bit)]
	:param balance_weight: balance between time cost and js divergence
	:param rate_balance_weight: ratio from sever for balance weight
	:return:
	"""
	n_device = np.array(x0).shape[0]
	n_class = np.array(x0).shape[1]
	n_var = n_device * n_class * n_device
	bounds = [(0, 1)] * n_var
	# Define optimization problem
	def problem_to_minimize(variables):
		return objective_func(variables, data_distribution_list, sys_profile_list, known_params, balance_weight, rate_balance_weight)

	# Define constraint
	# constraint = [{'type': 'eq', 'fun': lambda variables: constraint_row_sum(variables, n_device, n_class)},
	# {'type': 'ineq', 'fun': lambda variables: constraint_matrix_elements(variables)}]

	constraint = [{'type': 'eq', 'fun': lambda variables: constraint_row_sum(variables, n_device, n_class)},
	              {'type': 'ineq', 'fun': lambda variables: constraint_matrix_elements(variables)},]
	             # {'type': 'ineq', 'fun': lambda variables: constraint_system_efficiency(variables, data_distribution_list, sys_profile_list, known_params)}]
	options = {'maxiter': 50}
	# Use SLSQP optimization algorithm to solve the problem
	result = minimize(problem_to_minimize, x0=x0, method='SLSQP', constraints=constraint, bounds=bounds, options=options)
	# result = minimize(problem_to_minimize, x0=x0, method='SLSQP', constraints=constraint)

	# Return the optimal solution and the minimized objective function value
	return result.x, result.fun

def matrix_multiply_round(A, B):
	# Step 1: Matrix multiplication
	C = np.dot(A, B)

	# Step 2: Rounding the elements of C to integers
	C = np.round(C).astype(int)

	# Step 3: Adjusting rows to satisfy the sum condition
	for i in range(A.shape[0]):
		sum_A = A[i].sum()
		sum_C = C[i].sum()
		diff = sum_A - sum_C

		if diff > 0:
			# Adjust elements to match the row sum
			for j in range(C.shape[1]):
				if C[i, j] + diff >= 0:
					C[i, j] += diff
					break
		elif diff < 0:
			# Special handling for negative diff: distribute evenly among elements
			max_num = np.max(C[i, :])
			index = np.argmax(C[i, :])
			for j in range(C.shape[1]):
				if C[i, j] > max_num:
					max_num = C[i, j]
					index = j
			C[i, index] += diff
	return C

def system_efficiency(result_x, data_distribution_list, sys_profile_list, known_params):
	"""
	:param result_x: A list of transfer matrix [n_device, n_class, n_device]
	:param data_distribution_list: A list of original data distribution
	:param sys_profile_list: computing ability [ms/sample] and communication ability [kbps]
	:param known_params: [batch_size, local_epochs, size of each data sample (bit)]
	:return:
	"""
	result_x = np.where(result_x < 0, 0, result_x)
	n_class = result_x[0].shape[0]
	n_device = len(result_x)

	# get communication time
	# num_samples_comm = sending + receiving
	sys_time_comm = []
	transfer_sample_list = []
	for i in range(n_device):
		tmp_data = matrix_multiply_round(data_distribution_list[i], result_x[i])
		transfer_sample_list.append(tmp_data)

		# the upload time of sending samples
		num_samples_send = np.sum(np.delete(tmp_data, i, axis=1))
		send_time_up = known_params[2] * num_samples_send / 1000 / sys_profile_list[i]['communication']  # unit: second

		# the download time of sending samples and, the time of receiving samples including upload and download
		send_time_down = 0
		receive_time_up = 0
		num_samples_receive = 0
		for j in range(n_device):
			tmp_data_1 = matrix_multiply_round(data_distribution_list[j], result_x[j])
			if j != i:
				send_sample = np.sum(tmp_data[:, j])
				send_time_down += known_params[2] * send_sample / 1000 / sys_profile_list[j]['communication'] # unit: second

				receive_sample = np.sum(tmp_data_1[:, i])
				receive_time_up += known_params[2] * receive_sample / 1000 / sys_profile_list[j]['communication']  # device transfers data to gateway
				num_samples_receive += receive_sample
		receive_time_down = known_params[2] * num_samples_receive / 1000 / sys_profile_list[i]['communication']  # device receives data from gateway
		send_time = send_time_up + send_time_down
		receive_time = receive_time_up + receive_time_down
		sys_time_comm.append((send_time+receive_time)/2)

	# get new data distribution, on-device training time, JS divergence
	new_distribution_list = []; sys_time_comp = []
	# print (transfer_sample_list)
	new_data_distribution_for_all_devices = np.sum(transfer_sample_list, axis=0)
	for m in range(n_device):
		new_distribution = np.zeros((n_class, n_class)).astype(int)
		for row in range(n_class):
			new_distribution[row][row] = new_data_distribution_for_all_devices[row, m].astype(int)
		new_distribution_list.append(new_distribution)
		sys_time_comp.append(3 * (sys_profile_list[m]['computation'] / 1000) * known_params[0] * known_params[1] * int(
			np.sum(new_distribution) / known_params[0]))
	js_list_kmeans = compute_js_divergence(new_distribution_list)

	sys_time_comm = np.array(sys_time_comm)
	sys_time_comp = np.array(sys_time_comp)

	return new_distribution_list, transfer_sample_list, js_list_kmeans, sys_time_comm, sys_time_comp

def split_list(lst, sizes):
	if sum(sizes) != len(lst):
		raise ValueError("Sum of sizes must be equal to the length of the list.")

	result = []
	start = 0
	for size in sizes:
		end = start + size
		result.append(lst[start:end])
		start = end

	return result

def divide_number(number, ratios):
	total_ratio = sum(ratios)
	result = [int(number * ratio / total_ratio) for ratio in ratios]
	remaining = number - sum(result)
	for i in range(remaining):
		result[i] += 1
	return result

def to_high_dimension(transfer_sample_list, kmeans, all_class_matrix_list):
	new_transfer_sample_list = []
	for d in range(len(transfer_sample_list)):
		transfer_sample_matrix = transfer_sample_list[d]
		all_class_matrix = all_class_matrix_list[d]
		new_tranfer_sample = np.zeros((all_class_matrix.shape[0], transfer_sample_matrix.shape[1])).astype(int)

		assert transfer_sample_matrix.shape[0] == len(set(kmeans))
		for new_l in set(kmeans):
			ratios_device = transfer_sample_matrix[new_l, :]
			indices = [index for index, value in enumerate(kmeans) if value == new_l]
			for i in indices:
				if all_class_matrix[i][i] != 0:
					new_tranfer_sample[i, :] = divide_number(all_class_matrix[i][i], ratios_device)
				else:
					new_tranfer_sample[i, :] = [0 for i in range(len(transfer_sample_list))]
		new_transfer_sample_list.append(new_tranfer_sample)

	new_distribution_list = []
	new_data_distribution_for_all_devices = np.sum(new_transfer_sample_list, axis=0)
	for m in range(len(transfer_sample_list)):
		new_distribution = np.zeros((len(kmeans), len(kmeans))).astype(int)
		for row in range(len(kmeans)):
			new_distribution[row][row] = new_data_distribution_for_all_devices[row, m].astype(int)
		new_distribution_list.append(new_distribution)

	js_list_w_shuffle = compute_js_divergence(new_distribution_list)

	return new_transfer_sample_list, js_list_w_shuffle


def update_client_dict(conf, train_dataset, user_id_list, device_id_for_each_user, dict_clients, transfer_sample_dict,
                       out_of_optim_user, kmeans_dict, matrixs_for_each_user):
	js_w_shuffle = {}
	for user_id in user_id_list:
		if user_id in out_of_optim_user:
			continue
		else:
			if user_id == 0:
				devices_id = np.arange(0, device_id_for_each_user[user_id])
			else:
				devices_id = np.arange(device_id_for_each_user[user_id - 1], device_id_for_each_user[user_id])

			if conf["type"] == "speech":
				labels = np.array([sample[1] for sample in train_dataset])
			else:
				labels = np.array(train_dataset.targets)

			if conf['type'] == "shakespeare":
				idx_labels = [letter_to_vec(i) for i in labels]
				labels = np.array(idx_labels)
				idx_labels = []
			transfer_sample_list, js_list_w_shuffle = to_high_dimension(transfer_sample_dict[user_id], kmeans_dict[user_id], matrixs_for_each_user[user_id])
			js_w_shuffle[user_id] = js_list_w_shuffle

			new_dict_clients = {i: [] for i in devices_id}
			for idx, id in enumerate(devices_id):
				transfer_sample_matrix = transfer_sample_list[idx]

				sample_index = dict_clients[id]
				if conf['type'] == "speech" or conf['type'] == "shakespeare":
					sample_index = sample_index.astype(int)
				label = [labels[s].astype(int) for s in sample_index]

				device_dict = {i: [] for i in range(conf['n_class'])}
				for idx, l in enumerate(label):
					device_dict[l].append(sample_index[idx])

				for c in range(conf['n_class']):
					data_transfer_list = split_list(device_dict[c], transfer_sample_matrix[c, :])
					for j_idx, j_id in enumerate(devices_id):
						new_dict_clients[j_id].extend(data_transfer_list[j_idx])

			for id in devices_id:
				dict_clients[id] = np.array(new_dict_clients[id])

	return dict_clients, js_w_shuffle

def system_efficiency_without_shuffling(data_distribution_list, sys_profile_list, known_params):
	n_device = len(data_distribution_list)

	# on-device training time, JS divergence
	sys_time_comp = []
	sys_time_comm = []
	for i in range(n_device):
		sys_time_comp.append(3 * (sys_profile_list[i]['computation'] / 1000) * known_params[0] * known_params[1] * int(
			np.sum(data_distribution_list[i]) / known_params[0]))
		sys_time_comm.append(known_params[3] / 1000 / sys_profile_list[i]['communication'])
	js_list = compute_js_divergence(data_distribution_list)

	sys_time_comp = np.array(sys_time_comp)
	sys_time_comm = np.array(sys_time_comm)

	return js_list, sys_time_comp, sys_time_comm


def data_shuffling(conf, train_dataset, original_dict_clients, dict_clients, candidates_user, device_id_for_each_user,
                   gateway_profile_for_each_user, system_profile_for_each_user, known_params, rate_balance_weight_list):

	np.random.seed(333)
	# Data preprocessing
	matrixs_for_each_user, after_kmeans_matrixs_for_each_user, kmeans_dict = data_preprocess(conf, train_dataset, dict_clients,
	                                                                            candidates_user,
	                                                                            gateway_profile_for_each_user,
	                                                                            device_id_for_each_user)
	avg_matrixs_for_each_user = data_preprocess_wo_shuffle(conf, train_dataset, original_dict_clients, candidates_user,
	                                                       device_id_for_each_user)

	transfer_sample_dict = {i: [] for i in candidates_user}
	system_diff = {c: {} for c in candidates_user}
	out_of_optim_user = []
	optimization_time_list = []
	time_each_user = []
	info_dict = {c: {} for c in candidates_user}
	for idx, c in enumerate(candidates_user):
		print (">>>>>>>>>Begin to optimize the user:", c)
		print (">>>>>>>>>Gateway profile:", gateway_profile_for_each_user[c])
		time_start = time.time()
		if c == 0:
			device_num = int(device_id_for_each_user[0])
		else:
			device_num = int(np.sum(device_id_for_each_user[c]) - np.sum(device_id_for_each_user[c - 1]))

		rate_balance_weight = rate_balance_weight_list[idx]
		matrix_list_for_optim = after_kmeans_matrixs_for_each_user[c]
		system_profile_list = system_profile_for_each_user[c]
		
		info_dict[c]["comp"] = np.sum([system_profile_list[d]["computation"] for d in range(device_num)])
		info_dict[c]["comm"] = np.sum([system_profile_list[d]["communication"] for d in range(device_num)])
		info_dict[c]["total_sample"] = np.sum([np.sum(m) for m in matrix_list_for_optim])

		avg_js_list_wo_shuffle, avg_sys_time_comp_wo_shuffle, avg_sys_time_comm_wo_shuffle = system_efficiency_without_shuffling(
			data_distribution_list=avg_matrixs_for_each_user[c], sys_profile_list=system_profile_list,
			known_params=known_params)

		js_list_wo_shuffle, sys_time_comp_wo_shuffle, sys_time_comm_wo_shuffle = system_efficiency_without_shuffling(
			data_distribution_list=matrixs_for_each_user[c], sys_profile_list=system_profile_list, known_params=known_params)
		js_list_kmeans_wo_shuffle = compute_js_divergence(matrix_list_for_optim)

		# perform optimization
		x0 = [np.random.rand(matrix_list_for_optim[0].shape[0], device_num) for _ in range(device_num)]
		result_x, result_fun = perform_optimization(x0=x0, data_distribution_list=matrix_list_for_optim,
		                                            sys_profile_list=system_profile_list,
		                                            known_params=known_params,
		                                            balance_weight=conf['balance_weight'],
		                                            rate_balance_weight=rate_balance_weight)
		result_x = result_x.reshape(device_num, -1, device_num)
		# print (result_x)
		# print (result_fun)

		# update device dictionary of data samples
		new_distribution_list, transfer_sample_list, js_list_kmeans, sys_time_comm, sys_time_comp = system_efficiency(
			result_x=result_x, data_distribution_list=matrix_list_for_optim,
			sys_profile_list=system_profile_list, known_params=known_params)
		info_dict[c]["transfer_sample"] = np.sum([np.sum(np.delete(m, idx, axis=1)) for idx, m in enumerate(transfer_sample_list)])

		system_diff[c]["transfer_sample"] = np.sum([np.sum(np.delete(m, idx, axis=1)) for idx, m in enumerate(transfer_sample_list)])
		system_diff[c]["time_wo_shuffle"] = np.array(sys_time_comp_wo_shuffle)+np.array(sys_time_comm_wo_shuffle)
		system_diff[c]["js_kmeans_wo_shuffle"] = js_list_kmeans_wo_shuffle
		system_diff[c]["js_wo_shuffle"] = js_list_wo_shuffle

		if not all([not np.any(m < 0) for m in new_distribution_list]):
			print ("Optimization Error! There are negative numbers in the new data distribution.")
			print("Reserve the previous client dict!!!")
			out_of_optim_user.append(c)
			time_each_user.append(np.max(np.array(sys_time_comp_wo_shuffle)+np.array(sys_time_comm_wo_shuffle)))
			continue
		else:
			# matrixs_for_each_user[c] = new_distribution_list
			transfer_sample_dict[c] = transfer_sample_list

			# print("New data distribution: \n", new_distribution_list)
			time_diff = np.max(np.array(sys_time_comp_wo_shuffle)+np.array(sys_time_comm_wo_shuffle))-np.max(np.array(sys_time_comp)+np.array(sys_time_comm))
			avg_time_diff = np.max(np.array(avg_sys_time_comp_wo_shuffle)+np.array(avg_sys_time_comm_wo_shuffle)) - np.max(np.array(sys_time_comp) + np.array(sys_time_comm))
			print("Before shuffling: Time: {}".format(np.array(sys_time_comp_wo_shuffle)+np.array(sys_time_comm_wo_shuffle)))
			print("After shuffling:  Time: {}".format(np.array(sys_time_comp)+np.array(sys_time_comm)))
			print ("Time diff: ", time_diff)
			print("Time diff with FedAvg", avg_time_diff)
			print ("---------------------------------------------------------------------")
			print("Before shuffling: JS divergence: {}".format(js_list_kmeans_wo_shuffle))
			print ("JS_divergence: \t \t \t", js_list_kmeans)
			js_diff = np.sum(js_list_kmeans_wo_shuffle)-np.sum(js_list_kmeans)
			print ("Js diff: ", js_diff)
			print("======================================================================")
			system_diff[c]["time_comm"] = np.array(sys_time_comm)
			system_diff[c]["time_comp"] = np.array(sys_time_comp)
			system_diff[c]["time_w_shuffle"] = np.array(sys_time_comp)+np.array(sys_time_comm)
			system_diff[c]["comm_time_w_shuffle"] = np.array(sys_time_comm)
			system_diff[c]["comp_time_w_shuffle"] = np.array(sys_time_comp)
			system_diff[c]["time_diff"] = time_diff
			system_diff[c]["js_kmeans_w_shuffle"] = js_list_kmeans
			system_diff[c]["js_kmeans_diff"] = js_diff
			system_diff[c]["time_optimization"] = time.time() - time_start

			if time_diff < 0 and js_diff < 0:
				print ("Reserve the previous client dict!!!")
				out_of_optim_user.append(c)
				time_each_user.append(np.max(sys_time_comp_wo_shuffle))
			else:
				time_each_user.append(np.max(np.array(sys_time_comp) + np.array(sys_time_comm)))
		optimization_time_list.append(time.time() - time_start)

	# update sample index of each device
	if len(out_of_optim_user) != len(candidates_user):
		new_dict_clients, js_w_shuffle = update_client_dict(conf, train_dataset, user_id_list=candidates_user,
		                                                    device_id_for_each_user=device_id_for_each_user,
		                                                    dict_clients=dict_clients,
		                                                    transfer_sample_dict=transfer_sample_dict,
		                                                    out_of_optim_user=out_of_optim_user,
		                                                    kmeans_dict=kmeans_dict,
		                                                    matrixs_for_each_user=matrixs_for_each_user)
		for k in js_w_shuffle.keys():
			system_diff[k]["js_w_shuffle"] = js_w_shuffle[k]
			system_diff[k]["js_diff"] = np.mean(system_diff[k]["js_wo_shuffle"])-np.mean(js_w_shuffle[k])
			print ("User {}:".format(k))
			print ("JS_wo_shuffle: {}".format(system_diff[k]["js_wo_shuffle"]))
			print("JS_w_shuffle: {}".format(js_w_shuffle[k]))
			print (np.mean(system_diff[k]["js_wo_shuffle"])-np.mean(js_w_shuffle[k]))
			print("===========================================")
	else:
		new_dict_clients = dict_clients


	return new_dict_clients, system_diff, optimization_time_list, time_each_user, info_dict


def pre_data_shuffling(info_dict, dict_clients, candidates_user, device_id_for_each_user, system_profile_for_each_user, known_params):
	np.random.seed(333)
	info_dict_current_round = {c: {} for c in candidates_user}
	stale_coeff = []
	for idx, c in enumerate(candidates_user):
		if c == 0:
			device_num = int(device_id_for_each_user[0])
			devices_id = np.arange(0, device_id_for_each_user[c])
		else:
			device_num = int(np.sum(device_id_for_each_user[c]) - np.sum(device_id_for_each_user[c - 1]))
			devices_id = np.arange(device_id_for_each_user[c - 1], device_id_for_each_user[c])
		system_profile_list = system_profile_for_each_user[c]
		total_sample = 0
		for id in devices_id:
			total_sample += len(dict_clients[id])

		info_dict_current_round[c]["comp"] = np.sum([system_profile_list[d]["computation"] for d in range(device_num)])
		info_dict_current_round[c]["comm"] = np.sum([system_profile_list[d]["communication"] for d in range(device_num)])

		if info_dict[c] == {}:
			stale_coeff.append(0)
		else:
			comm_coeff = (info_dict[c]["transfer_sample"] * known_params[2]) / (3 * total_sample + info_dict[c]["transfer_sample"] * known_params[2])
			comp_coeff = (3 * total_sample) / (3 * total_sample + info_dict[c]["transfer_sample"] * known_params[2])

			comm_rate = info_dict[c]["comm"] / info_dict_current_round[c]["comm"]
			comp_rate = info_dict_current_round[c]["comp"] / info_dict[c]["comp"]
			

			stale_coeff.append(comm_coeff * comm_rate + comp_coeff * comp_rate)

	return stale_coeff


def avg_time(conf, train_dataset, dict_clients, candidates_user, device_id_for_each_user, system_profile_for_each_user, known_params):
	avg_system_diff = {c: {} for c in candidates_user}
	matrixs_for_each_user = data_preprocess_wo_shuffle(conf, train_dataset, dict_clients, candidates_user,
	                                                   device_id_for_each_user)

	for idx, c in enumerate(candidates_user):
		system_profile_list = system_profile_for_each_user[c]
		js_list_wo_shuffle, sys_time_comp_wo_shuffle, sys_time_comm_wo_shuffle = system_efficiency_without_shuffling(
			data_distribution_list=matrixs_for_each_user[c], sys_profile_list=system_profile_list,
			known_params=known_params)
		avg_system_diff[c]["time_comp"] = sys_time_comp_wo_shuffle
		avg_system_diff[c]["time_comm"] = sys_time_comm_wo_shuffle

	return avg_system_diff