# -*- coding: utf-8 -*-
"""
@Time: 2023/4/24 7:34 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""

import sys
import math
import time
import json
import pickle
import argparse
import pandas as pd
from server import *
from client import *
from dataloaders.datasets import get_dataset
from torchsummary import summary
from utils.plot import plot_acc_loss, plot_stat_utility_motivation, plot_time_cost
from utils.data_shuffling_reduce_dimension import data_shuffling, pre_data_shuffling
from utils.Initialization import *
# =======
# from utils.data_shuffling_using_pymoo import DistributionOptimization
# from pymoo.core.problem import Problem
# from pymoo.algorithms.moo.nsga2 import NSGA2
# from pymoo.optimize import minimize
# from pymoo.visualization.scatter import Scatter




if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Federated Learning Across Multi-device Environments')
	parser.add_argument('-c', '--conf', dest='conf')
	args = parser.parse_args()
	with open('./utils/conf.json', 'r') as f:
		conf = json.load(f)

	conf['n_class'], conf['batch_size'], conf['distribution'], conf['concentration_user'], conf['record_file_name'], \
	conf['diff_file_name'], conf['avg_diff_file_name'], conf['client_dict_file_name'], conf['time_optimize_file_name'],\
	conf['classification_name'] = get_other_conf(conf)

	if conf['type'] == "har" or conf['type'] == "realworld":
		from utils.data_shuffling import data_shuffling, pre_data_shuffling, avg_time
	else:
		from utils.data_shuffling_reduce_dimension import data_shuffling, pre_data_shuffling, avg_time

	# ============ Initialization ============ #
	# read client computing, communication ability, and known parameters
	client_profile = read_client_profile(conf)
	known_params = get_known_params(conf)

	# read client candidate table
	selection_tabel = selection_scheduler(conf=conf)

	# read training data and testing data
	dict_users, dict_clients, device_id_for_each_user, train_dataset, eval_dataset = get_dataset(conf, "./data/{}/".format(conf["type"]), conf['type'])
	print (">>> User_concentration {} | Device_concentration {}".format(conf["concentration_user"], conf["concentration_device"]))
	# define server and client
	server = Server(conf, eval_dataset)
	# summary(server.global_model, input_size=(80, 1))

	if conf["if_shuffling"] == "false":
		# perform client initialization using the initialized client dict
		clients = []
		for c in range(conf["no_models"]):
			clients.append(Client(conf, train_dataset, eval_dataset, dict_clients, c))

	if conf["if_shuffling"] == "true" and conf["load_client_dict"] == "true":
		with open(conf['client_dict_file_name'], 'rb') as f:
			load_dict_clients_list = pickle.load(f)

	# ====== Perform federated learning ====== #
	times_of_optimize_per_round = []
	record_log = []
	system_diff_list = []
	dict_clients_list = []
	time_for_all_user = [0 for i in range(conf['no_users'])]
	info_for_balance_weight_dict = {i: {} for i in range(conf['no_users'])}
	np.random.seed(333)
	acc_max = 0
	print (">>>>>>>>>>Using Dataset:", conf["type"])
	for e in range(conf["global_epochs"]):
		time_start = time.time()
		print('*****************ROUND %d*****************' % (e + 1))
		candidates_user = selection_tabel[e]
		print('======Selected User number======= \n', candidates_user)
		client_profile_current_round = client_profile[e]
		gateway_profile_for_each_user = user_gateway_profile(conf)
		system_profile_for_each_user = client_profile_each_user(candidates_user, client_profile_current_round, device_id_for_each_user)
		if conf["if_shuffling"] == "true":
			# perform optimization and data distribution update
			if conf["load_client_dict"] == "true":
				new_dict_clients = load_dict_clients_list[e]
			else:
				if e == 0:
					dict_clients_current_round = dict_clients
					rate_balance_weight_list = [1 for i in range(len(candidates_user))]
				else:
					# load the rate for balance weight
					stale_coeff = pre_data_shuffling(info_dict=info_for_balance_weight_dict,
													   dict_clients=dict_clients_current_round,
					                                   candidates_user=candidates_user,
					                                   device_id_for_each_user=device_id_for_each_user,
					                                   system_profile_for_each_user=system_profile_for_each_user,
					                                   known_params=known_params)
					time_user_current_round = []
					for c_idx, c in enumerate(candidates_user):
						if time_for_all_user[c] != 0 and not math.isnan(stale_coeff[c_idx]):
							latest_time = time_for_all_user[c] * stale_coeff[c_idx]
							# latest_time = time_for_all_user[c] #coordinate
						else:
							latest_time = 0
						time_user_current_round.append(latest_time)

					rate_balance_weight_list = obtain_balance_weight_rate(time_user_current_round)
					print (time_user_current_round)

				# rate_balance_weight_list = [1 for i in range(len(candidates_user))] # remove inter-user optimization
				print (rate_balance_weight_list)
				new_dict_clients, system_diff, optimization_time_list, time_each_user, info_dict = data_shuffling(conf, train_dataset,
				                                                                       original_dict_clients = dict_clients,
				                                                                       dict_clients=dict_clients_current_round,
				                                                                       candidates_user=candidates_user,
				                                                                       device_id_for_each_user=device_id_for_each_user,
				                                                                       gateway_profile_for_each_user=gateway_profile_for_each_user,
				                                                                       system_profile_for_each_user=system_profile_for_each_user,
				                                                                       known_params=known_params,
				                                                                       rate_balance_weight_list=rate_balance_weight_list)
				dict_clients_current_round = new_dict_clients
				print (len(time_each_user))

				# update the information related to inter-user optimization
				time_for_all_user = update_user_time(time_for_all_user, time_each_user, candidates_user)
				info_for_balance_weight_dict = update_info_dict(info_dict, info_for_balance_weight_dict)


				# print("Time consumption for optimization: {}".format(np.max(optimization_time_list)))
				system_diff_list.append(system_diff)
				dict_clients_list.append(new_dict_clients)
				times_of_optimize_per_round.append(np.max(optimization_time_list))

				print (">>>>>>Dump the files...")
				with open(conf['diff_file_name'], 'wb') as f:
					pickle.dump(np.array(system_diff_list), f)
				with open(conf['client_dict_file_name'], 'wb') as f:
					pickle.dump(np.array(dict_clients_list), f)
				with open(conf['time_optimize_file_name'], 'wb') as f:
					pickle.dump(np.array(times_of_optimize_per_round), f)

			# perform client initialization using new client dict
			print (">>>>> Re-initialize Clients...")
			if e == 0:
				clients = []
				for c in range(conf["no_models"]):
					clients.append(Client(conf, train_dataset, eval_dataset, new_dict_clients, c))
			else:
				reinitialize_client_num = []
				for u in candidates_user:
					if u == 0:
						reinitialize_client_num.extend([i for i in range(device_id_for_each_user[0])])
					else:
						reinitialize_client_num.extend([i for i in range(device_id_for_each_user[u-1], device_id_for_each_user[u])])

				for c in reinitialize_client_num:
					clients[c] = Client(conf, train_dataset, eval_dataset, new_dict_clients, c)

		# perform local training
		candidates_idx = obtain_candidates(candidates_user, device_id_for_each_user)
		candidates = [clients[i] for i in candidates_idx]
		if conf['if_shuffling'] == "true":
			# diff_record = {}
			diff_record_user = {i: [] for i in candidates_user}
			for idx, c in enumerate(candidates):
				user_id = find_user_idx_with_device_num(candidates_idx[idx], device_id_for_each_user)
				print('>>>Round %d: Device %d of User %d begin training>>>' % (e+1, candidates_idx[idx], user_id))
				diff, local_data_length = c.local_train(server.global_model)
				diff_record_user[user_id].append((diff, local_data_length))
			diff_record = server.device_aggregate(diff_record_user, candidates_user)
		else:
			system_diff = avg_time(conf, train_dataset, dict_clients, candidates_user, device_id_for_each_user, system_profile_for_each_user, known_params)
			system_diff_list.append(system_diff)
			print(">>>>>>Dump the files...")
			with open(conf['avg_diff_file_name'], 'wb') as f:
				pickle.dump(np.array(system_diff_list), f)
			diff_record = {}
			for idx, c in enumerate(candidates):
				user_id = find_user_idx_with_device_num(candidates_idx[idx], device_id_for_each_user)
				print('>>>Round %d: Device %d of User %d begin training>>>' % (e + 1, candidates_idx[idx], user_id))
				diff, local_data_length = c.local_train(server.global_model)
				# print(sys.getsizeof(diff) * 8) # bits
				diff_record[idx] = (diff, local_data_length)

		server.model_aggregate(diff_record)
		acc, loss, record_results = server.model_eval()
		print("Epoch %d, acc: %f, loss: %f\n" % (e + 1, acc, loss))
		print("Time consumption for current round: {}".format(time.time() - time_start))

		if acc > acc_max:
			acc_max = acc
			with open(conf['classification_name'], 'wb') as f:
				pickle.dump(np.array(record_results), f)
		record_log.append(
			[e + 1, acc, loss, conf['if_shuffling'], conf['no_users'], conf['no_models'], conf['selection_rate'],
			 conf['model_name'], conf['type'], conf['local_epochs'], conf['batch_size'], conf['distribution'],
			 conf['concentration_user'], conf['lr'], conf['balance_weight'], conf['comm_mobility'], conf['loss'], conf['comm_reduce_rate']])

		if (e+1) % 5 == 0:
			pd.DataFrame(record_log).to_csv(conf['record_file_name'], index=False,
			                                header=['Round', 'Test_Acc', 'Test_Loss', 'If_Shuffling', 'Num_Users', 'Num_Devices', 'Selection_Rate',
			                                        'Model_Name', 'Data_Type', 'Local_Epochs', 'Batch_Size', 'Device_Distribution',
			                                        'Concentration_User',  'Lr', 'Balance_weight', 'comm_mobility', 'Loss_Type', 'comm_reduce_rate'])






				
			
		
		
	
		
		
	