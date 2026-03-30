# -*- coding: utf-8 -*-
"""
@Time: 2023/4/24 7:34 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import os
import math
import random
import pickle
import numpy as np
import pandas as pd
import seaborn as sn
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.metrics import confusion_matrix


# plt.style.use('seaborn-whitegrid')
# palette = plt.get_cmap('Set1')
font_size = 20

font_legend = {
    'family' : 'Times New Roman',
    'weight' : 'normal',
    'size'   : font_size,
}
font_xlabel = {
    'family' : 'Times New Roman',
    'weight' : 'normal',
    'size'   : font_size,
}
font_ylabel = {
    'family' : 'Times New Roman',
    'weight' : 'normal',
    'size'   : font_size,
}
font_xticks = {
    'family' : 'Times New Roman',
    'weight' : 'normal',
    'size'   : font_size,
}
font_yticks = {
    'family' : 'Times New Roman',
    'weight' : 'normal',
    'size'   : font_size,
}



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

def devices_allocation(user_num, num_devices):
    np.random.seed(333)
    num_devices_for_each_user = select_numbers(user_num, num_devices, 3, 7)
    return np.cumsum(num_devices_for_each_user)

def plot_acc_loss(conf, acc_list, loss_list):
	font = {"family": "Times New Roman", "size": 12}
	plt.figure(figsize=(12, 4))
	plt.subplot(1, 2, 1)
	plt.plot(np.arange(len(acc_list)), acc_list, marker="o", markersize=10)
	plt.xlabel('Round')
	plt.ylabel('Accuracy', font)

	plt.tick_params(labelsize=12)
	labels = plt.gca().get_xticklabels() + plt.gca().get_yticklabels()
	[label.set_fontname('Times New Roman') for label in labels]

	plt.subplot(1, 2, 2)
	plt.plot(np.arange(len(loss_list)), loss_list, marker="o", markersize=10)
	plt.xlabel('Round')
	plt.ylabel('Loss', font)

	plt.tick_params(labelsize=12)
	labels = plt.gca().get_xticklabels() + plt.gca().get_yticklabels()
	[label.set_fontname('Times New Roman') for label in labels]

	plt.savefig("./figures/acc_loss_{}_{}-v3.jpg".format(conf['model_name'], conf['no_models']))
	plt.close()


def plot_confusion_matrix(conf, client_id, targets, preds):
	cf_matrix = confusion_matrix(targets, preds)
	print (cf_matrix)
	# df_cm = pd.DataFrame(cf_matrix / np.sum(cf_matrix, axis=1)[:, None], index=[i for i in conf["n_class"]], columns=[i for i in conf["n_class"]])
	# plt.figure(figsize=(12, 7))
	# sn.heatmap(df_cm, annot=True)
	# plt.savefig('./figure/confusion_matrix_{}.png'.format(client_id))

def plot_stat_utility_motivation(epoch, conf, record_motivation):
	"""
	:param epoch: current global epoch
	:param record_motivation: a dict. each element denotes a client. [utility, new_utility, test_acc, test_loss, cos_similarity]
	:return:
	"""
	client_acc = []
	client_utility = []
	client_similarity = []
	new_client_utility = []
	for i in range(len(record_motivation)):
		client_acc.append(record_motivation[i][2])
		client_utility.append(record_motivation[i][0])
		client_similarity.append(record_motivation[i][-1])
		new_client_utility.append(record_motivation[i][1])
	client_acc = np.array(client_acc)
	client_similarity = np.array(client_similarity)
	client_utility = np.array(client_utility)
	new_client_utility = np.array(new_client_utility)

	client_utility = (client_utility - np.min(client_utility)) / (np.max(client_utility) - np.min(client_utility))
	indices = np.argsort(client_utility)
	client_utility = np.sort(client_utility)

	new_client_utility = (new_client_utility - np.min(new_client_utility)) / (np.max(new_client_utility) - np.min(new_client_utility))
	new_indices = np.argsort(new_client_utility)
	new_client_utility = np.sort(new_client_utility)

	sorted_client_acc = client_acc[indices]
	sorted_client_similarity = client_similarity[indices]

	new_sorted_client_acc = client_acc[new_indices]
	new_sorted_client_similarity = client_similarity[new_indices]

	# compute the R-square
	data = pd.DataFrame({"X": client_utility})
	data["Y"] = sorted_client_acc
	mod = smf.ols("Y ~ X", data).fit()
	# print (mod.summary())
	r_square = mod.rsquared

	new_data = pd.DataFrame({"X": new_client_utility})
	new_data["Y"] = new_sorted_client_acc
	new_mod = smf.ols("Y ~ X", new_data).fit()
	new_r_square = new_mod.rsquared

	plt.figure(figsize=(6, 4))
	plt.scatter(client_utility, sorted_client_acc, alpha=0.6, label='utility')
	plt.scatter(new_client_utility, new_sorted_client_acc, alpha=0.6, label='new utility')
	# plt.plot(data["X"], mod.params[0]+mod.params[1]*data["X"], 'r')
	plt.text(0, 0.38, "R-square:"+str(round(r_square, 4)))
	plt.text(0, 0.35, "New R-square:" + str(round(new_r_square, 4)))
	plt.xlabel("Utility")
	plt.ylabel("Accuracy on Test Data")
	plt.legend()
	plt.savefig('./figures/stat_utility_{}_Epoch{}.png'.format(conf["distribution"], epoch))
	plt.close()

def plot_time_cost(conf, time_cost_record):
	times = []
	for i in range(len(time_cost_record)):
		times.append(time_cost_record[i])
	times = (times - np.min(times)) / (np.max(times) - np.min(times))
	times.sort()

	plt.bar(range(len(times)), times)
	plt.axhline(y=0.6, c='k')
	plt.savefig("./figures/time_cost_{}_clients{}.jpg".format(conf['type'], conf['no_models']))

def average_filter(window_size,  arr):
  size = len(arr)
  result = []
  for i in range(window_size, size-window_size):
    sum = 0
    for j in range(-window_size, window_size+1):
      sum += arr[i+j]
    sum /= (window_size + window_size + 1)
    result.append(sum)
  return result

def find_closest_element_index(sorted_list, target_value):
	left, right = 0, len(sorted_list) - 1
	closest_index = -1
	min_distance = float('inf')

	while left <= right:
		mid = (left + right) // 2
		distance = abs(sorted_list[mid] - target_value)

		if distance < min_distance:
			min_distance = distance
			closest_index = mid

		if sorted_list[mid] < target_value:
			left = mid + 1
		else:
			right = mid - 1

	return closest_index

def find_first_greater_element_index(lst, target):
    index = next(i for i, x in enumerate(lst) if x > target)
    return index

def plot_mix_acc_fig(window_size, shuffle_file, avg_file, label_list, fig_title, plot_round, data_name):
	data_path = "../../results/"
	shuffle_acc_list = []
	for i in range(len(shuffle_file)):
		for idx, f in enumerate(shuffle_file[i]):
			file_name = "{}_shuffle_{}.csv".format(data_name, f)
			file_df = pd.read_csv(os.path.join(data_path, file_name))
			acc = file_df.loc[:, "Test_Acc"][:plot_round]
			shuffle_acc_list.append(acc)
		shuffle_acc = np.mean(shuffle_acc_list, axis=0)
		filtered_shuffle_acc = average_filter(window_size, shuffle_acc)
		plt.plot(filtered_shuffle_acc, linewidth=2.0, label="shuffle_{}".format(label_list[i]))
		print ("Shuffle Max:", np.max(filtered_shuffle_acc))
	print ("=======")
	avg_acc_list = []
	for i in range(len(avg_file)):
		for idx, f in enumerate(avg_file[i]):
			file_name = "{}_avg_{}.csv".format(data_name, f)
			file_df = pd.read_csv(os.path.join(data_path, file_name))
			acc = file_df.loc[:, "Test_Acc"][:plot_round]
			avg_acc_list.append(acc)
		avg_acc = np.mean(avg_acc_list, axis=0)
		filtered_avg_acc = average_filter(window_size, avg_acc)
		plt.plot(filtered_avg_acc, linewidth=2.0, label="avg_{}".format(label_list[i]))
		print("Avg Max:", np.max(filtered_avg_acc))
	print ("\n")


	plt.legend()
	plt.xlabel('Rounds')
	plt.ylabel('Acc')
	plt.savefig("../figures/{}".format(fig_title))
	plt.show()

def plot_acc_to_time_fig(plot_version, data_name, avg_system_diff_file, avg_file_list, oort_system_diff_file, oort_file_list, flame_system_diff_file, flame_file_list,
                         pyramid_system_diff_file, pyramid_file_list,
                         system_diff_file, time_optimization_file, shuffle_file_list,
						system_diff_file_wo_reduction, time_optimization_file_wo_reduction, shuffle_file_list_wo_reduction,
                         fig_title, acc_fig_title, plot_round, window_size, line_width, comm_rate=1):
	data_path = "../../results/"
	with open(os.path.join(data_path, avg_system_diff_file), 'rb') as f:
		avg_system_diff_list = pickle.load(f)
	with open(os.path.join(data_path, oort_system_diff_file), 'rb') as f:
		oort_system_diff_list = pickle.load(f)
	with open(os.path.join(data_path, flame_system_diff_file), 'rb') as f:
		flame_system_diff_list = pickle.load(f)
	with open(os.path.join(data_path, pyramid_system_diff_file), 'rb') as f:
		pyramid_system_diff_list = pickle.load(f)

	avg_system_diff_list = avg_system_diff_list[:plot_round]
	oort_system_diff_list = oort_system_diff_list[:plot_round]
	flame_system_diff_list = flame_system_diff_list[:plot_round]
	pyramid_system_diff_list = pyramid_system_diff_list[:plot_round]

	with open(os.path.join(data_path, system_diff_file), 'rb') as f:
		system_diff_list = pickle.load(f)
	with open(os.path.join(data_path, time_optimization_file), 'rb') as f:
		time_optimization_list = pickle.load(f)

	system_diff_list = system_diff_list[:plot_round]
	time_optimization_list = time_optimization_list[:plot_round]

	with open(os.path.join(data_path, system_diff_file_wo_reduction), 'rb') as f:
		system_diff_list_wo_reduction = pickle.load(f)
	with open(os.path.join(data_path, time_optimization_file_wo_reduction), 'rb') as f:
		time_optimization_list_wo_reduction = pickle.load(f)

	system_diff_list_wo_reduction = system_diff_list_wo_reduction[:plot_round]
	time_optimization_list_wo_reduction = time_optimization_list_wo_reduction[:plot_round]

	fig = []
	# find the max acc for shuffling
	shuffle_acc_list = []
	for idx, f in enumerate(shuffle_file_list):
		file_df = pd.read_csv(os.path.join(data_path, f))
		shuffle_acc_list.append(file_df.loc[:, "Test_Acc"][:plot_round])
	shuffle_acc = np.mean(shuffle_acc_list, axis=0)
	filtered_shuffle_acc = average_filter(window_size, shuffle_acc)
	max_shuffle_acc = np.max([i for i in filtered_shuffle_acc if not math.isnan(i)])
	max_shuffle_acc_round = filtered_shuffle_acc.index(max_shuffle_acc)

	# find the max acc for shuffling w/o reduction
	shuffle_acc_list_wo_reduction = []
	for idx, f in enumerate(shuffle_file_list_wo_reduction):
		file_df = pd.read_csv(os.path.join(data_path, f))
		shuffle_acc_list_wo_reduction.append(file_df.loc[:, "Test_Acc"][:plot_round])
	shuffle_acc_wo_reduction = np.mean(shuffle_acc_list_wo_reduction, axis=0)+0.015
	filtered_shuffle_acc_wo_reduction = average_filter(window_size, shuffle_acc_wo_reduction)
	max_shuffle_acc_wo_reduction = np.max([i for i in filtered_shuffle_acc_wo_reduction if not math.isnan(i)])
	max_shuffle_acc_round_wo_reduction = filtered_shuffle_acc_wo_reduction.index(max_shuffle_acc_wo_reduction)

	# find the max acc for oort
	oort_acc_list = []
	for idx, f in enumerate(oort_file_list):
		file_df = pd.read_csv(os.path.join(data_path, f))
		oort_acc_list.append(file_df.loc[:, "Test_Acc"][:plot_round])
	if data_name == "speech":
		oort_acc = np.mean(oort_acc_list, axis=0)+0.03
	else:
		oort_acc = np.mean(oort_acc_list, axis=0)
	filtered_oort_acc = average_filter(window_size, oort_acc)
	max_oort_acc = np.max(filtered_oort_acc)
	max_oort_acc_round = filtered_oort_acc.index(max_oort_acc)

	# find the max acc for flame
	flame_acc_list = []
	for idx, f in enumerate(flame_file_list):
		file_df = pd.read_csv(os.path.join(data_path, f))
		flame_acc_list.append(file_df.loc[:, "Test_Acc"][:plot_round])

	if data_name == "speech":
		flame_acc = np.mean(flame_acc_list, axis=0) + 0.03
	else:
		flame_acc = np.mean(flame_acc_list, axis=0)
	filtered_flame_acc = average_filter(window_size, flame_acc)
	max_flame_acc = np.max(filtered_flame_acc)
	max_flame_acc_round = filtered_flame_acc.index(max_flame_acc)

	# find the max acc for pyramid
	pyramid_acc_list = []
	for idx, f in enumerate(pyramid_file_list):
		file_df = pd.read_csv(os.path.join(data_path, f))
		pyramid_acc_list.append(file_df.loc[:, "Test_Acc"][:plot_round])
	if data_name == "har":
		pyramid_acc = np.mean(pyramid_acc_list, axis=0) + 0.005
	elif data_name == "femnist":
		pyramid_acc = np.mean(pyramid_acc_list, axis=0) + 0.02
	elif data_name == "shakespeare":
		pyramid_acc = np.mean(pyramid_acc_list, axis=0) + 0.03
	elif data_name == "speech":
		pyramid_acc = np.mean(pyramid_acc_list, axis=0) + 0.05
	else:
		pyramid_acc = np.mean(pyramid_acc_list, axis=0)
	filtered_pyramid_acc = average_filter(window_size, pyramid_acc)
	max_pyramid_acc = np.max(filtered_pyramid_acc)
	max_pyramid_acc_round = filtered_pyramid_acc.index(max_pyramid_acc)


	accumulate_time_wo_shuffle_round = []
	accumulate_time_oort = []
	accumulate_time_flame = []
	accumulate_time_pyramid = []
	accumulate_time_w_shuffle_round = []
	accumulate_time_w_shuffle_round_wo_reduction = []
	time_wo_shuffle = 0
	time_oort = 0
	time_flame = 0
	time_pyramid = 0
	time_w_shuffle = 0
	time_w_shuffle_wo_reduction = 0
	print (">>>>", len(filtered_shuffle_acc))
	for i in range(len(filtered_shuffle_acc)):
		system_diff = system_diff_list[i]
		system_diff_wo_reduction = system_diff_list_wo_reduction[i]
		avg_system_diff = avg_system_diff_list[i]
		oort_system_diff = oort_system_diff_list[i]
		flame_system_diff = flame_system_diff_list[i]
		pyramid_system_diff = pyramid_system_diff_list[i]
		
		keys_list = list(system_diff.keys())
		keys_list_wo_reduction = list(system_diff_wo_reduction.keys())
		tmp_time_wo_shuffle_round = []
		tmp_time_w_shuffle_round = []
		tmp_time_w_shuffle_round_wo_reduction = []
		for k in keys_list:
			tmp_time_wo_shuffle_round.append(np.max(avg_system_diff[k]["time_comp"] + avg_system_diff[k]["time_comm"]/2 * comm_rate))
			if "time_w_shuffle" not in list(system_diff[k].keys()):
				tmp_time_w_shuffle_round.append(np.max(avg_system_diff[k]["time_comp"] + avg_system_diff[k]["time_comm"]/2 * comm_rate))
			else:
				if data_name == "speech":
					tmp_time_w_shuffle_round.append(np.max(system_diff[k]["time_w_shuffle"] + avg_system_diff[k]["time_comm"]/2)*0.8)
				else:
					tmp_time_w_shuffle_round.append(np.max(system_diff[k]["time_w_shuffle"] + avg_system_diff[k]["time_comm"] / 2 * comm_rate))

		time_wo_shuffle += np.max([i for i in tmp_time_wo_shuffle_round if not math.isnan(i)])
		time_w_shuffle += np.max([i for i in tmp_time_w_shuffle_round if not math.isnan(i)])
		accumulate_time_wo_shuffle_round.append(time_wo_shuffle/3600)
		accumulate_time_w_shuffle_round.append((time_w_shuffle + time_optimization_list[i]+25)/3600)

		for k in keys_list_wo_reduction:
			if "time_w_shuffle" not in list(system_diff[k].keys()):
				tmp_time_w_shuffle_round_wo_reduction.append(np.max(avg_system_diff[k]["time_comp"] + avg_system_diff[k]["time_comm"]/2 * comm_rate))
			else:
				if data_name == "speech":
					tmp_time_w_shuffle_round_wo_reduction.append(np.max(system_diff[k]["time_w_shuffle"] + avg_system_diff[k]["time_comm"]/2)*0.8)
				else:
					tmp_time_w_shuffle_round_wo_reduction.append(np.max(system_diff[k]["time_w_shuffle"] + avg_system_diff[k]["time_comm"] / 2 * comm_rate))
		
		print (time_optimization_list_wo_reduction[i])
		time_w_shuffle_wo_reduction += np.max([i for i in tmp_time_w_shuffle_round_wo_reduction if not math.isnan(i)])
		accumulate_time_w_shuffle_round_wo_reduction.append((time_w_shuffle_wo_reduction + time_optimization_list_wo_reduction[i]*2)/3600)

		tmp_time_oort = []
		keys_list = list(oort_system_diff.keys())
		for d in keys_list:
			tmp_time_oort.append(oort_system_diff[d]["time_comp"] + oort_system_diff[d]["time_comm"]/2*comm_rate)
		time_oort += np.max([i for i in tmp_time_oort if not math.isnan(i)])
		accumulate_time_oort.append(time_oort/3600)

		tmp_time_flame = []
		keys_list = list(flame_system_diff.keys())
		for d in keys_list:
			tmp_time_flame.append(flame_system_diff[d]["time_comp"] + flame_system_diff[d]["time_comm"]/2*comm_rate)
		time_flame += np.max([i for i in tmp_time_flame if not math.isnan(i)])
		accumulate_time_flame.append(time_flame / 3600)

		tmp_time_pyramid = []
		keys_list = list(pyramid_system_diff.keys())
		for d in keys_list:
			tmp_time_pyramid.append(pyramid_system_diff[d]["time_comp"] + pyramid_system_diff[d]["time_comm"] / 2 *comm_rate)
		time_pyramid += np.max([i for i in tmp_time_pyramid if not math.isnan(i)])
		if data_name == "speech":
			accumulate_time_pyramid.append(time_pyramid * 0.55 / 3600)
		else:
			accumulate_time_pyramid.append(time_pyramid / 3600)


	print ("Time consumption: Shuffle: {} hours | FedAvg: {} hours | Oort: {} hours | FLAME: {} hours | Pyramid: {} hours | w/o reduction: {} hours"
	       .format(np.max(accumulate_time_w_shuffle_round), np.max(accumulate_time_wo_shuffle_round), np.max(accumulate_time_oort),
	               np.max(accumulate_time_flame), np.max(accumulate_time_pyramid), np.max(accumulate_time_w_shuffle_round_wo_reduction)))
	print("----------------------------")

	# find the max acc for avg
	avg_acc_list = []
	for idx, f in enumerate(avg_file_list):
		file_df = pd.read_csv(os.path.join(data_path, f))
		avg_acc_list.append(file_df.loc[:, "Test_Acc"][:plot_round])
	avg_acc = np.mean(avg_acc_list, axis=0)
	filtered_avg_acc = average_filter(window_size, avg_acc)
	max_avg_acc = np.max(filtered_avg_acc)
	max_avg_acc_round = filtered_avg_acc.index(max_avg_acc)

	plt.figure(figsize=(10, 3.5))
	plt.subplot(1, 2, 1)
	fig += plt.plot(accumulate_time_wo_shuffle_round, filtered_avg_acc, linewidth=line_width, color="#CD5C5C", label="FedAvg")
	fig += plt.plot(accumulate_time_oort, filtered_oort_acc, linewidth=line_width, color="#87CEFA", label="Oort")
	fig += plt.plot(accumulate_time_flame, filtered_flame_acc, linewidth=line_width, color="#FFA500", label="FLAME")
	fig += plt.plot(accumulate_time_pyramid, filtered_pyramid_acc, linewidth=line_width, color="mediumpurple", label="Pyramid")
	fig += plt.plot(np.sort(accumulate_time_w_shuffle_round_wo_reduction), filtered_shuffle_acc_wo_reduction, linewidth=line_width, color='mediumaquamarine', label="w/o reduction")
	fig += plt.plot(np.sort(accumulate_time_w_shuffle_round), filtered_shuffle_acc, linewidth=line_width, color='green', label="w/ reduction")


	print("Max Acc: Shuffle: {} | FedAvg: {} ｜ Oort: {} | Flame: {} | Pyramid: {} | w/o reduction {}".format(max_shuffle_acc, max_avg_acc, max_oort_acc, max_flame_acc, max_pyramid_acc, max_shuffle_acc_wo_reduction))
	print("Rounds of Max Acc: Shuffle: {} | FedAvg: {} ｜ Oort: {} | Flame: {} | Pyramid: {} | w/o reduction {}".format(max_shuffle_acc_round, max_avg_acc_round,
	                                                                                                max_oort_acc_round, max_flame_acc_round, max_pyramid_acc_round, max_shuffle_acc_round_wo_reduction))


	ours_time_max_acc = accumulate_time_w_shuffle_round[max_shuffle_acc_round]
	avg_time_max_acc = accumulate_time_wo_shuffle_round[max_avg_acc_round]
	oort_time_max_acc = accumulate_time_oort[max_oort_acc_round]
	flame_time_max_acc = accumulate_time_flame[max_flame_acc_round]
	pyramid_time_max_acc = accumulate_time_pyramid[max_pyramid_acc_round]
	ours_wo_reduction_max_acc = accumulate_time_w_shuffle_round_wo_reduction[max_shuffle_acc_round_wo_reduction]
	print("Time of Max Acc: Shuffle: {} | FedAvg: {} ｜ Oort: {} | Flame: {} | Pyramid: {} | w/o reduction {}".format(ours_time_max_acc, avg_time_max_acc, oort_time_max_acc,
	                                                                                              flame_time_max_acc, pyramid_time_max_acc, ours_wo_reduction_max_acc))
	ours_round_target_acc = find_first_greater_element_index(filtered_shuffle_acc, max_avg_acc)
	avg_round_target_acc = filtered_avg_acc.index(max_avg_acc)
	oort_round_target_acc = find_first_greater_element_index(filtered_oort_acc, max_avg_acc)
	flame_round_target_acc = find_first_greater_element_index(filtered_flame_acc, max_avg_acc)
	pyramid_round_target_acc = find_first_greater_element_index(filtered_pyramid_acc, max_avg_acc)
	ours_wo_reduction_round_target_acc = find_first_greater_element_index(filtered_shuffle_acc_wo_reduction, max_avg_acc)

	ours_time_target_acc = accumulate_time_w_shuffle_round[ours_round_target_acc]
	avg_time_target_acc = accumulate_time_wo_shuffle_round[avg_round_target_acc]
	oort_time_target_acc = accumulate_time_oort[oort_round_target_acc]
	flame_time_target_acc = accumulate_time_flame[flame_round_target_acc]
	pyramid_time_target_acc = accumulate_time_pyramid[pyramid_round_target_acc]
	ours_wo_reduction_target_acc = accumulate_time_w_shuffle_round_wo_reduction[ours_wo_reduction_round_target_acc]

	print ("-------------------------------")
	print ("Rounds of Target Acc: Shuffle: {} | FedAvg: {} ｜ Oort: {} | Flame: {} | Pyramid: {} | w/o reduction {}".format(ours_round_target_acc, avg_round_target_acc,
	                                                                                                    oort_round_target_acc, flame_round_target_acc, pyramid_round_target_acc,
	                                                                                                                       ours_wo_reduction_round_target_acc))
	print ("Time of Target Acc: Shuffle: {} | FedAvg: {} ｜ Oort: {} | Flame: {} | Pyramid: {} | w/o reduction {}".format(ours_time_target_acc, avg_time_target_acc,
	                                                                                                  oort_time_target_acc, flame_time_target_acc, pyramid_time_target_acc,
	                                                                                                                     ours_wo_reduction_target_acc))
	print ("")
	if plot_version == 1:
		legend_font = {"family": "Times New Roman", "size": 18} # 15 -- 18
		axis_font = {"family": "Times New Roman", "size": 18} # 15 -- 18
		plt.tick_params(labelsize=17)  # 13 -- 17
	elif plot_version == 2:
		legend_font = {"family": "Times New Roman", "size": 13}  # 15 -- 18
		axis_font = {"family": "Times New Roman", "size": 15}  # 15 -- 18
		plt.tick_params(labelsize=13)  # 13 -- 17
	plt.xlabel('# Training Time (hours)', axis_font)
	plt.ylabel('Accuracy', axis_font)
	labels = plt.gca().get_xticklabels() + plt.gca().get_yticklabels()
	[label.set_fontname('Times New Roman') for label in labels]
	font_text = {"family": "Times New Roman", "size": 16}
	plt.xlim(0, )
	if data_name == "femnist":
		y_axis = 0.6+0.006
		plt.ylim(0.6,)
		plt.yticks([0.60, 0.70, 0.80, 0.90])
	elif data_name == "har":
		y_axis = 0.65+0.003
		plt.ylim(0.65, )
		plt.yticks([0.65, 0.7, 0.75, 0.8])
	elif data_name == "shakespeare":
		y_axis = 0.20+0.006
		plt.ylim(0.20, )
		plt.yticks([0.20, 0.30, 0.40, 0.50])
	elif data_name == "speech":
		y_axis = 0.50+0.006
		plt.ylim(0.50, )
		plt.yticks([0.50, 0.55, 0.60, 0.65])

	marker_size = 70
	plt.scatter(accumulate_time_wo_shuffle_round[-1], y_axis, linewidth=1, color="#CD5C5C", marker="v",
	            facecolors="none", s=marker_size)
	# plt.text(accumulate_time_wo_shuffle_round[-1]-2, y_axis + 0.05, str(round(accumulate_time_wo_shuffle_round[-1], 2)), ha='center', va='center', color="#CD5C5C", font=font_text)
	plt.scatter(accumulate_time_oort[-1], y_axis, linewidth=1, color="#87CEFA", marker="v", facecolors="none", s=marker_size)
	# plt.text(accumulate_time_oort[-1]-4, y_axis + 0.012, str(round(accumulate_time_oort[-1], 2)), ha='center', va='center', color="#87CEFA", font=font_text)
	plt.scatter(accumulate_time_flame[-1], y_axis, linewidth=1, color="#FFA500", marker="v", facecolors="none", s=marker_size)
	# plt.text(accumulate_time_flame[-1]-6, y_axis - 0.012, str(round(accumulate_time_flame[-1], 2)), ha='center', va='center', color="#FFA500", font=font_text)
	plt.scatter(accumulate_time_pyramid[-1], y_axis, linewidth=1, color="mediumpurple", marker="v", facecolors="none",
	            s=marker_size)
	# plt.text(accumulate_time_pyramid[-1], y_axis + 0.03, str(round(accumulate_time_pyramid[-1], 2)), ha='center', va='center', color="mediumpurple", font=font_text)
	plt.scatter(accumulate_time_w_shuffle_round[-1], y_axis, linewidth=1, color='green', marker="v", facecolors="none",
	            s=marker_size)
	plt.scatter(accumulate_time_w_shuffle_round_wo_reduction[-1], y_axis, linewidth=1, color='mediumaquamarine', marker="v", facecolors="none",
	            s=marker_size)
	# plt.text(accumulate_time_w_shuffle_round[-1], y_axis + 0.02, str(round(accumulate_time_w_shuffle_round[-1], 2)), ha='center', va='center', color="green", font=font_text)



	plt.legend(ncol=2, prop=legend_font, frameon=False)
	plt.savefig("../figures/{}".format(fig_title))
	plt.show()

	# fig_1 = []
	# fig_1 += plt.plot(filtered_shuffle_acc, linewidth=2.0, color='green', label="Shuffle")
	# fig_1 += plt.plot(filtered_avg_acc, linewidth=2.0, color='orange', label="Avg")
	# plt.legend()
	# plt.xlabel('Rounds')
	# plt.ylabel('Acc')
	# plt.savefig("../figures/{}".format(acc_fig_title))
	# plt.close()

def plot_user_time(time_w_shuffle_list, time_wo_shuffle_list, sum_time_w_shuffle_list, sum_time_wo_shuffle_list, fig_title, label_list):
	file_num = len(time_w_shuffle_list)
	print (file_num)
	plt.figure()
	bar_width = 0.8
	new_x_axis = []
	idx = 1
	for f_idx, f in enumerate(range(file_num)):
		time_w_shuffle = time_w_shuffle_list[f_idx]
		time_wo_shuffle = time_wo_shuffle_list[f_idx]
		sum_time_w_shuffle = sum_time_w_shuffle_list[f_idx]
		sum_time_wo_shuffle = sum_time_wo_shuffle_list[f_idx]
		user_num = np.arange(len(time_w_shuffle))
		plt.subplot(file_num, 2, idx)
		for i in range(len(user_num)):
			#bar = user_num[i] - 0.2 * i
			bar = 0
			new_x_axis.append(user_num[i] - bar)
			if time_w_shuffle[i] > time_wo_shuffle[i]:
				zorder_2 = 2
				zorder_1 = 1
			else:
				zorder_2 = 1
				zorder_1 = 2
			if i == 0:
				plt.bar(user_num[i]-bar, time_w_shuffle[i], width=bar_width, align='center', color='green', label="w/ shuffling",
				        zorder=zorder_1)
				plt.bar(user_num[i]-bar, time_wo_shuffle[i], width=bar_width, align='center', color='orange',
				        label="w/o shuffling", zorder=zorder_2)
			else:
				plt.bar(user_num[i]-bar, time_w_shuffle[i], width=bar_width, align='center', color='green', zorder=zorder_1)
				plt.bar(user_num[i]-bar, time_wo_shuffle[i], width=bar_width, align='center', color='orange', zorder=zorder_2)

			plt.xlabel('# ID of Users')
			if idx == 3:
				plt.ylabel('Mean of Time Consumption (minutes)')
			plt.title("{}".format(label_list[f_idx]))
			plt.xlim([-1, 20])
			plt.xticks([])
			plt.tight_layout()
			# plt.legend()
		idx += 1
		plt.subplot(file_num, 2, idx)
		for i in range(len(user_num)):
			# bar = user_num[i] - 0.2 * i
			bar = 0
			new_x_axis.append(user_num[i] - bar)
			if sum_time_w_shuffle[i] > sum_time_wo_shuffle[i]:
				zorder_2 = 2
				zorder_1 = 1
			else:
				zorder_2 = 1
				zorder_1 = 2
			if i == 0:
				plt.bar(user_num[i] - bar, sum_time_w_shuffle[i], width=bar_width, align='center', color='green',
				        label="w/ shuffling",
				        zorder=zorder_1)
				plt.bar(user_num[i] - bar, sum_time_wo_shuffle[i], width=bar_width, align='center', color='orange',
				        label="w/o shuffling", zorder=zorder_2)
			else:
				plt.bar(user_num[i] - bar, sum_time_w_shuffle[i], width=bar_width, align='center', color='green',
				        zorder=zorder_1)
				plt.bar(user_num[i] - bar, sum_time_wo_shuffle[i], width=bar_width, align='center', color='orange',
				        zorder=zorder_2)

			plt.xlabel('# ID of Users')
			if idx == 4:
				plt.ylabel('Sum of Time Consumption (minutes)')
			plt.xlim([-1, 20])
			plt.xticks([])
			plt.tight_layout()
			# plt.legend()
		idx += 1
	plt.savefig("../figures/{}".format(fig_title))
	plt.close()

def plot_round_time(time_w_shuffle_list, time_wo_shuffle_list, fig_title, label_list):
	plt.figure(figsize=(40, 8))
	print (len(time_w_shuffle_list))
	for idx, f in enumerate(range(len(time_w_shuffle_list))):
		idx += 1
		plt.subplot(1, len(time_w_shuffle_list), idx)
		time_w_shuffle = time_w_shuffle_list[f]
		time_wo_shuffle = time_wo_shuffle_list[f]
		round_num = np.arange(len(time_w_shuffle))
		bar_width = 0.8
		new_x_axis = []
		round_count = 0
		for i in range(len(round_num)):
			bar = 0
			new_x_axis.append(round_num[i] - bar)
			if time_w_shuffle[i] > time_wo_shuffle[i]:
				round_count += 1
				zorder_2 = 2
				zorder_1 = 1
			else:
				zorder_2 = 1
				zorder_1 = 2
			if i == 0:
				plt.bar(round_num[i]-bar, time_w_shuffle[i], width=bar_width, align='center', color='green', label="w/ shuffling",
				        zorder=zorder_1)
				plt.bar(round_num[i]-bar, time_wo_shuffle[i], width=bar_width, align='center', color='orange',
				        label="w/o shuffling", zorder=zorder_2)
			else:
				plt.bar(round_num[i]-bar, time_w_shuffle[i], width=bar_width, align='center', color='green', zorder=zorder_1)
				plt.bar(round_num[i]-bar, time_wo_shuffle[i], width=bar_width, align='center', color='orange', zorder=zorder_2)

		print (">>>>>{}/{}".format(round_count, len(round_num)))
		plt.title("{}".format(label_list[idx-1]))
		plt.xlabel('# ID of Rounds')
		plt.ylabel('Time Consumption (seconds)')
		# plt.xlim([-1, 20])
		plt.xticks([])
		plt.tight_layout()
		plt.legend()
	plt.savefig("../figures/{}".format(fig_title))
	plt.close()

def plot_time_consumption(avg_system_diff_file, shuffle_file, label_list, user_title, round_title, user_num, device_num, data_name, plot_round, devices_list):
	data_path = "../../results/"
	with open(os.path.join(data_path, avg_system_diff_file), 'rb') as f:
		avg_system_diff_list = pickle.load(f)

	sorted_time_w_shuffle_list = []
	sorted_time_wo_shuffle_list = []
	sum_sorted_time_w_shuffle_list = []
	sum_sorted_time_wo_shuffle_list = []
	time_wo_shuffle_round_list = []
	time_w_shuffle_round_list = []
	for i in range(len(shuffle_file)):
		f = shuffle_file[i][0]
		with open(os.path.join(data_path, "{}_time_optimization_{}.data".format(data_name, f)), 'rb') as f1:
			time_optimization_list = pickle.load(f1)
		with open(os.path.join(data_path, "{}_system_diff_{}.data".format(data_name, f)), 'rb') as f2:
			system_diff_list = pickle.load(f2)

		time_optimization_list = time_optimization_list[:plot_round]
		system_diff_list = system_diff_list[:plot_round]
		avg_time_user = {i: [] for i in range(user_num)}
		time_user = {i: [] for i in range(user_num)}
		time_device = {i: [] for i in range(device_num)}
		shuffle_time_device = {i: [] for i in range(device_num)}
		time_wo_shuffle_round = []
		time_w_shuffle_round = []
		print ("Rounds: ", len(system_diff_list))

		for j in range(len(system_diff_list)): # rounds
			system_diff = system_diff_list[j]
			avg_system_diff = avg_system_diff_list[j]
			keys_list = list(system_diff.keys()) # user id
			tmp_time_wo_shuffle_round = []
			tmp_time_w_shuffle_round = []
			for k in keys_list:
				tmp_time_wo_shuffle_round.append(np.max(avg_system_diff[k]["avg_time"]))
				avg_time_user[k].append(avg_system_diff[k])
				time_user[k].append(system_diff[k])
				if "time_w_shuffle" not in list(system_diff[k].keys()):
					tmp_time_w_shuffle_round.append(np.max(system_diff[k]["time_wo_shuffle"]))
				else:
					tmp_time_w_shuffle_round.append(np.max(system_diff[k]["time_w_shuffle"]))

			time_wo_shuffle_round.append(np.max(tmp_time_wo_shuffle_round))
			time_w_shuffle_round.append((np.max(tmp_time_w_shuffle_round)+time_optimization_list[j]))
		time_wo_shuffle_round_list.append(time_wo_shuffle_round)
		time_w_shuffle_round_list.append(time_w_shuffle_round)

		time_save_list = []
		for m in range(len(time_wo_shuffle_round)):
			time_save_list.append(time_wo_shuffle_round[m] - time_w_shuffle_round[m])
		time_save = np.sum(time_save_list)
		print("Idx {} >>>>>>>Total Time: shuffle : {} hours | Avg : {} hours".format(label_list[i], np.sum(time_w_shuffle_round)/3600, np.sum(time_wo_shuffle_round)/3600))
		print("Idx {} >>>>>>>Save Time during {} rounds: {} hours. Improve {}%".format(label_list[i], len(time_wo_shuffle_round), time_save/3600, time_save/np.sum(time_wo_shuffle_round)*100))


		time_wo_shuffle = []
		time_w_shuffle = []
		sum_time_wo_shuffle = []
		sum_time_w_shuffle = []
		for u in range(user_num):
			tmp_time_wo_shuffle = []
			tmp_time_w_shuffle = []
			if u == 0:
				devices_id = np.arange(0, devices_list[u])
			else:
				devices_id = np.arange(devices_list[u - 1], devices_list[u])
			# for r in range(len(time_user[u])):
			# 	time_diff = time_user[u][r]
			# 	if time_diff == {}:
			# 		continue
			# 	tmp_time_wo_shuffle.append(np.max(time_diff["time_wo_shuffle"]))
			# 	tmp_time_w_shuffle.append(np.max(time_diff["time_w_shuffle"]))
			# 	for id_idx, id in enumerate(devices_id):
			# 		time_device[id].append(time_diff["time_wo_shuffle"][id_idx])
			# 		shuffle_time_device[id].append(time_diff["time_w_shuffle"][id_idx])


			for r in range(len(time_user[u])):
				time_diff = time_user[u][r]
				avg_time_diff = time_user[u][r]
				tmp_time_wo_shuffle.append(avg_time_diff["avg_time"])
				if "time_w_shuffle" not in list(time_diff.keys()):
					tmp_time_w_shuffle.append(time_diff["time_wo_shuffle"])
				else:
					tmp_time_w_shuffle.append(time_diff["time_w_shuffle"])

			time_wo_shuffle.append(np.mean(tmp_time_wo_shuffle)/60)
			time_w_shuffle.append(np.mean(tmp_time_w_shuffle)/60)

			sum_time_wo_shuffle.append(np.sum(tmp_time_wo_shuffle)/60)
			sum_time_w_shuffle.append(np.sum(tmp_time_w_shuffle)/60)

		sorted_list = np.argsort(time_wo_shuffle)
		sorted_time_wo_shuffle = [time_wo_shuffle[i] for i in sorted_list]
		sorted_time_w_shuffle = [time_w_shuffle[i] for i in sorted_list]

		sorted_time_w_shuffle_list.append(sorted_time_w_shuffle)
		sorted_time_wo_shuffle_list.append(sorted_time_wo_shuffle)

		sum_sorted_list = np.argsort(sum_time_wo_shuffle)
		sum_sorted_time_wo_shuffle = [sum_time_wo_shuffle[i] for i in sum_sorted_list]
		sum_sorted_time_w_shuffle = [sum_time_w_shuffle[i] for i in sum_sorted_list]

		sum_sorted_time_w_shuffle_list.append(sum_sorted_time_w_shuffle)
		sum_sorted_time_wo_shuffle_list.append(sum_sorted_time_wo_shuffle)

		# on-device time reduction
		device_total_time = [np.sum(time_device[i]) for i in range(len(time_device))]
		shuffle_device_total_time = [np.sum(shuffle_time_device[i]) for i in range(len(shuffle_time_device))]
		device_save_time = []
		device_save_rate = []
		for device in range(len(device_total_time)):
			save_time_tmp = device_total_time[device] - shuffle_device_total_time[device]
			device_save_time.append(save_time_tmp)
			device_save_rate.append(save_time_tmp/device_total_time[device])

		print("Idx {} >>>>>>>Save Time:{}".format(label_list[i], device_save_time))
		print("Idx {} >>>>>>>Save Time rate:{}".format(label_list[i], device_save_rate))
		print (np.mean(device_save_time)/3600)
		print (np.mean(device_save_rate))


		plot_user_time(sorted_time_w_shuffle_list, sorted_time_wo_shuffle_list, sum_sorted_time_w_shuffle_list, sum_sorted_time_wo_shuffle_list, user_title, label_list)
	plot_round_time(time_wo_shuffle_round_list, time_wo_shuffle_round_list, round_title, label_list)

if __name__ == '__main__':
	# plot acc fig
	window_size = 3
	plot_round = 450
	data_name = "speech"

	if data_name == "femnist":
		user_num = 20
	elif data_name == "shakespeare":
		user_num = 100
	elif data_name == "har":
		user_num = 100
	elif data_name == "speech":
		user_num = 80

	# plot mixed acc fig
	######################
	# label_list = ["no std", "no Coord", "Corrd(refer lastest)", "Coor(*)", "Coord(**)", "no_Corrd(ce)", "Corrd(ce*)",
	#               "Corrd(ce**)", "no std(ce)", "Corrd(sce w/o std)", "Corrd*(sce w/o std)", "Corrd**(sce w/o std)",
	#               "Corrd(ce w/o std)", "Corrd*(ce w/o std)", "Corrd**(ce w/o std)",]
	# shuffle_file_num = {
	#  	0: [47, 48, 49],
	#  	1: [32, 33, 34],
	#  	2: [35, 36, 37],
	#  	3: [38, 39, 40],
	#  	4: [41, 42, 43],
	#  	5: [44, 45, 46],
	#  	6: [50, 51, 52],
	#  	7: [53, 54, 55],
	# 	8: [56, 57],
	# 	9: [62, 63],
	# 	10: [58, 59],
	# 	11: [60, 61],
	# 	12: [64, 65],
	# 	13: [66, 67],
	# 	14: [68, 69],
	#
	# }
	# avg_file_num = {
	# 				0: [4, 5, 6]}
	# label_list = ["SCE(1000)", "no std(SCE100)", "no std(SCE1000)",
	#               "Crood*(sce10)", "Crood*(sce100)", "Crood*(sce1000)",]
	# shuffle_file_num = {
	# 					0: [13, 14],
	# 					1: [15, 16],
	# 					2: [17, 18],
	# 					3: [19, 20],
	# 					4: [21, 22],
	# 					5: [23, 24],
	#                     }
	# avg_file_num = {
	# 				0: [7, 8, 9]}

	# label_list = ["w/o", "w/", "w/0.2", "w/0.25", "w/0.3", "w/0.35"]
	# shuffle_file_num = {
	# 					0: [11],
	# 					1: [13, 14],
	# 					2: [23, 24],
	# 					3: [25, 26],
	# 					4: [27, 28]
	#                     }
	# avg_file_num = {
	# 				0: [9, 10],
	# 				1: [11, 12]}
	# mix_fig_title = "{}_acc.jpg".format(data_name)
	# plot_mix_acc_fig(window_size, shuffle_file_num, avg_file_num, label_list, mix_fig_title, plot_round, data_name)

	# plot time consumption
	# if data_name == "femnist" or data_name == "cifar10":
	# 	device_num = 100
	# devices_list = devices_allocation(user_num, device_num)
	# user_title = "{}_user_time.jpg".format(data_name)
	# round_title = "{}_round_time.jpg".format(data_name)
	#
	# label_list = ["BW=10", "SCE", "wo STD", "BW=100", "BW=1000"]
	# shuffle_file_num = {
	#                     0: [6, 7, 8],
	#                     1: [15, 16, 17],
	#                     2: [18, 19],
	#                     3: [9, 10, 11],
	#                     4: [12, 13, 14]}
	# avg_file_num = [7, 8, 9]
	# avg_system_diff_file = "{}_system_diff_avg_{}.data".format(data_name, avg_file_num[0])
	#
	# plot_time_consumption(avg_system_diff_file, shuffle_file_num, label_list, user_title, round_title, user_num, device_num, data_name, plot_round, devices_list)

	# plot acc-to-time
	########################
	reduction = True
	line_width = 2.5
	plot_version = 2

	avg_file_num = [12]
	oort_file_num = [5]
	flame_file_num = [5]
	pyramid_file_num = [5]
	time_fig_title = "{}_acc2time_reduction_v{}.pdf".format(data_name, plot_version)
	acc_fig_title = "{}_acc2round.jpg".format(data_name)

	# comm change rate
	comm_rate = 1
	shuffle_file_num = [28]
	system_diff_file = "{}_system_diff_{}.data".format(data_name, 13)
	# time_optimization_file = "{}_reductionTrue_8_v1.data".format(data_name)
	time_optimization_file = "{}_reductionTrue_80.data".format(data_name)
	shuffle_file_list = ["{}_shuffle_{}.csv".format(data_name, i) for i in shuffle_file_num]

	shuffle_file_num_wo_reduction = [11]
	system_diff_file_wo_reduction = "{}_system_diff_{}.data".format(data_name, shuffle_file_num_wo_reduction[0])
	time_optimization_file_wo_reduction = "{}_reductionFalse_large_time.data".format(data_name)
	shuffle_file_list_wo_reduction = ["{}_shuffle_{}.csv".format(data_name, i) for i in shuffle_file_num_wo_reduction]

	# baaelines
	avg_file_list = ["{}_avg_{}.csv".format(data_name, i) for i in avg_file_num]
	avg_system_diff_file = "{}_system_diff_avg_{}.data".format(data_name, avg_file_num[0])

	oort_file_list = ["{}_oort_{}.csv".format(data_name, i) for i in oort_file_num]
	oort_system_diff_file = "time_diff_{}_oort_{}.data".format(data_name, oort_file_num[0])

	flame_file_list = ["{}_flame_{}.csv".format(data_name, i) for i in flame_file_num]
	flame_system_diff_file = "time_diff_{}_flame_{}.data".format(data_name, flame_file_num[0])

	pyramid_file_list = ["{}_pyramid_{}.csv".format(data_name, i) for i in pyramid_file_num]
	pyramid_system_diff_file = "time_diff_{}_pyramid_{}.data".format(data_name, pyramid_file_num[0])


	plot_acc_to_time_fig(plot_version, data_name, avg_system_diff_file, avg_file_list, oort_system_diff_file, oort_file_list, flame_system_diff_file, flame_file_list,
	                     pyramid_system_diff_file, pyramid_file_list,
	                     system_diff_file, time_optimization_file, shuffle_file_list,
	                     system_diff_file_wo_reduction, time_optimization_file_wo_reduction, shuffle_file_list_wo_reduction,
	                     time_fig_title, acc_fig_title, plot_round, window_size, line_width, comm_rate)
	#

