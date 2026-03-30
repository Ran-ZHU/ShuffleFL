# -*- coding: utf-8 -*-
"""
@Time: 2023/10/6 4:38 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import os
import pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
def plot_mobility(path):
	files_name = os.listdir(path)
	mobility_list = []
	for file in files_name:
		print (file)
		# file = "gps_4338a02baf7ce67c.txt"
		file_path = os.path.join(path, file)
		data = pd.read_csv(file_path, delimiter=',', header=None, names=['Latitude', 'Longitude', 'Date and Time', 'Available Memory', 'Total Memory', 'Upload Rate',
		                                                                 'Download Rate', 'Battery Remain', 'Max CPU Frequency', 'Current CPU Frequency', 'Min CPU Frequency'])
		data['Date and Time'] = pd.to_datetime(data['Date and Time'])
		plt.figure(figsize=(18, 6))
		plt.subplot(3, 2, 1)
		start_timestamp = '2021-12-17 00:00:00'
		end_timestamp = '2021-12-25 23:59:59'
		filtered_data = data[(data['Date and Time'] >= start_timestamp) & (data['Date and Time'] <= end_timestamp)]

		plt.plot(filtered_data['Date and Time'], filtered_data['Available Memory'])
		plt.ylabel("Available Memory")
		plt.title(file)
		plt.xticks([])

		plt.subplot(3, 2, 3)
		plt.plot(filtered_data['Date and Time'], filtered_data['Current CPU Frequency'])
		plt.xticks([])
		plt.ylabel("CPU Frequency")


		plt.subplot(3, 2, 5)
		computing_data = filtered_data['Current CPU Frequency'] * filtered_data['Available Memory']
		max_val = np.max(computing_data)
		min_val = np.min(computing_data)
		normalized_computing_data = [(x - min_val) / (max_val - min_val) for x in computing_data]
		mobility_list.extend(normalized_computing_data)
		plt.plot(filtered_data['Date and Time'], normalized_computing_data)
		plt.ylabel("Comp Mobility")
		plt.xticks(rotation=45)

		plt.subplot(3, 2, 2)
		plt.plot(filtered_data['Date and Time'], filtered_data['Upload Rate'])
		plt.xticks([])
		plt.ylabel("Upload Rate")

		plt.subplot(3, 2, 4)
		plt.plot(filtered_data['Date and Time'], filtered_data['Download Rate'])
		plt.xticks([])
		plt.ylabel("Download Rate")

		plt.subplot(3, 2, 6)
		rate_data = filtered_data['Upload Rate'] * filtered_data['Download Rate']
		max_val = np.max(rate_data)
		min_val = np.min(rate_data)
		normalized_rate_data = [(x - min_val) / (max_val - min_val) for x in rate_data]
		plt.plot(filtered_data['Date and Time'], normalized_rate_data)
		plt.ylabel("Comm Mobility")


		# plt.show()
		print("Sampling points:", len(computing_data))
		plt.savefig('./figs/{}.png'.format(file.split('.')[0]))
	with open(os.path.join('./mobility.data'), 'wb') as f:
		pickle.dump(np.array(mobility_list), f)

def plot_client_profile():
    with open('../data/device_info/client_device_capacity', 'rb') as fin:
        # {client_id: [computer, bandwidth]}
        global_client_profile = pickle.load(fin)  ## begin with key=1
    comp = []
    comm = []
    for id in range(1, 1+len(global_client_profile)):
        comp.append(global_client_profile[id]['computation'])
        comm.append(global_client_profile[id]['communication'])
    unique_comp = list(set(comp))
    unique_comm = list(set(comm))
    norm_unique_comp = [(i - np.min(unique_comp)) / (np.max(unique_comp) - np.min(unique_comp)) for i in unique_comp]
    norm_unique_comm = [(i - np.min(unique_comm)) / (np.max(unique_comm) - np.min(unique_comm)) for i in unique_comm]
    print ("Different samples: Comm has {} | Comp has {}".format(len(unique_comm), len(unique_comp))) # 468 comm, 72 comp

    num_to_count_comp = []
    num_to_count_comm = []
    for i in unique_comp:
        num_to_count_comp.append(comp.count(i))
    print(num_to_count_comp)
    for j in unique_comm:
        num_to_count_comm.append(comm.count(j))
    print(num_to_count_comm)

    # plot CDF figure
    plt.figure(figsize=(8, 7))
    ecdf_comp = sm.distributions.ECDF(np.array(comp))
    x_comp = np.linspace(np.min(comp), np.max(comp))
    y_comp = ecdf_comp(x_comp)
    plt.subplot(2, 2, 1)
    plt.step(x_comp, y_comp)
    plt.xlabel("Inference Latency (ms)")
    plt.ylabel("CDF Across Devices")

    ecdf_comm = sm.distributions.ECDF(np.array(comm)/1024)
    x_comm = np.linspace(np.min(comm)/1024, np.max(comm)/1024)
    y_comm = ecdf_comm(x_comm)
    plt.subplot(2, 2, 2)
    plt.step(x_comm, y_comm)
    # plt.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    plt.xlabel("Network Bandwidth (Mbps)")
    plt.ylabel("CDF Across Devices")
    print (">>>>>>>")

    unique_ecdf_comp = sm.distributions.ECDF(np.array(unique_comp))
    unique_x_comp = np.linspace(np.min(unique_comp), np.max(unique_comp))
    unique_y_comp = unique_ecdf_comp(unique_x_comp)
    plt.subplot(2, 2, 3)
    plt.step(unique_x_comp, unique_y_comp)
    plt.xlabel("Unique Comp.")
    plt.ylabel("CDF Across Devices")

    unique_ecdf_comm = sm.distributions.ECDF(np.array(unique_comm)/1024)
    unique_x_comm = np.linspace(np.min(unique_comm)/1024, np.max(unique_comm)/1024)
    unique_y_comm = unique_ecdf_comm(unique_x_comm)
    plt.subplot(2, 2, 4)
    plt.step(unique_x_comm, unique_y_comm)
    # plt.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    plt.xlabel("Unique Comm.")
    plt.ylabel("CDF Across Devices")
    # print(">>>>>>>")
    #
    # norm_ecdf_comp = sm.distributions.ECDF(np.array(norm_unique_comp))
    # norm_x_comp = np.linspace(np.min(norm_unique_comp), np.max(norm_unique_comp))
    # norm_y_comp = norm_ecdf_comp(norm_x_comp)
    # plt.subplot(3, 2, 5)
    # plt.step(norm_x_comp, norm_y_comp)
    # plt.xlabel("Normalized Comp.")
    # plt.ylabel("CDF Across Devices")
    #
    # norm_ecdf_comm = sm.distributions.ECDF(np.array(norm_unique_comm))
    # norm_x_comm = np.linspace(np.min(norm_unique_comm), np.max(norm_unique_comm))
    # norm_y_comm = norm_ecdf_comm(norm_x_comm)
    # plt.subplot(3, 2, 6)
    # plt.step(norm_x_comm, norm_y_comm)
    # plt.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    # plt.xlabel("Normalized Comm.")
    # plt.ylabel("CDF Across Devices")

    plt.show()

def plot_mobility_for_paper(path):
	files_name = os.listdir(path)
	mobility_list = []
	for file in files_name:
		# print (file)
		font = {"family": "Times New Roman", "size": 12}
		file = "gps_4338a02baf7ce67c.txt"
		file_path = os.path.join(path, file)
		data = pd.read_csv(file_path, delimiter=',', header=None, names=['Latitude', 'Longitude', 'Date and Time', 'Available Memory', 'Total Memory', 'Upload Rate',
		                                                                 'Download Rate', 'Battery Remain', 'Max CPU Frequency', 'Current CPU Frequency', 'Min CPU Frequency'])
		data['Date and Time'] = pd.to_datetime(data['Date and Time'])
		start_timestamp = '2021-12-25 00:00:00'
		end_timestamp = '2021-12-25 23:59:59'
		filtered_data = data[(data['Date and Time'] >= start_timestamp) & (data['Date and Time'] <= end_timestamp)]
		computing_data = filtered_data['Current CPU Frequency'] * filtered_data['Available Memory']
		max_val = np.max(computing_data)
		min_val = np.min(computing_data)
		normalized_computing_data = [(x - min_val) / (max_val - min_val) for x in computing_data]
		mobility_list.extend(normalized_computing_data)
		fig, ax = plt.subplots(figsize=(18, 4))
		plt.plot(filtered_data['Date and Time'], normalized_computing_data)
		plt.ylabel("Percentage of Computing Resource Available", font)
		plt.xticks(rotation=45)
		# ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
		labels = plt.gca().get_xticklabels() + plt.gca().get_yticklabels()
		plt.tick_params(labelsize=12)
		[label.set_fontname('Times New Roman') for label in labels]
		plt.show()
		break
		# print("Sampling points:", len(computing_data))
		# plt.savefig('../system_profile/figs/{}.png'.format(file.split('.')[0]))
	# with open(os.path.join('../system_profile/mobility.data'), 'wb') as f:
	# 	pickle.dump(np.array(mobility_list), f)

if __name__ == '__main__':
	path = "./ContextFL_dataset/"
	# plot_mobility_for_paper(path)

	# plot_mobility(path)

	plot_client_profile()