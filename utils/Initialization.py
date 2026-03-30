# -*- coding: utf-8 -*-
"""
@Time: 2023/4/24 7:34 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import random
import pickle
import os
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy.stats import entropy
from sklearn.metrics import confusion_matrix

def get_other_conf(conf):
    # obtain n_class
    if conf['type'] == 'cifar10':
        n_class = 10
        device_distribution = 'dir'
        batch_size = 32
    elif conf['type'] == 'femnist':
        n_class = 62
        device_distribution = 'realistic'
        batch_size = 32
    elif conf['type'] == 'shakespeare':
        n_class = 76
        device_distribution = 'realistic'
        batch_size = 32
    elif conf['type'] == 'speech':
        n_class = 35
        batch_size = 32
        device_distribution = 'dir'
    elif conf['type'] == 'har':
        n_class = 5
        device_distribution = 'realistic'
        batch_size = 32
    elif conf['type'] == 'realworld':
        n_class = 8
        device_distribution = 'dir'
        batch_size = 32

    
    if conf['type'] == 'cifar10':
        concentration_user = 100
    elif conf['type'] == 'speech':
        concentration_user = 100
    elif conf['type'] == 'realworld':
        concentration_user = 'dir'
    else:
        concentration_user = 'realistic'


    change_term = conf['record_file_name'].split('/')[-1]
    record_file_name = conf['record_file_name'].replace(change_term, "{}_{}".format(conf['type'], change_term))

    diff_file_name = record_file_name.replace("shuffle", "system_diff").replace("csv", "data")
    avg_diff_file_name = record_file_name.replace("avg", "system_diff_avg").replace("csv", "data")
    client_dict_file_name = record_file_name.replace("shuffle", "client_dict").replace("csv", "data")
    time_optimize_file_name = record_file_name.replace("shuffle", "time_optimization").replace("csv", "data")
    if conf["if_shuffling"] == "true":
        classification_name = record_file_name.replace("shuffle", "classification").replace("csv", "data")
    else:
        classification_name = record_file_name.replace("avg", "classification_avg").replace("csv", "data")
    # print (record_file_name, diff_file_name, client_dict_file_name, time_optimize_file_name, classification_name)
    return n_class, batch_size, device_distribution, concentration_user, record_file_name, diff_file_name, \
           avg_diff_file_name, client_dict_file_name, time_optimize_file_name, classification_name

def get_known_params(conf):
    if conf["type"] == "cifar10":
        size_of_sample = 1024
        size_of_updates = 74624
    elif conf["type"] == "speech":
        size_of_sample = 1088
        size_of_updates = 3008
    elif conf["type"] == "femnist":
        size_of_sample = 704
        size_of_updates = 3008
    elif conf["type"] == "shakespeare":
        size_of_sample = 1032
        size_of_updates = 5248
    elif conf["type"] == "har":
        size_of_sample = 400
        size_of_updates = 3008
    elif conf["type"] == 'realworld':
        size_of_sample = 267 #832
        size_of_updates = 3008

    known_params = [conf['batch_size'], conf['local_epochs'], size_of_sample, size_of_updates]  # 98304 bits means the size of each image
    return known_params

def selection_scheduler(conf):
    print('>>> Selection table: {} out of {} for {} rounds (seed = {})'.format(
        int(conf['no_users'] * conf['selection_rate']),
        conf['no_users'],
        conf['global_epochs'],
        conf['seed']
    ))
    num_selected_user = int(conf['no_users'] * conf['selection_rate'])
    np.random.seed(seed=conf['seed'])
    table = []
    for i in range(conf['global_epochs']):
        table.append(np.random.choice(np.arange(conf['no_users']), size=num_selected_user, replace=False))
    return np.array(table)

def read_client_profile(conf):
    with open('./data/device_info/client_device_capacity', 'rb') as fin:
        # {client_id: [computer, bandwidth]}
        global_client_profile = pickle.load(fin)  ## begin with key=1

    comp = []; comm = []
    for id in range(1, 1 + len(global_client_profile)):
        comp.append(global_client_profile[id]['computation'])
        comm.append(global_client_profile[id]['communication']*conf['comm_reduce_rate'])
    unique_comp = list(set(comp))
    unique_comm = list(set(comm))

    # obtain the max profile for each client
    client_comp_max = []
    if len(unique_comp) > conf['no_models']:
        client_comp_max.extend(random.sample(unique_comp, conf['no_models']))
    else:
        client_comp_max.extend(unique_comp)
        client_comp_max.extend(random.sample(comp, int(conf['no_models'] - len(unique_comp))))

    client_comm_max = []
    if len(unique_comm) > conf['no_models']:
        client_comm_max.extend(random.sample(unique_comm, conf['no_models']))
    else:
        client_comm_max.extend(unique_comm)
        client_comm_max.extend(random.sample(comp, int(conf['no_models'] - len(unique_comm))))

    # client_comp_max = []
    # client_comm_max = []
    # client_comp_max.extend(random.sample(comp, conf['no_models']))
    # client_comm_max.extend(random.sample(comm, conf['no_models']))

    # with open("./{}_comp_v1.data".format(conf['type']), 'wb') as f:
    #     pickle.dump(client_comp_max, f)
    # with open("./{}_comm_v1.data".format(conf['type']), 'wb') as f:
    #     pickle.dump(client_comm_max, f)


    # load computation mobility for each client
    with open('./system_profile/mobility.data', 'rb') as f:
        raw_comp_mobility = pickle.load(f)
    # print (len(comp_mobility)) 92255
    comp_mobility = []
    for m in range(int(conf['no_models'] * conf['global_epochs'] / len(raw_comp_mobility) + 1)):
        comp_mobility.extend(raw_comp_mobility)
    client_comp_mobility = np.array(comp_mobility[:int(conf['no_models'] * conf['global_epochs'])]).reshape(conf['no_models'], conf['global_epochs'])

    # simulate communication mobility for each client
    client_comm_mobility = []
    mean = 1.0; variance = 0.2
    for j in range(conf['no_models']):
        np.random.seed(j)
        gaussian_value_list = []
        for i in range(conf['global_epochs']):
            gaussian_value = np.random.normal(mean, np.sqrt(variance))

            # probability_of_zero = 0.1
            # if np.random.rand() < probability_of_zero:
            #     gaussian_value = 0
            if gaussian_value <= 1:
                gaussian_value = 1
            elif gaussian_value > 2:
                gaussian_value = 2

            gaussian_value_list.append(gaussian_value)
        client_comm_mobility.append(gaussian_value_list)
    client_comm_mobility = np.array(client_comm_mobility).reshape(conf['no_models'], conf['global_epochs'])

    # obtain the client profile table
    if conf['type'] == "cifar10":
        rate = 1 # total params=2236682 6.28MMACs
    elif conf['type'] == "femnist":
        rate = 0.65 # total params=330430 4.02 MMACs
    elif conf['type'] == "shakespeare":
        rate = 0.25
    elif conf['type'] == "speech":
        rate = 0.54  # 3.4 MMACs
    elif conf['type'] == "har":
        rate = 0.2
    elif conf['type'] == 'realworld':
        rate = 0.19

    client_profile_table = []
    for j in range(conf['global_epochs']):
        comp_mobility_current_round = client_comp_mobility[:, j]
        comm_mobility_current_round = client_comm_mobility[:, j]
        client_profile_current_round = {i: {} for i in range(conf['no_models'])}
        for i in range(conf['no_models']):
            client_profile_current_round[i]['computation'] = (client_comp_max[i] * rate) * comp_mobility_current_round[i]

            if conf['comm_mobility'] == "true":
                client_profile_current_round[i]['communication'] = client_comm_max[i] * comm_mobility_current_round[i]
            else:
                client_profile_current_round[i]['communication'] = client_comm_max[i]

        client_profile_table.append(client_profile_current_round)

    global_client_profile = {}
    comp_mobility = []
    client_comp_mobility = []
    return client_profile_table

def client_profile_each_user(candidates_user, client_profile, device_id_for_each_user):
    system_profile_for_each_user = {i: [] for i in candidates_user}
    for user in candidates_user:
        if user == 0:
            devices_id = np.arange(0, device_id_for_each_user[user])
        else:
            devices_id = np.arange(device_id_for_each_user[user - 1], device_id_for_each_user[user])

        for id in devices_id:
            system_profile = client_profile[id]
            system_profile_for_each_user[user].append(system_profile)

    return system_profile_for_each_user

def user_gateway_profile(conf):
    np.random.seed(333)
    if conf['type'] == "cifar10" or conf['type'] == "har" or conf['type'] == 'realworld':
        sample_list = np.random.choice([1, 1], size=conf['no_users'], replace=True)
    else:
        sample_list = np.random.choice([6, 8, 10, 12], size=conf['no_users'], replace=True)
    return sample_list

def calculate_utility_loss(losses):
    loss = 0
    for i in range(len(losses)):
        loss += np.square(losses[i])

    return np.sqrt(loss / len(losses)) * len(losses)

def calculate_cosine_similarity(global_top_layer, local_top_layer):
    global_top_layer = np.array(global_top_layer)
    local_top_layer = np.array(local_top_layer)

    cosine_similarity = np.dot(global_top_layer.flatten(), local_top_layer.flatten()) / \
                        (np.linalg.norm(global_top_layer) * np.linalg.norm(local_top_layer))

    return cosine_similarity

def calculate_JS_div(p, q):
    M = (p + q) / 2
    j_s_div = 0.5 * entropy(p, M, base=2) + 0.5 * entropy(q, M, base=2)
    return j_s_div

def calculate_JS_div_with_data_volume(p, q, data_volume, idx):
    M = (p + q) / 2
    j_s_div = 0.5 * entropy(p, M, base=2) + 0.5 * entropy(q, M, base=2)
    # return (data_volume[idx] / np.sum(data_volume)) * j_s_div
    # return j_s_div / (data_volume[idx] / np.sum(data_volume))
    return 1 - ((data_volume[idx] / np.sum(data_volume)) * np.exp(-j_s_div))

def obtain_candidates(candidates_user, device_id_for_each_user):
    candidates_idx = []
    for user in candidates_user:
        if user == 0:
            candidates_idx.extend([i for i in range(device_id_for_each_user[user])])
        else:
            candidates_idx.extend([i for i in range(device_id_for_each_user[user-1], device_id_for_each_user[user])])
    return candidates_idx

def find_user_idx_with_device_num(device_num, device_id_for_each_user):
    for idx, i in enumerate(device_id_for_each_user):
        if i > device_num:
            target_user_idx = idx
            break

    return target_user_idx

def generate_matrices(n, m):
    matrices = []
    num_list = [1/m for i in range(m)]
    if np.sum(num_list) < 1:
	    num_list[-1] = 1 - np.sum(num_list[:-1])
    for i in range(m):
        matrix = np.array([num_list for i in range(n)])
        matrices.append(matrix)
    return matrices

def normalize_rows_to_one(matrix):
    for i in range(len(matrix)):
        row_sum = np.sum(matrix[i])
        matrix[i] /= row_sum
    return matrix

def obtain_balance_weight_rate(time_each_user):
    time_each_user_tmp = [t for t in time_each_user if t != 0]
    time_mean = np.mean(time_each_user_tmp)

    rate_balance_weight_list = []
    for t in time_each_user:
        if t == 0:
            rate_balance_weight_list.append(1)
        else:
            if time_mean/t > 4:
                rate_balance_weight_list.append(4)
            else:
                rate_balance_weight_list.append(time_mean/t)

    return rate_balance_weight_list

def update_user_time(time_for_all_user, time_each_user, candidates_user):
    for idx, user_id in enumerate(candidates_user):
        time_for_all_user[user_id] = time_each_user[idx]

    return time_for_all_user

def update_info_dict(info_dict, info_for_balance_weight_dict):
    for user_id in info_dict.keys():
        info_for_balance_weight_dict[user_id] = info_dict[user_id]

    return info_for_balance_weight_dict

def plot_confusion_matrix(label_list, pred_list, fig_title):
    conf_matrix = confusion_matrix(label_list, pred_list)
    classes = range(len(conf_matrix))
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    # plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    legend_font = {"family": "Times New Roman", "size": 18}  # 15 -- 18
    axis_font = {"family": "Times New Roman", "size": 18}  # 15 -- 18
    plt.tick_params(labelsize=17)  # 13 -- 17

    plt.ylabel('True label', axis_font)
    plt.xlabel('Predicted label', axis_font)
    labels = plt.gca().get_xticklabels() + plt.gca().get_yticklabels()
    [label.set_fontname('Times New Roman') for label in labels]

    plt.savefig("../figures/{}".format(fig_title))
    # plt.show()