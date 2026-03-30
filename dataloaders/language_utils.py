# -*- coding: utf-8 -*-
"""
@Time: 2023/10/12 10:22 PM
@Author: Ran Zhu
@Email: ranzhuzr@gmail.com
@IDE: PyCharm
"""
import re
import numpy as np
import json

# ------------------------
# utils for shakespeare dataset

ALL_LETTERS = "\n !\"&'(),-.0123456789:;>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz}"
NUM_LETTERS = len(ALL_LETTERS)

SUB_ALL_LETTERS = " !\"&'(),-.123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz"
SUB_NUM_LETTERS = len(SUB_ALL_LETTERS) # 76


# print(NUM_LETTERS)

def _one_hot(index, size):
	'''returns one-hot vector with given size and value 1 at given index
	'''
	vec = [0 for _ in range(size)]
	vec[int(index)] = 1
	return vec


def letter_to_vec(letter, sub=True):
	'''returns one-hot representation of given letter
	'''
	if sub:
		index = SUB_ALL_LETTERS.find(letter)
	else:
		index = ALL_LETTERS.find(letter)
	return index


def word_to_indices(word, sub=True):
	'''returns a list of character indices

	Args:
		word: string

	Return:
		indices: int list with length len(word)
	'''
	indices = []
	for c in word:
		if sub:
			indices.append(SUB_ALL_LETTERS.find(c))
		else:
			indices.append(ALL_LETTERS.find(c))
	return indices

def list_to_indices(letter_list, sub=True):
	'''returns a list of character indices

	Args:
		letter_list: list

	Return:
		indices: int list with length len(word)
	'''
	indices = []
	for c in letter_list:
		if sub:
			indices.append(SUB_ALL_LETTERS.find(c))
		else:
			indices.append(ALL_LETTERS.find(c))
	return indices