# ShuffleFL: Addressing Heterogeneity in Multi-Device Federated Learning


This repository is the official implementation of "ShuffleFL: Addressing Heterogeneity in Multi-Device Federated Learning".



## Requirements

To install requirements：

```
pip install -r requirements.txt
```



## Dataset supported

All the datasets should be downloaded in "./data/"
```
Cifar10
FEMNIST
Shakespeare
Google Speech
HARBox
```

## Training

To train the model with non-IID dataset in this paper, run the command:
```
python main.py 
```

## Parameters

The configuration information can be found in [conf.json](./utils/conf.json)

| Parameter                      | Description                                 |
| -------------------------- | ---------------------------------- |
| `if_shuffling`|     whether using ShuffleFL|
| ` load_client_dict`|     whether loading the stored client dict|
| ` type`|      dataset to use |
| ` model_name`|      model architecture|
| `comm_mobility`|     whether using dynamic communication capacity|
| ` comm_reduce_rate`|     the coefficient of varying communication capacities|
| ` no_users`|     number of users|
| ` no_models`|   number of devices|
| ` balance_weight`|      the coefficient [\alpha] to scale the data imbalance term|
| ` selection_rate`|      the ratio of users selected in each communication round|
| ` concentration_device`|     the concentration parameter of the Dirichlet distribution for non-IID partition among devices|
| ` global_epochs`|     number of global epochs|
| `local_epochs`|     number of local repochs|
| ` lr`|      learning rate|
| ` seed`|     The seed to generate the user candiadate involved in each round|
