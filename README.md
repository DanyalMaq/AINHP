# AINHP

## Data Processing

Given a directory structure of the form:
```
Data/
└── ID/
    ├── Excel/
    └── Video/
```

the `data_processing` folder contains code that converts this data into a format suitable for use with [MMAction2](https://github.com/open-mmlab/mmaction2) and [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) for both training and evaluation.

## Setup

Follow the official documentation to set up [MMAction2](https://github.com/open-mmlab/mmaction2) and [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory). Once set up, use the created directory as the data root for both libraries.

## Training

Example training scripts for the models described in our paper are provided under the `mmaction2/` and `llamafactory/` directories. After completing setup, these scripts can be run directly.