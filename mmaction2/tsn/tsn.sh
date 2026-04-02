#!/bin/bash
echo "Hello CHTC from Job $1 running on `hostname`"

# untar the test and training data
cp /staging/dmaqbool/data.tar.gz ./
tar zxf data.tar.gz
rm data.tar.gz

#tar zxf result_tsn.tar.gz
#pip uninstall pytorchvideo
#pip install "git+https://github.com/facebookresearch/pytorchvideo.git"

# Set new torch home
mkdir torch_cache
export TORCH_HOME=./torch_cache
ls

# run code
python train.py tsn.py
#python tsn_eval.py
#nvidia-smi

# remove the data directory
rm -r ./monkey_data_processed
tar -cvzf result_tsn.tar.gz ./work_dirs
rm -r ./work_dirs
rm -r ./torch_cache