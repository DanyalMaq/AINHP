#!/bin/bash
echo "Hello CHTC from Job $1 running on `hostname`"

# untar the test and training data
# cp /staging/dmaqbool/annotations.tar.gz ./
cp /staging/dmaqbool/data.tar.gz ./
tar zxf data.tar.gz
rm data.tar.gz
# tar zxf annotations.tar.gz
# mv annotations monkey_data_binary/
#tar zxf result_uniformer.tar.gz
#pip uninstall pytorchvideo
#pip install "git+https://github.com/facebookresearch/pytorchvideo.git"

# Set new torch home
mkdir torch_cache
export TORCH_HOME=./torch_cache
ls

# run code
python train.py uniformer.py
#python uniformer_eval.py
#nvidia-smi

# remove the data directory
rm -r ./monkey_data_processed
# rm annotations.tar.gz
tar -cvzf result_uniformer.tar.gz ./work_dirs
rm -r ./work_dirs
rm -r ./torch_cache
