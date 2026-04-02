#!/bin/bash
echo "Hello CHTC from Job $1 running on `hostname`"
nvidia-smi

# untar the test and training data
cp /staging/dmaqbool/data.tar.gz ./
tar zxf data.tar.gz
rm data.tar.gz
#tar zxf result_uniformer.tar.gz
#pip uninstall pytorchvideo
#pip install "git+https://github.com/facebookresearch/pytorchvideo.git"

# Set new torch home
mkdir torch_cache
export TORCH_HOME=./torch_cache
ls

# run code
python train.py slowfast.py
#python uniformer_eval.py
#nvidia-smi

# remove the data directory
rm -r ./monkey_data_processed
tar -cvzf result_frozen.tar.gz ./work_dirs
rm -r ./work_dirs
rm -r ./torch_cache

# docker run --rm \
#   --net=host --shm-size="64g" --cap-add=SYS_ADMIN \
#   --gpus '"device=2,3"' \
#   -v /home/dxm060/hf_models:/models \
#   -v "$(pwd)":/workspace \
#   dmaqbool/medagentverl:latest \
#   bash langgraph_agent/example/test.sh

# docker run --rm -it \
#     --net=host --shm-size="64g" --cap-add=SYS_ADMIN \
#     --gpus all \
#     -v /home/dxm060/monkeys/review/monkey_data_processed:/data \
#     -v /home/dxm060/monkeys/review/mmaction/slowfast:/slowfast \
#     dannymaq/mmaction:v6-nano