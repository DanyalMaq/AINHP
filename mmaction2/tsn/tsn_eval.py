from mmaction.apis import inference_recognizer, init_recognizer
import os
import csv

config_path = 'tsn.py'
checkpoint_path = 'best_acc_top1_epoch_5.pth'

# build the model from a config file and a checkpoint file
model = init_recognizer(config_path, checkpoint_path, device="cuda:0")

results = []

dir = '/data/test'
for file in sorted(os.listdir(dir)):
    try:
        result = inference_recognizer(model, dir+"/"+file)
        label = result.pred_label.item()
        print(dir+"/"+file, label)
        results.append((dir+"/"+file, label))
    except:
        results.append((dir+"/"+file, "FAIL"))

dir = '/data/val'
for file in sorted(os.listdir(dir)):
    try:
        result = inference_recognizer(model, dir+"/"+file)
        label = result.pred_label.item()
        print(dir+"/"+file, label)
        results.append((dir+"/"+file, label))
    except:
        results.append((dir+"/"+file, "FAIL"))

print(f"Saved {len(results)} results to results.csv")