import numpy as np

def read_sensor(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    data = []
    for line in lines:
        if line.startswith('#') or line.startswith('@') or not line.strip(): 
            continue
        parts = line.strip().split(',')
        if len(parts) == 4:
            data.append([float(p) for p in parts])
    return np.array(data)

acc = read_sensor('MobiFall_Dataset_v2.0/sub1/FALLS/BSC/BSC_acc_1_1.txt')
print("Loaded acc shape", acc.shape)
