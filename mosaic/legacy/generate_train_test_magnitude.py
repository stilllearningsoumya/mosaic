"""Research preprocessing; called by the public runner in an isolated output folder."""
from datetime import datetime
import glob
import numpy as np
import pandas as pd
from shutil import copyfile
np.random.seed(42)

def is_time_included(start, end, time):
    fmt = '%Y-%m-%d %H:%M:%S.%f'
    start = datetime.strptime(start, fmt)
    end = datetime.strptime(end, fmt)
    time = datetime.strptime(time, fmt)
    if time >= start and time <= end:
        return True
    return False

def generate_train_file(subject):
    parent_directory = 'lara_compute/' + subject + '/'
    training_files = glob.glob(parent_directory + '*_training.csv')
    for file in training_files:
        new_file_path = 'lara_compute/' + subject + '/final_training_' + file.split('/')[-1].replace('_training.csv', '') + '.csv'
        out_file = open(new_file_path, 'w+')
        out_file.write('mag1,mag2,mag3,mag4,mag5,time,Class,I-A_GaitCycle,I-B_Step,I-C_StandingStill,II-A_Upwards,II-B_Centred,II-C_Downwards,II-D_NoIntentionalMotion,II-E_TorsoRotation,III-A_Right,III-B_Left,III-C_NoArms\n')
        in_file = pd.read_csv(file)
        for i in range(len(in_file['Time'])):
            mag1 = (in_file['LA_AccelerometerX'][i] ** 2 + in_file['LA_AccelerometerY'][i] ** 2 + in_file['LA_AccelerometerZ'][i] ** 2) ** 0.5
            mag2 = (in_file['LL_AccelerometerX'][i] ** 2 + in_file['LL_AccelerometerY'][i] ** 2 + in_file['LL_AccelerometerZ'][i] ** 2) ** 0.5
            mag3 = (in_file['N_AccelerometerX'][i] ** 2 + in_file['N_AccelerometerY'][i] ** 2 + in_file['N_AccelerometerZ'][i] ** 2) ** 0.5
            mag4 = (in_file['RA_AccelerometerX'][i] ** 2 + in_file['RA_AccelerometerY'][i] ** 2 + in_file['RA_AccelerometerZ'][i] ** 2) ** 0.5
            mag5 = (in_file['RL_AccelerometerX'][i] ** 2 + in_file['RL_AccelerometerY'][i] ** 2 + in_file['RL_AccelerometerZ'][i] ** 2) ** 0.5
            out_str = str(mag1) + ',' + str(mag2) + ',' + str(mag3) + ',' + str(mag4) + ',' + str(mag5) + ',' + in_file['Time'][i] + ','
            for cols in in_file.columns[16:]:
                out_str += str(in_file[cols][i]) + ','
            out_file.write(out_str[:-1] + '\n')
    out_file.flush()
    out_file.close()

def generate_test_file(subject):
    parent_directory = 'lara_compute/' + subject + '/'
    change_directory = 'lara_compute/' + subject + '/'
    macro_data_files = glob.glob(parent_directory + 'macro_*.csv')
    for file in macro_data_files:
        sensor_file = pd.read_csv(file)
        window_file = pd.read_csv(change_directory + file.split('/')[-1][6:].replace('.csv', '') + '_changedwindowed_klcpd.csv')
        out_file = open(change_directory + file.split('/')[-1][6:].replace('.csv', '') + '_final_test.csv', 'w+')
        out_file.write('start,end,mag1,mag2,mag3,mag4,mag5\n')
        for j in range(len(window_file['start'])):
            data = []
            for k in range(len(sensor_file['Time'])):
                if is_time_included(window_file['start'][j], window_file['end'][j], sensor_file['Time'][k]):
                    temp = []
                    mag1 = (sensor_file['LA_AccelerometerX'][k] ** 2 + sensor_file['LA_AccelerometerY'][k] ** 2 + sensor_file['LA_AccelerometerZ'][k] ** 2) ** 0.5
                    mag2 = (sensor_file['LL_AccelerometerX'][k] ** 2 + sensor_file['LL_AccelerometerY'][k] ** 2 + sensor_file['LL_AccelerometerZ'][k] ** 2) ** 0.5
                    mag3 = (sensor_file['N_AccelerometerX'][k] ** 2 + sensor_file['N_AccelerometerY'][k] ** 2 + sensor_file['N_AccelerometerZ'][k] ** 2) ** 0.5
                    mag4 = (sensor_file['RA_AccelerometerX'][k] ** 2 + sensor_file['RA_AccelerometerY'][k] ** 2 + sensor_file['RA_AccelerometerZ'][k] ** 2) ** 0.5
                    mag5 = (sensor_file['RL_AccelerometerX'][k] ** 2 + sensor_file['RL_AccelerometerY'][k] ** 2 + sensor_file['RL_AccelerometerZ'][k] ** 2) ** 0.5
                    temp = [mag1, mag2, mag3, mag4, mag5]
                    data.append(temp)
            out_file.write(window_file['start'][j] + ',' + window_file['end'][j] + ',')
            data = np.mean(data, axis=0)
            string = ''
            for elems in data:
                string += str(elems) + ','
            out_file.write(string[:-1] + '\n')
        out_file.flush()
        out_file.close()
