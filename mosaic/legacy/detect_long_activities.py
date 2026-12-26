"""Research preprocessing; called by the public runner in an isolated output folder."""
from datetime import datetime
import glob
import pandas as pd
import os
sensor_directory = 'lara/'
compute_directory = 'lara_compute/'
fmt = '%Y-%m-%d %H:%M:%S.%f'

def write_macro_file(in_file, start_time, start_index, end_index, activity, subject):
    out_file = open(compute_directory + subject + '/macro_' + in_file.split('/')[-1].split('.')[0] + '_' + start_time + '.csv', 'w+')
    sensor_file = pd.read_csv(in_file, dtype=str)
    annotation_file = pd.read_csv(sensor_directory + subject + '/' + in_file.split('/')[-1].split('.')[0] + '_labels.csv', dtype=str)
    out_file.write('Time,LA_AccelerometerX,LA_AccelerometerY,LA_AccelerometerZ,LL_AccelerometerX,LL_AccelerometerY,LL_AccelerometerZ,N_AccelerometerX,N_AccelerometerY,N_AccelerometerZ,RA_AccelerometerX,RA_AccelerometerY,RA_AccelerometerZ,RL_AccelerometerX,RL_AccelerometerY,RL_AccelerometerZ,Class,I-A_GaitCycle,I-B_Step,I-C_StandingStill,II-A_Upwards,II-B_Centred,II-C_Downwards,II-D_NoIntentionalMotion,II-E_TorsoRotation,III-A_Right,III-B_Left,III-C_NoArms\n')
    for i, time in enumerate(sensor_file['Time']):
        if i >= start_index and i <= end_index:
            out_file.write(time + ',' + sensor_file['LA_AccelerometerX'][i] + ',' + sensor_file['LA_AccelerometerY'][i] + ',' + sensor_file['LA_AccelerometerZ'][i] + ',' + sensor_file['LL_AccelerometerX'][i] + ',' + sensor_file['LL_AccelerometerY'][i] + ',' + sensor_file['LL_AccelerometerZ'][i] + ',' + sensor_file['N_AccelerometerX'][i] + ',' + sensor_file['N_AccelerometerY'][i] + ',' + sensor_file['N_AccelerometerZ'][i] + ',' + sensor_file['RA_AccelerometerX'][i] + ',' + sensor_file['RA_AccelerometerY'][i] + ',' + sensor_file['RA_AccelerometerZ'][i] + ',' + sensor_file['RL_AccelerometerX'][i] + ',' + sensor_file['RL_AccelerometerY'][i] + ',' + sensor_file['RL_AccelerometerZ'][i] + ',' + activity + ',' + annotation_file['I-A_GaitCycle'][i] + ',' + annotation_file['I-B_Step'][i] + ',' + annotation_file['I-C_StandingStill'][i] + ',' + annotation_file['II-A_Upwards'][i] + ',' + annotation_file['II-B_Centred'][i] + ',' + annotation_file['II-C_Downwards'][i] + ',' + annotation_file['II-D_NoIntentionalMotion'][i] + ',' + annotation_file['II-E_TorsoRotation'][i] + ',' + annotation_file['III-A_Right'][i] + ',' + annotation_file['III-B_Left'][i] + ',' + annotation_file['III-C_NoArms'][i] + '\n')
    out_file.close()

def write_train_file(in_file, out_file, start_index, end_index, activity, subject):
    sensor_file = pd.read_csv(in_file, dtype=str)
    annotation_file = pd.read_csv(sensor_directory + subject + '/' + in_file.split('/')[-1].split('.')[0] + '_labels.csv', dtype=str)
    for i, time in enumerate(sensor_file['Time']):
        if i >= start_index and i <= end_index:
            out_file.write(time + ',' + sensor_file['LA_AccelerometerX'][i] + ',' + sensor_file['LA_AccelerometerY'][i] + ',' + sensor_file['LA_AccelerometerZ'][i] + ',' + sensor_file['LL_AccelerometerX'][i] + ',' + sensor_file['LL_AccelerometerY'][i] + ',' + sensor_file['LL_AccelerometerZ'][i] + ',' + sensor_file['N_AccelerometerX'][i] + ',' + sensor_file['N_AccelerometerY'][i] + ',' + sensor_file['N_AccelerometerZ'][i] + ',' + sensor_file['RA_AccelerometerX'][i] + ',' + sensor_file['RA_AccelerometerY'][i] + ',' + sensor_file['RA_AccelerometerZ'][i] + ',' + sensor_file['RL_AccelerometerX'][i] + ',' + sensor_file['RL_AccelerometerY'][i] + ',' + sensor_file['RL_AccelerometerZ'][i] + ',' + activity + ',' + annotation_file['I-A_GaitCycle'][i] + ',' + annotation_file['I-B_Step'][i] + ',' + annotation_file['I-C_StandingStill'][i] + ',' + annotation_file['II-A_Upwards'][i] + ',' + annotation_file['II-B_Centred'][i] + ',' + annotation_file['II-C_Downwards'][i] + ',' + annotation_file['II-D_NoIntentionalMotion'][i] + ',' + annotation_file['II-E_TorsoRotation'][i] + ',' + annotation_file['III-A_Right'][i] + ',' + annotation_file['III-B_Left'][i] + ',' + annotation_file['III-C_NoArms'][i] + '\n')

def detect_long_activities(subject, threshold=10):
    sensor_files = glob.glob(sensor_directory + subject + '/' + '*.csv')
    for file in sensor_files:
        if file.find('_labels', 0, len(file)) == -1:
            count_macro = 0
            annotation_file = sensor_directory + subject + '/' + file.split('/')[-1].split('.')[0] + '_labels.csv'
            annotation_data = pd.read_csv(annotation_file)
            sensor_data = pd.read_csv(file)
            temp_time = ''
            temp_label = ''
            temp_start = 0
            train_file = open(compute_directory + subject + '/' + file.split('/')[-1].split('.')[0] + '_training.csv', 'w+')
            train_file.write('Time,LA_AccelerometerX,LA_AccelerometerY,LA_AccelerometerZ,LL_AccelerometerX,LL_AccelerometerY,LL_AccelerometerZ,N_AccelerometerX,N_AccelerometerY,N_AccelerometerZ,RA_AccelerometerX,RA_AccelerometerY,RA_AccelerometerZ,RL_AccelerometerX,RL_AccelerometerY,RL_AccelerometerZ,Class,I-A_GaitCycle,I-B_Step,I-C_StandingStill,II-A_Upwards,II-B_Centred,II-C_Downwards,II-D_NoIntentionalMotion,II-E_TorsoRotation,III-A_Right,III-B_Left,III-C_NoArms\n')
            for i, label in enumerate(annotation_data['Class']):
                time = sensor_data['Time'][i]
                if temp_label == '' and temp_time == '':
                    temp_time = time
                    temp_label = label
                    temp_start = i
                if not label == temp_label:
                    diff = (datetime.strptime(time, fmt) - datetime.strptime(temp_time, fmt)).total_seconds()
                    if diff > threshold:
                        count_macro += 1
                        write_macro_file(file, temp_time, temp_start, i - 1, str(temp_label), subject)
                    else:
                        write_train_file(file, train_file, temp_start, i - 1, str(temp_label), subject)
                    temp_label = label
                    temp_start = i
                    temp_time = time
            diff = (datetime.strptime(time, fmt) - datetime.strptime(temp_time, fmt)).total_seconds()
            if diff > threshold:
                count_macro += 1
                write_macro_file(file, temp_time, temp_start, i - 1, str(temp_label), subject)
            else:
                write_train_file(file, train_file, temp_start, i - 1, str(temp_label), subject)
            train_file.close()
