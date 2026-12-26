"""Research preprocessing; called by the public runner in an isolated output folder."""
import glob
import numpy as np
import pandas as pd
import os
sensor_directory = 'lara_compute/'
annotation_directory = 'grnd_truth/'

def create_grnd_truth(subject):
    macro_files = glob.glob(sensor_directory + subject + '/macro*.csv')
    for file in macro_files:
        sensor_file = pd.read_csv(file)
        annotation_file = open(annotation_directory + subject + '/' + file.split('/')[-1].replace('.csv', '')[6:] + '.csv', 'w+')
        annotation_file.write('start,end,I-A_GaitCycle,I-B_Step,I-C_StandingStill,II-A_Upwards,II-B_Centred,II-C_Downwards,II-D_NoIntentionalMotion,II-E_TorsoRotation,III-A_Right,III-B_Left,III-C_NoArms\n')
        attr_cols = sensor_file.columns[17:]
        attr_data = np.asanyarray(sensor_file[attr_cols])
        temp_attr = []
        temp_time = ''
        for i, time in enumerate(sensor_file['Time']):
            if temp_time == '' and len(temp_attr) == 0:
                temp_time = time
                for ele in attr_data[i]:
                    temp_attr.append(ele)
            elif not temp_attr == np.asarray(attr_data[i]).tolist():
                assert len(attr_cols) == len(temp_attr)
                out_str = ''
                out_str = temp_time + ',' + time + ','
                for ele in temp_attr:
                    out_str += str(ele) + ','
                annotation_file.write(out_str[:-1] + '\n')
                temp_time = time
                temp_attr = []
                for ele in attr_data[i]:
                    temp_attr.append(ele)
        out_str = ''
        out_str = temp_time + ',' + time + ','
        for ele in temp_attr:
            out_str += str(ele) + ','
        annotation_file.write(out_str[:-1] + '\n')
        annotation_file.close()
