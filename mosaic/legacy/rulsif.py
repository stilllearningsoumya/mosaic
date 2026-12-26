"""RuLSIF source protocol with explicit pinned-library settings."""
from densratio import densratio
import glob
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
np.random.seed(42)

WINDOW_SAMPLES = 50
ALPHA = 0.01
SEARCH_GRID = 10 ** np.linspace(-3, 9, 13)
KERNEL_NUM = 100
OUTLIER_STD_MULTIPLIER = 2
WELCH_THRESHOLD = 0.05
KMEANS_PARAMETERS = dict(n_clusters=2, init='k-means++', n_init=1,
                         random_state=0, max_iter=300, tol=1e-4,
                         algorithm='lloyd')


def configuration():
    """Resolved settings, including defaults of the pinned dependencies."""
    return dict(seed=42, window_samples=WINDOW_SAMPLES, stride_samples=WINDOW_SAMPLES,
                alpha=ALPHA, sigma_range=SEARCH_GRID.tolist(),
                lambda_range=SEARCH_GRID.tolist(), kernel_num=KERNEL_NUM,
                outlier_standard_deviations=OUTLIER_STD_MULTIPLIER,
                kmeans=KMEANS_PARAMETERS.copy(), welch_threshold=WELCH_THRESHOLD,
                welch_equal_var=False, welch_alternative='two-sided',
                traversal='sorted subjects, then sorted activity filenames',
                interval_emission='finite Welch p-value strictly below threshold',
                score='abs(forward alpha_PE) + abs(reverse alpha_PE)')

def detect_outlier(data):
    data_mean, data_std = (np.mean(data), np.std(data))
    cut_off = data_std * OUTLIER_STD_MULTIPLIER
    upper = data_mean + cut_off
    upper_outliers = [x for x in data if x > upper]
    lower = data_mean - cut_off
    lower_outliers = [x for x in data if x < lower]
    return (upper_outliers, lower_outliers)

def get_test_label(filename):
    return filename.split('/')[-1].replace('.csv', '')[6:]

def create_windowed_data(directory, file, changed_scores, outlier_scores):
    in_file = pd.read_csv(file)
    out_file = open(directory + file.split('/')[-1].replace('.csv', '')[:-8] + '_changedwindowed_rulsif.csv', 'w+')
    out_file.write('start,end\n')
    start_time = ''
    for i in range(len(in_file['score'])):
        if start_time == '':
            start_time = in_file['start'][i]
        if in_file['score'][i] in changed_scores or in_file['score'][i] in outlier_scores:
            out_file.write(start_time + ',' + in_file['boundary'][i] + '\n')
            start_time = in_file['boundary'][i]
    out_file.write(start_time + ',' + in_file['end'][i] + '\n')
    out_file.flush()
    out_file.close()

def check_micro_presence(subject):
    sensor_directory = 'lara_compute/' + subject + '/'
    change_score_files = sorted(glob.glob(sensor_directory + '*_changes.csv'))
    out_file = open(sensor_directory + 'change_score_log.csv', 'w+')
    out_file.write('label,tstat,pvalue\n')
    for file in change_score_files:
        in_file = pd.read_csv(file)
        upper_outliers, lower_outliers = detect_outlier(in_file['score'])
        if len(upper_outliers) > 0:
            val_min = min(upper_outliers)
            not_outlier_cond = in_file['score'] < val_min
            in_file = in_file[not_outlier_cond]
        if len(lower_outliers) > 0:
            val_max = max(lower_outliers)
            not_outlier_cond = in_file['score'] > val_max
            in_file = in_file[not_outlier_cond]
        data = np.asarray(in_file['score'])
        data = data.reshape(-1, 1)
        kmeans = KMeans(**KMEANS_PARAMETERS).fit(data)
        pos = np.argmax(kmeans.cluster_centers_)
        change = []
        same = []
        for i in range(len(data)):
            if kmeans.labels_[i] == pos:
                change.append(data[i])
            else:
                same.append(data[i])
        result = stats.ttest_ind(change, same, equal_var=False, alternative='two-sided', nan_policy='propagate')
        out_file.write(file.split('/')[-1].replace('.csv', '')[:-8] + ',' + str(result.statistic[0]) + ',' + str(result.pvalue[0]) + '\n')
        if np.isfinite(result.pvalue[0]) and result.pvalue[0] < WELCH_THRESHOLD:
            create_windowed_data(sensor_directory, file, change, upper_outliers)
    out_file.flush()
    out_file.close()
'window_size = 100 means a window of 1s time\nduration'

def calculate_imu_changes(subject, window_size=WINDOW_SAMPLES):
    sensor_directory = 'lara_compute/' + subject + '/'
    imu_test_files = sorted(glob.glob(sensor_directory + 'macro*.csv'))
    for files in imu_test_files:
        in_file = pd.read_csv(files)
        data = in_file[['LA_AccelerometerX', 'LA_AccelerometerY', 'LA_AccelerometerZ', 'LL_AccelerometerX', 'LL_AccelerometerY', 'LL_AccelerometerZ', 'N_AccelerometerX', 'N_AccelerometerY', 'N_AccelerometerZ', 'RA_AccelerometerX', 'RA_AccelerometerY', 'RA_AccelerometerZ', 'RL_AccelerometerX', 'RL_AccelerometerY', 'RL_AccelerometerZ']]
        data = np.asanyarray(data)
        alpha = ALPHA
        out_file_name = get_test_label(files)
        out_file = open(sensor_directory + out_file_name + '_changes.csv', 'w+')
        out_file.write('start,boundary,end,score\n')
        for i in range(0, len(data) - 2 * window_size, window_size):
            x = data[i:i + window_size, :]
            y = data[i + window_size:i + 2 * window_size, :]
            densratio_obj = densratio(x, y, alpha=alpha, sigma_range=SEARCH_GRID,
                                     lambda_range=SEARCH_GRID, kernel_num=KERNEL_NUM, verbose=False)
            score_x_y = float(densratio_obj.alpha_PE)
            densratio_obj = densratio(y, x, alpha=alpha, sigma_range=SEARCH_GRID,
                                     lambda_range=SEARCH_GRID, kernel_num=KERNEL_NUM, verbose=False)
            score_y_x = float(densratio_obj.alpha_PE)
            'Total change point score = score_x_y + score_y_x -- Taking absolute'
            out_file.write(str(in_file['Time'][i]) + ',' + str(in_file['Time'][i + window_size]) + ',' + str(in_file['Time'][i + 2 * window_size]) + ',' + str(abs(score_x_y) + abs(score_y_x)) + '\n')
            out_file.flush()
        out_file.close()
