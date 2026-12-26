"""Feature order and published experiment settings."""

SUBJECTS = tuple(f'S{i:02d}' for i in range(7, 15))
SCENARIOS = ('L01', 'L02', 'L03')
# Explicit longest-recording choices preserve ties in the published split.
PAPER_RECORDINGS = (
    'L01_S07_R01', 'L02_S07_R16', 'L03_S07_R23',
    'L02_S08_R10', 'L03_S08_R27',
    'L01_S09_R01', 'L02_S09_R06', 'L03_S09_R28',
    'L01_S10_R02', 'L02_S10_R07', 'L03_S10_R20',
    'L01_S11_R02', 'L02_S11_R09',
    'L02_S12_R15', 'L03_S12_R25',
    'L01_S13_R02', 'L02_S13_R10', 'L03_S13_R28',
    'L01_S14_R02', 'L02_S14_R08', 'L03_S14_R21',
)
SENSOR_COLUMNS = tuple(f'{body}_Accelerometer{axis}'
                       for body in ('LA', 'LL', 'N', 'RA', 'RL')
                       for axis in ('X', 'Y', 'Z'))
ATTRIBUTES = ('I-A_GaitCycle', 'I-B_Step', 'I-C_StandingStill',
              'II-A_Upwards', 'II-B_Centred', 'II-C_Downwards',
              'II-D_NoIntentionalMotion', 'II-E_TorsoRotation',
              'III-A_Right', 'III-B_Left', 'III-C_NoArms')
MAGNITUDES = tuple(f'mag{i}' for i in range(1, 6))
TIME_FORMAT = '%Y-%m-%d %H:%M:%S.%f'

