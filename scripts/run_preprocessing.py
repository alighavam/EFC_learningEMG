'''Re-run preprocessing for every subject (same code as preprocessing.ipynb).'''
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd
from utils import preprocess as pp

subjects = [int(a) for a in sys.argv[1:]] or list(range(100, 107))
trial_map = pd.read_csv(os.path.join(pp.ANALYSIS, 'emg_trial_map.csv'))
for sn in subjects:
    pp.preprocess_subject(sn, trial_map)
group = pd.concat([pd.read_csv(os.path.join(pp.ANALYSIS, f's{sn}.csv')) for sn in range(100, 107)
                   if os.path.exists(os.path.join(pp.ANALYSIS, f's{sn}.csv'))], ignore_index=True)
group.to_csv(os.path.join(pp.ANALYSIS, 'group.csv'), index=False)
print('group.csv', group.shape)
