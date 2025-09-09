import os
import mne
from mne.datasets import eegbci

def load_subject_data(subject, runs):
    """
    Loads and concatenates EEG data for a given subject and runs.
    """
    data_path = os.path.join('..', 'data')
    fnames = eegbci.load_data(subject, runs, path=data_path, update_path=True, verbose=False)
    raw_files = [mne.io.read_raw_edf(f, preload=True, verbose='WARNING') for f in fnames]
    raw = mne.concatenate_raws(raw_files, verbose='WARNING')
    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage('standard_1020')
    raw.set_montage(montage)
    return raw
