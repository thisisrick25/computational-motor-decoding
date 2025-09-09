def preprocess_raw_data(raw):
    """
    Applies band-pass and notch filters to the raw EEG data.
    """
    # It's often better to work on a copy to avoid changing the original object
    raw_filtered = raw.copy()
    raw_filtered.filter(7., 30., fir_design='firwin', skip_by_annotation='edge', verbose='WARNING')
    raw_filtered.notch_filter(60., fir_design='firwin', verbose='WARNING')
    return raw_filtered
