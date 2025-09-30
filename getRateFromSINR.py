import numpy as np
import time
import os
import math
import random

def getRateFromSINR(link_adap_obj, sinr_matrix, mcs_matrix=None):
    min_sinr_db = link_adap_obj['minSINRdBDbl']
    num_samples = int(link_adap_obj['numSamplesInt'])
    sinr_step = link_adap_obj['SINRStepDbl']
    mcs_bits = link_adap_obj['MCSBitsIntVtr']
    maps_matrix = link_adap_obj['mapsMtx']
    ref_sinr_db = link_adap_obj['refSINRdBVtr']
    num_mcs = int(link_adap_obj['numOfMCSsInt'])

    sinr_db_matrix = 10 * np.log10(sinr_matrix)
    rate_matrix = np.zeros_like(sinr_matrix)
    mcs_output = None

    if mcs_matrix is None:
        mcs_output = np.zeros_like(sinr_matrix)
        for idx, sinr_db in np.ndenumerate(sinr_db_matrix):
            mcs = 0
            for i, ref_db in enumerate(ref_sinr_db):
                if sinr_db > ref_db:
                    mcs = i + 1
                else:
                    break
            mcs_output[idx] = mcs
    else:
        mcs_output = mcs_matrix

    for idx, sinr_db in np.ndenumerate(sinr_db_matrix):
        mcs_idx = int(mcs_output[idx]) - 1
        if mcs_idx >= 0:
            rate_matrix[idx] = mcs_bits[mcs_idx] * 1000
            if mcs_matrix is not None:
                sinr_idx = int((sinr_db - min_sinr_db) / sinr_step + 0.5)
                sinr_idx = max(0, min(sinr_idx, num_samples - 1))
                bler = maps_matrix[mcs_idx + num_mcs * sinr_idx]
                error = random.random()
                if error < bler:
                    rate_matrix[idx] = 0.0

    if mcs_matrix is None:
        return rate_matrix, mcs_output
    else:
        return rate_matrix
