# Como subir o arquivo .mat para o python
#import h5py

#with h5py.File('linkAdap.mat', 'r') as f:
#    linkAdapSt = f['linkAdapSt']
        
#    # Listar os campos dentro do grupo
#    print("Campos dentro de linkAdapSt:")
#    for key in linkAdapSt.keys():
#        print(f" - {key}")
#    
#    # Exemplo: acessar um campo específico (substitua 'campo1' pelo nome real)
#    campo1_data = linkAdapSt['MCSBitsIntVtr'][:]
#    print("Dados do campo 'MCSBitsIntVtr':", campo1_data)


import numpy as np
from getRateFromSINR import get_rate_from_sinr
import h5py

# Funções auxiliares
def dB2lin(db):
    return 10 ** (db / 10)

def dBm2lin(dbm):
    return 10 ** ((dbm - 30) / 10)

totalPower = dBm2lin(43)
noisePower = dB2lin(-142.4473)

# Parâmetros
minDist = 0.2
maxDist = [1.2, 2]
numOfUsers = [7]
numOfPRBs = [15]
MOS = [4]
numOfSamples = 1
step = 0.05

aux_prbs = 0
aux_dist = 0
aux_users = 0
# Simulated SINR matrix
np.random.seed(0)
sinr_matrix = np.random.uniform(1, 100, (4, 4))

# Simulated link adaptation object

with h5py.File('linkAdap.mat', 'r') as f:
    group = f['linkAdapSt']
    linkAdapSt = {
        'minSINRdBDbl': group['minSINRdBDbl'][()],
        'numSamplesInt': group['numSamplesInt'][()],
        'SINRStepDbl': group['SINRStepDbl'][()],
        'MCSBitsIntVtr': group['MCSBitsIntVtr'][:],
        'mapsMtx': group['mapsMtx'][:],
        'refSINRdBVtr': group['refSINRdBVtr'][:],
        'numOfMCSsInt': group['numOfMCSsInt'][()]
    }


usersDist = minDist + (maxDist[aux_dist] - minDist) * np.random.rand(numOfUsers[aux_users])
usersPathLoss = dB2lin(128.1 + 37.6 * np.log10(usersDist))
usersChannel = (1 / np.sqrt(usersPathLoss))[:, None] * (np.random.randn(numOfUsers[aux_users], numOfPRBs[aux_prbs]) +  1j * np.random.randn(numOfUsers[aux_users], numOfPRBs[aux_prbs])) / np.sqrt(2)
EsN0 = np.abs(usersChannel) ** 2 / noisePower

# Run the function without providing MCS matrix
#, MCS = getRateFromSINR(linkAdapSt, totalPower / numOfPRBs[aux_prbs] * EsN0)

rate_matrix, mcs_matrix = get_rate_from_sinr(linkAdapSt, totalPower / numOfPRBs[aux_prbs] * EsN0)

# Print results
print("SINR Matrix (linear scale):")
print(np.round(sinr_matrix, 2))
print("\nMCS Matrix:")
print(mcs_matrix)
print("\nRate Matrix (kbps):")
print(rate_matrix)
