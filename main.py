import numpy as np
import h5py
#from algorithms_optimal import optimalSolutionALG_PRABE, optimalSolutionALG_RMEC
from getRateFromSINR import getRateFromSINR
from algorithmOPTM_PRABE import optimalSolutionALG_PRABE
from algorithmOPTM_RMEC import optimalSolutionALG_RMEC
from optimalSoultion import optimalSolutionALG_OPT, optimalSolutionALG_OPT_SepWay

# Funções auxiliares
def dB2lin(db):
    return 10 ** (db / 10)

def dBm2lin(dbm):
    return 10 ** ((dbm - 30) / 10)


def jain_index(X, R, num_users):
    # Calcula a soma das taxas por usuário
    user_rates = np.sum(X * R, axis=1)
    # Aplica a fórmula do índice de Jain
    numerator = np.sum(user_rates) ** 2
    denominator = np.sum(user_rates ** 2) * num_users
    return numerator / denominator


# def optimalSolutionALG_PRABE(*args): return np.random.rand(*args[0].shape), None, None
#def optimalSolutionALG_RMEC(*args): return np.random.rand(*args[0].shape), None, None
#def optimalSolutionALG_OPT(*args): return np.random.rand(*args[0].shape), None, None
#def optimalSolutionALG_OPT_SepWay(*args): return np.random.rand(*args[0].shape), None, None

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

# Parâmetros
minDist = 0.2
maxDist = [2]
numOfUsers = [7]
numOfPRBs = [15]
MOS = [2.6]
numOfSamples = 5
step = 0.5

MOSfun = lambda x: 5 - 578 / (1 + ((x / 1e3 + 541.1) / 45.98) ** 2)
invMOSfun = lambda x: (45.98 * np.sqrt(578 / (5 - x) - 1) - 541.1) * 1e3

noisePower = dB2lin(-142.4473)
totalPower = dBm2lin(43)

weights = np.arange(0, 1 + step, step)

# Simulação
for aux_dist in range(len(maxDist)):
    for aux_mos in range(len(MOS)):
        for aux_prbs in range(len(numOfPRBs)):
            for aux_users in range(len(numOfUsers)):
                MOStarget = MOS[aux_mos] * np.ones(numOfUsers[aux_users])
                L = int(np.ceil(numOfUsers[aux_users]))

                indexJainOTMPRABE = np.zeros(numOfSamples)
                indexJainOTMRMEC = np.zeros(numOfSamples)
                RatePerUserOTMPRABE = np.zeros(numOfSamples)
                RatePerUserOTMRMEC = np.zeros(numOfSamples)
                MinRatePerUserOTMPRABE = np.zeros(numOfSamples)
                MinRatePerUserOTMRMEC = np.zeros(numOfSamples)

                indexJainOTMUnif = np.zeros((numOfSamples, len(weights)))
                RatePerUserOTMUnif = np.zeros((numOfSamples, len(weights)))
                MinRatePerUserOTMUnif = np.zeros((numOfSamples, len(weights)))
                indexJainOTMUnifSW = np.zeros((numOfSamples, len(weights)))
                RatePerUserOTMUnifSW = np.zeros((numOfSamples, len(weights)))
                MinRatePerUserOTMUnifSW = np.zeros((numOfSamples, len(weights)))

                for sample in range(numOfSamples):
                    print(f"Sample {sample + 1}/{numOfSamples}")
                    usersDist = minDist + (maxDist[aux_dist] - minDist) * np.random.rand(numOfUsers[aux_users])
                    usersPathLoss = dB2lin(128.1 + 37.6 * np.log10(usersDist))
                    usersChannel = (1 / np.sqrt(usersPathLoss))[:, None] * (
                        np.random.randn(numOfUsers[aux_users], numOfPRBs[aux_prbs]) +
                        1j * np.random.randn(numOfUsers[aux_users], numOfPRBs[aux_prbs])
                    ) / np.sqrt(2)
                    EsN0 = np.abs(usersChannel) ** 2 / noisePower
                    R, MCS = getRateFromSINR(linkAdapSt, totalPower / numOfPRBs[aux_prbs] * EsN0)
                    

                    X2, _, _ = optimalSolutionALG_PRABE(EsN0, linkAdapSt, totalPower, MOStarget, L, MOSfun, invMOSfun)
                    X3, _, _ = optimalSolutionALG_RMEC(EsN0, linkAdapSt, totalPower, MOStarget, L, MOSfun, invMOSfun)
                    
                    
                    indexJainOTMPRABE[sample] = jain_index(X2, R, numOfUsers[aux_users])
                    RatePerUserOTMPRABE[sample] = np.sum(np.sum(X2 * R, axis=1))
                    MinRatePerUserOTMPRABE[sample] = np.min(np.sum(X2 * R, axis=1))

                    indexJainOTMRMEC[sample] = jain_index(X2, R, numOfUsers[aux_users])
                    RatePerUserOTMRMEC[sample] = np.sum(np.sum(X2 * R, axis=1))
                    MinRatePerUserOTMRMEC[sample] = np.min(np.sum(X2 * R, axis=1))

                    print("Print R:", R)
                        
                    for aux, peso in enumerate(weights):
                        X4, _, _ = optimalSolutionALG_OPT(EsN0, linkAdapSt, totalPower, MOStarget, L, MOSfun, invMOSfun, peso)
                        X5, _, _ = optimalSolutionALG_OPT_SepWay(EsN0, linkAdapSt, totalPower, MOStarget, L, MOSfun, invMOSfun, peso)

                        print("Print X4:", X4)
                        print("Print peso:", peso)

                        indexJainOTMUnif[sample, aux] = jain_index(X4, R, numOfUsers[aux_users])
                        RatePerUserOTMUnif[sample, aux] = np.sum(np.sum(X4 @ R.T))
                        MinRatePerUserOTMUnif[sample, aux] = np.min(np.sum(X4 @ R.T))

                        print("Print indexJainOTMUnif:", indexJainOTMUnif[sample, aux])
                        print("Print Rate:", RatePerUserOTMUnif[sample, aux])
                        print("Print MinRate:", RatePerUserOTMUnif[sample, aux])

                        indexJainOTMUnifSW[sample, aux] = jain_index(X5, R, numOfUsers[aux_users])
                        RatePerUserOTMUnifSW[sample, aux] = np.sum(np.sum(X4 @ R.T))
                        MinRatePerUserOTMUnifSW[sample, aux] = np.min(np.sum(X4 @ R.T))

                        print("Print X5:", X5)
                        print("Print indexJainOTMUnif:", indexJainOTMUnifSW[sample, aux])
                        print("Print Rate:", RatePerUserOTMUnifSW[sample, aux])
                        print("Print MinRate:", RatePerUserOTMUnifSW[sample, aux])


# Resultados médios


# Contando quantos NaNs existem
quantidade_nan = np.isnan(indexJainOTMPRABE).sum()
print("################### PRABE #################\n")

print("Total de NaNs PRABE:", quantidade_nan)

# Encontrar os índices onde há NaN e Remover os elementos NaN
RatePerUserOTMPRABE = RatePerUserOTMPRABE[~np.isnan(indexJainOTMPRABE)]
MinRatePerUserOTMPRABE = MinRatePerUserOTMPRABE[~np.isnan(indexJainOTMPRABE)]
indexJainOTMPRABE = indexJainOTMPRABE[~np.isnan(indexJainOTMPRABE)]

print("-----------------------------------------------\n")
print("Resultados para OTM PRABE sem NaN:\n")
print("Índice de Jain:", indexJainOTMPRABE)
print("Taxa média por usuário:", RatePerUserOTMPRABE)
print("Taxa mínima por usuário:", MinRatePerUserOTMPRABE)
print("-----------------------------------------------\n")


MeanIndexJainOTMUnif = np.mean(indexJainOTMUnif, axis=0)
MeanRatePerUserOPTUNif = np.mean(RatePerUserOTMUnif, axis=0)
MeanMinRatePerUserOTMUnif = np.mean(MinRatePerUserOTMUnif, axis=0)

MeanIndexJainOTMPRABE = np.mean(indexJainOTMPRABE)
MeanRatePerUserOTMPRABE = np.mean(RatePerUserOTMPRABE)
MeanMinRatePerUserOTMPRABE = np.mean(MinRatePerUserOTMPRABE)
print("-----------------------------------------------\n")
print("Resultados para OTM PRABE:\n")
print("Índice de Jain:", MeanIndexJainOTMPRABE)
print("Taxa média por usuário:", MeanRatePerUserOTMPRABE)
print("Taxa mínima por usuário:", MeanMinRatePerUserOTMPRABE)
print("-----------------------------------------------\n")
print("####################################\n")

#-------------------------------------------------------------
# Contando quantos NaNs existem
quantidade_nan = np.isnan(indexJainOTMRMEC).sum()
print("################### RMEC #################\n")

print("Total de NaNs RMEC:", quantidade_nan)

MeanIndexJainOTMRMEC = np.mean(indexJainOTMRMEC)
MeanRatePerUserOTMRMEC = np.mean(RatePerUserOTMRMEC)
MeanMinRatePerUserOTMRMEC = np.mean(MinRatePerUserOTMRMEC)

print("-----------------------------------------------\n")
print("Resultados para OTM RMEC sem NaN:\n")
print("Índice de Jain:", indexJainOTMRMEC)
print("Taxa média por usuário:", RatePerUserOTMRMEC)
print("Taxa mínima por usuário:", MinRatePerUserOTMRMEC)
print("-----------------------------------------------\n")

print("-----------------------------------------------\n")
print("Resultados para OTM PRABE:\n")
print("Índice de Jain:", MeanIndexJainOTMRMEC)
print("Taxa média por usuário:", MeanRatePerUserOTMRMEC)
print("Taxa mínima por usuário:", MeanMinRatePerUserOTMRMEC)
print("-----------------------------------------------\n")

print("Simulação finalizada.")
