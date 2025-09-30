import numpy as np
from pulp import LpProblem, LpVariable, lpSum, LpMaximize, LpBinary, value, PULP_CBC_CMD
from getRateFromSINR import getRateFromSINR

def optimalSolutionALG_RMEC(EsN0, linkAdapSt, totalPower, MOSTarget, L, MOSfun, invMOSfun):
    numOfUsersInt, numOfPRBsInt = EsN0.shape

    # Estimativa da taxa com base no SINR
    estimatedRateDblMtx, _ = getRateFromSINR(linkAdapSt, totalPower / numOfPRBsInt * EsN0)

    # Taxa mínima requerida por usuário
    req = invMOSfun(MOSTarget)

    # Problema de otimização
    prob = LpProblem("RRM_Optimization", LpMaximize)

    # Variáveis de decisão binárias: x[u][p] = 1 se PRB p for alocado ao usuário u
    x = [[LpVariable(f"x_{u}_{p}", cat=LpBinary) for p in range(numOfPRBsInt)] for u in range(numOfUsersInt)]

    # Objetivo: maximizar a taxa total estimada
    prob += lpSum(estimatedRateDblMtx[u][p] * x[u][p] for u in range(numOfUsersInt) for p in range(numOfPRBsInt))

    # Restrição: cada PRB pode ser alocado a no máximo um usuário
    for p in range(numOfPRBsInt):
        prob += lpSum(x[u][p] for u in range(numOfUsersInt)) <= 1

    # Restrição: cada usuário deve atingir sua taxa mínima
    for u in range(numOfUsersInt):
        prob += lpSum(estimatedRateDblMtx[u][p] * x[u][p] for p in range(numOfPRBsInt)) >= req[u]

    # Restrição: número total de PRBs alocados não pode exceder L
    prob += lpSum(x[u][p] for u in range(numOfUsersInt) for p in range(numOfPRBsInt)) <= L

    # Resolver o problema
    solver = PULP_CBC_CMD(msg=False)    
    prob.solve(solver)

    # Matriz de alocação resultante
    allocationMtx = np.array([[round(value(x[u][p])) for p in range(numOfPRBsInt)] for u in range(numOfUsersInt)])

    return allocationMtx, estimatedRateDblMtx, totalPower