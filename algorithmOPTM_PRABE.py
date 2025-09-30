import numpy as np
from pulp import LpProblem, LpVariable, lpSum, LpMaximize, LpBinary, LpStatus, PULP_CBC_CMD
from getRateFromSINR import getRateFromSINR

def optimalSolutionALG_PRABE(EsN0, linkAdapSt, totalPower, MOSTarget, L, MOSfun, invMOSfun):
    numOfMSCsInt = 1
    numOfUsersInt, numOfPRBsInt = EsN0.shape

    # Estimar a taxa com base no SINR
    estimatedRateDblMtx, _ = getRateFromSINR(linkAdapSt, totalPower / numOfPRBsInt * EsN0)
    req = invMOSfun(MOSTarget)
    powerAllocatedDbl = totalPower

    # Definir o problema de otimização
    prob = LpProblem("Optimal_Resource_Allocation", LpMaximize)

    # Variáveis de decisão binárias x[u][p]
    x = [[LpVariable(f"x_{u}_{p}", cat=LpBinary) for p in range(numOfPRBsInt)] for u in range(numOfUsersInt)]

    # Função objetivo: maximizar a soma das taxas estimadas alocadas
    prob += lpSum(estimatedRateDblMtx[u][p] * x[u][p] for u in range(numOfUsersInt) for p in range(numOfPRBsInt))

    # Restrição: Cada PRB pode ser alocado para no máximo um usuário
    for p in range(numOfPRBsInt):
        prob += lpSum(x[u][p] for u in range(numOfUsersInt)) <= 1

    # Restrição: Cada usuário deve atingir a taxa mínima requerida
    for u in range(numOfUsersInt):
        prob += lpSum(estimatedRateDblMtx[u][p] * x[u][p] for p in range(numOfPRBsInt)) >= req[u]

    # Restrição: Potência total alocada
    power_per_allocation = powerAllocatedDbl / (numOfPRBsInt * numOfUsersInt)
    prob += lpSum(x[u][p] * power_per_allocation for u in range(numOfUsersInt) for p in range(numOfPRBsInt)) <= powerAllocatedDbl

    # Resolver o problema
    solver = PULP_CBC_CMD(msg=False)    
    prob.solve(solver)

    # Matriz de alocação
    allocationMtx = np.zeros((numOfUsersInt, numOfPRBsInt))
    if LpStatus[prob.status] == 'Optimal':
        for u in range(numOfUsersInt):
            for p in range(numOfPRBsInt):
                allocationMtx[u][p] = x[u][p].varValue

    return allocationMtx, estimatedRateDblMtx, powerAllocatedDbl
