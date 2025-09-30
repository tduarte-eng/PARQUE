import numpy as np
from pulp import LpProblem, LpVariable, lpSum, LpMinimize, LpBinary, LpStatus, value, LpStatusOptimal, PULP_CBC_CMD
from getRateFromSINR import getRateFromSINR

def optimalSolutionALG_OPT(EsN0, linkAdapSt, totalPower, MOSTarget, L, MOSfun, invMOSfun, peso):
    numOfMSCsInt = 1
    numOfUsersInt, numOfPRBsInt = EsN0.shape

    estimatedRateDblMtx, _ = getRateFromSINR(linkAdapSt, totalPower / numOfPRBsInt * EsN0)
    req = invMOSfun(MOSTarget)
    powerAllocatedDbl = totalPower

    # Normalização dos pesos
    wheigth_RMEC = peso
    wheigth_PRABE = 1 - wheigth_RMEC

    # Normalização das taxas estimadas e requisitos
    EstimatedRate_Req = np.hstack((estimatedRateDblMtx, req.reshape(-1, 1)))
    norm_EstimatedRate_Req = EstimatedRate_Req - np.min(EstimatedRate_Req)
    norm_EstimatedRate_Req = norm_EstimatedRate_Req / np.max(norm_EstimatedRate_Req)
    estimatedRateDblMtx = norm_EstimatedRate_Req[:, :numOfPRBsInt]
    req = norm_EstimatedRate_Req[:, numOfPRBsInt]

    # Criação do problema de otimização
    prob = LpProblem("OptimalResourceAllocation", LpMinimize)

    # Variáveis de decisão binárias
    x = [[LpVariable(f"x_{i}_{j}", cat=LpBinary) for j in range(numOfPRBsInt)] for i in range(numOfUsersInt)]

    # Função objetivo
    c_RMEC = -estimatedRateDblMtx
    a_PRABE = np.ones((numOfUsersInt, numOfPRBsInt))
    prob += lpSum([
        wheigth_PRABE * a_PRABE[i][j] * x[i][j] + wheigth_RMEC * c_RMEC[i][j] * x[i][j]
        for i in range(numOfUsersInt) for j in range(numOfPRBsInt)
    ])

    # Restrições
    for i in range(numOfUsersInt):
        prob += lpSum([estimatedRateDblMtx[i][j] * x[i][j] for j in range(numOfPRBsInt)]) >= req[i]

    for j in range(numOfPRBsInt):
        prob += lpSum([x[i][j] for i in range(numOfUsersInt)]) <= 1

    # Resolver o problema
    solver = PULP_CBC_CMD(msg=False)    
    prob.solve(solver)


    # Extração da solução
    allocationMtx = np.array([[int(x[i][j].varValue) for j in range(numOfPRBsInt)] for i in range(numOfUsersInt)])

    return allocationMtx, estimatedRateDblMtx, powerAllocatedDbl


def optimalSolutionALG_OPT_SepWay(EsN0, linkAdapSt, totalPower, MOSTarget, L, MOSfun, invMOSfun, peso):
    numOfMSCsInt = 1
    numOfUsersInt, numOfPRBsInt = EsN0.shape

    estimatedRateDblMtx, _ = getRateFromSINR(linkAdapSt, totalPower / numOfPRBsInt * EsN0)
    req = invMOSfun(MOSTarget)
    powerAllocatedDbl = totalPower

    wheigth_RMEC = peso
    wheigth_PRABE = 1 - wheigth_RMEC

    # Normalização
    EstimatedRate_Req = np.hstack((estimatedRateDblMtx, req.reshape(-1, 1)))
    norm_EstimatedRate_Req = EstimatedRate_Req - np.min(EstimatedRate_Req)
    norm_EstimatedRate_Req = norm_EstimatedRate_Req / np.max(norm_EstimatedRate_Req)
    estimatedRateDblMtx = norm_EstimatedRate_Req[:, :numOfPRBsInt]
    req = norm_EstimatedRate_Req[:, numOfPRBsInt]

    # RMEC
    A = np.hstack((np.eye(numOfUsersInt * numOfPRBsInt), np.zeros((numOfUsersInt * numOfPRBsInt, numOfUsersInt))))
    c = -estimatedRateDblMtx.flatten().dot(A)
    c_RMEC = np.hstack(([0], c))

    # PRABE
    B = np.hstack((np.zeros((numOfUsersInt * numOfPRBsInt * numOfMSCsInt, 1)),
                   np.eye(numOfUsersInt * numOfPRBsInt * numOfMSCsInt),
                   np.zeros((numOfUsersInt * numOfPRBsInt * numOfMSCsInt, numOfUsersInt))))
    C = np.hstack((np.zeros((numOfUsersInt, 1 + numOfMSCsInt * numOfUsersInt * numOfPRBsInt)),
                   np.eye(numOfUsersInt)))
    a = np.hstack(([1], np.zeros(numOfUsersInt * numOfPRBsInt * numOfMSCsInt), np.zeros(numOfUsersInt)))
    d_ = (np.kron(np.ones((numOfPRBsInt * numOfMSCsInt, 1)).T, np.eye(numOfUsersInt)) *
          np.kron(np.ones((numOfUsersInt, 1)), estimatedRateDblMtx.flatten().reshape(-1, 1).T)).dot(B)
    Q = np.ones((numOfUsersInt, 1))
    p = np.ones((numOfPRBsInt * numOfUsersInt, 1)) * (powerAllocatedDbl / (numOfPRBsInt * numOfUsersInt))

    a_PRABE = -a

    D1 = np.dot(np.ones((numOfUsersInt, 1)) * a - d_, np.eye(d_.shape[1]))
    D2 = (np.kron(req.reshape(-1, 1), np.ones((1, numOfUsersInt))) * np.eye(numOfUsersInt)).dot(C) - d_
    D3 = -Q.T.dot(C)
    D4 = p.T.dot(B)
    D5 = np.kron(np.eye(numOfPRBsInt), np.ones((numOfUsersInt * numOfMSCsInt, 1)).T).dot(B)

    D_PRABE = np.vstack((D1, D2, D3, D4, D5))
    e_PRABE = np.hstack((np.zeros(numOfUsersInt), np.zeros(numOfUsersInt), [-numOfUsersInt], [powerAllocatedDbl], np.ones(numOfPRBsInt)))

    L = np.array(L, ndmin=1)
    
    D1_RMEC = D5
    D2_RMEC = D2
    D3_RMEC = D3
    e_RMEC = np.hstack((np.ones(numOfPRBsInt), np.zeros(numOfUsersInt), -L.flatten()))
    D_RMEC = np.vstack((D1_RMEC, D2_RMEC, D3_RMEC))

    c_TROFF = wheigth_PRABE * a_PRABE + wheigth_RMEC * c_RMEC
    D_TROFF = np.vstack((wheigth_PRABE * D_PRABE, wheigth_RMEC * D_RMEC))
    e_TROFF = np.hstack((wheigth_PRABE * e_PRABE, wheigth_RMEC * e_RMEC))

    # Problema de otimização
    prob = LpProblem("OptimalResourceAllocation", LpMinimize)
    x_vars = [LpVariable(f"x{i}", cat=LpBinary) for i in range(len(c_TROFF))]

    prob += lpSum([c_TROFF[i] * x_vars[i] for i in range(len(c_TROFF))])

    for i in range(D_TROFF.shape[0]):
        prob += lpSum([D_TROFF[i, j] * x_vars[j] for j in range(D_TROFF.shape[1])]) <= e_TROFF[i]

    # Resolver o problema
    solver = PULP_CBC_CMD(msg=False)    
    status = prob.solve(solver)

    #status = prob.solve()


    if LpStatus[status] != 'Optimal':
        allocationMtx = np.zeros((numOfUsersInt, numOfPRBsInt))
    
    else:
        xOpt = np.array([v.varValue if v.varValue is not None else 0 for v in x_vars])
        allocationMtx = np.round(np.dot(B, xOpt).reshape(numOfUsersInt, numOfPRBsInt))


    return allocationMtx, estimatedRateDblMtx, powerAllocatedDbl
