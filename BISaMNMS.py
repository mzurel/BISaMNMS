import os, pickle
from copy import copy
from itertools import combinations_with_replacement, product
import numpy as np
from scipy import sparse
from sympy import Rational
import subprocess

##############
# Symplectic #
##############

def add(a, b, d=2):
    """Addition of vectors in Z_d^N represented as tuples.
    """
    return tuple([(a[i]+b[i])%d for i in range(len(a))])

def symplecticInnerProduct(a, b, d=2):
    a = np.asarray(a).reshape(2, -1)
    b = np.asarray(b).reshape(2, -1)
    return (np.dot(a[0], b[1]) - np.dot(a[1], b[0])) % d


##########
# Paulis #
##########

def omega(d=2):
    return np.exp(2j * np.pi / d)

def mu(d=2):
    if (d % 2) == 1:
        return omega(d)
    return omega(d)**(1/2)

def I(d=2):
    return np.eye(d)

def X(d=2):
    return np.concatenate((np.concatenate((np.zeros(shape=(1,d-1)), [[1]]), axis=1), np.concatenate((np.eye(d-1), np.zeros(shape=(d-1,1))), axis=1)), axis=0)

def Z(d=2):
    return np.diag([omega(d)**k for k in range(d)])

def phase(a, d=2):
    a = np.asarray(a).reshape(2, -1)
    if (d % 2) == 1:
        return (-np.dot(a[0], a[1]) * int((d+1) / 2)) % d
    return (-np.dot(a[0], a[1])) % (2*d)

def PauliMatrix(u, d=2):
    nQudits = int(len(u) / 2)
    u_Z = list(u[:nQudits])
    u_X = list(u[nQudits:])
    mat = 1
    for i in range(nQudits):
        localOperator = np.matmul(np.linalg.matrix_power(Z(d),u_Z[i]), np.linalg.matrix_power(X(d),u_X[i]))
        if np.isscalar(mat):
            mat = localOperator
        else:
            mat = np.kron(mat, localOperator)
    return (mu(d)**phase(u, d)) * mat

def printPauli(u, d=2):
    nQudits = int(len(u) / 2)
    u_Z = list(u[:nQudits])
    u_X = list(u[nQudits:])
    string = ""
    
    if d == 2:
        for k in range(nQudits):
            if u_Z[k] == 1 and u_X[k] == 1:
                string += "Y"
            elif u_Z[k] == 1:
                string += "Z"
            elif u_X[k] == 1:
                string += "X"
            else:
                string += "I"
    else:
        for k in range(nQudits):
            if u_Z[k] == 0 and u_X[k] == 0:
                string += "(I)"
            elif u_X[k] == 0:
                string += "(Z^{})".format(u_Z[k])
            elif u_Z[k] == 0:
                string += "(X^{})".format(u_X[k])
            else:
                string += "(Z^{}X^{})".format(u_Z[k], u_X[k])
    return string

def beta(a, b, d=2):
    """\beta:\mathbb{Z}_2^{2n}\times\mathbb{Z}_2^{2n}\rightarrow\mathbb{Z}_2
    is defined by the relation T_uT_v=(-1)^{\beta(u,v)}T_{u+v} for commuting
    Pauli operators T_u and T_v.
    """
    #if symplecticInnerProduct(a, b, d) != 0:
    #    return
    A = PauliMatrix(a, d)
    B = PauliMatrix(b, d)
    AB = PauliMatrix(add(a,b,d), d)
    for k in range(d):
        if np.array_equal(np.round((omega(d)**k)*np.matmul(A, B), 8), np.round(AB, 8)):
            return k
    raise Exception

def PauliMatrices(nQudits, d=2):
    """This function returns all Pauli matrices (up to a phase, with the phase
    convention from the paper) for a given number of qubits. Their order in the
    list is determined by lexigraphic order of the corresponding vectors in Z_d^{2n}.
    """
    elements = list(product(range(d), repeat=2*nQudits))
    return [PauliMatrix(e, d) for e in elements]

def PauliIndex(nQudits, d=2):
    elements = list(product(range(d), repeat=2*nQudits))
    ix = dict()
    for i in range(len(elements)):
        ix[elements[i]] = i
    return ix

def PB_to_DM(vec, d=2):
    """Given a set of coordinates in the Pauli basis, return the corresponding
    Hermitian matrix
    """
    nQudits = int(np.log2(len(vec)) / (2*np.log2(d)) + 0.1)
    Paulis = PauliMatrices(nQudits, d)
    A = np.zeros(shape=(d**nQudits, d**nQudits), dtype=np.complex128)
    for i in range(len(Paulis)):
        A += vec[i] * Paulis[i]
    A /= d**nQudits
    return A

def DM_to_PB(state, d=2):
    """Given a (pseudo-)density matrix, return coordinates in the Pauli basis
    """
    nQudits = int(np.log2((state.shape[0])) / np.log2(d) + 0.1)
    b = np.zeros(shape=(d**(2*nQudits),), dtype=np.complex128)
    
    Paulis = PauliMatrices(nQudits, d)
    for j in range(d**(2*nQudits)):
        b[j] = np.trace(np.matmul(state,np.transpose(np.conj(Paulis[j]))))
    return b


#####################
# Stabilizer states #
#####################

def isClosed(A, d=2):
    """Returns True if the set of vectors A (represented by a vector of tuples)
    is closed under addition, returns False otherwise.
    """
    for i in combinations_with_replacement(A, 2):
        if add(i[0], i[1], d) not in A:
            return False
    return True

def isClosedUnderInference(A, d=2):
    """Returns True of the set of vectors A (represented by a vector of tuples)
    is closed under inference (see paper for definition), returns False o/w.
    """
    for i in combinations_with_replacement(A, 2):
        if symplecticInnerProduct(i[0], i[1], d) == 0:
            if add(i[0], i[1], d) not in A:
                return False
    return True

def inferProduct(List, d=2):
    """This function takes as arguments a list of 2-tuples (first object in the
    tuple is a tuple representing an operator and the second is a scalar
    representing its assigned value) and returns a 2-tuple representing the
    operators product and the value assigned to the new operator
    """
    if len(List) == 2:
        x1 = List[0]
        x2 = List[1]
    else:
        x1 = List[0]
        x2 = inferProduct(List[1:])
    return (add(x1[0], x2[0], d), (x1[1] + x2[1] + beta(x1[0], x2[0], d)) % d)

def getStabilizerState(Sub, gamma, d=2, form='DM'):
    """This function returns the stabilizer state labeled by the Lagrangian
    subspace Sub and value assignment gamma. Here Sub is a vector containing a
    basis for the subspace and gamma is a vector containing the values assigned
    to those basis elements.
    
    If form='DM', then a density matrix is returned, if form='PB' then a vector
    of Pauli basis coefficients is returned.
    """
    nQudits = int(len(Sub[0]) / 2)
    I_g = [((0,0)*nQudits, 0)] + [(Sub[k], gamma[k]) for k in range(len(Sub))]
    I = [(0,0)*nQudits] + copy(Sub)
    while not isClosedUnderInference(I, d):
        for i in combinations_with_replacement(I_g, 2):
            if add(i[0][0], i[1][0], d) not in I:
                I_g.append(inferProduct(i, d))
                I.append(add(i[0][0], i[1][0], d))
    if form == 'VA':
        return I_g
    elif form == 'PB':
        ix = PauliIndex(nQudits, d)
        PB = np.zeros(shape=(d**(2*nQudits), 1), dtype=np.complex128)
        for v in I_g:
            PB[ix[v[0]]][0] = omega(d)**(-v[1])
        return PB
    elif form == 'DM':
        return np.sum([omega(d)**(-i[1]) * PauliMatrix(i[0], d) for i in I_g], axis=0) / d**nQudits
    raise Exception
        
def getStabilizerStates(nQudits, d=2):
    """Return a matrix (in scipy.sparse.csr_matrix format) with a row for each
    stabilizer state and a column for each Pauli operator. Entries are
    Pauli expectation values for the stabilizer states.
    
    This function assumes there is a folder [cwd]/IsotropicSubspaces/
    containing all Lagrangian subspaces of Z_d^{2n}. These can be generated
    using the file IsotropicSubspaceGeneration.py.
    """
    try:
        with open(os.getcwd()+'/IsotropicSubspaces/subsn{}dim{}d{}.pickle'.format(nQudits, nQudits, d), 'rb') as f:
            subs = pickle.load(f)
    except:
        print('No subspaces')
        return
    nRows = d**nQudits * len(subs)
    nCols = d**(2*nQudits)
    ix = PauliIndex(nQudits, d)
    
    row = np.array([[i]*(d**nQudits) for i in range(d**nQudits * len(subs))]).reshape((-1))
    col = []
    data = []
    for sub in subs:
        for gamma in product(range(d), repeat=nQudits):
            SS = getStabilizerState(sub, gamma, d, form='VA')
            col.append([ix[v[0]] for v in SS])
            data.append([omega(d)**(-v[1]) for v in SS])
    col = np.array(col, dtype=np.int64).reshape((-1))
    data = np.array(data, dtype=np.complex128).reshape((-1))
    A = sparse.csr_matrix((data, (row, col)), shape=(nRows, nCols))
    return A

def numberStabilizerStates(nQudits, d=2):
    num = 1
    for k in range(1, nQudits+1):
        num *= d**k + 1
    num *= d**nQudits
    return num


##########
# Lambda #
##########

def random_FS_state(n, real=False):
    """Returns a density matrix representing a random pure state of a n-level
    quantum system distrubuted according to the Fubini-Study measure
    [arXiv:0909.5094].
    """
    if real:
        A = np.matrix(np.random.randn(n, 1))
    else:
        A = np.matrix(np.random.randn(n, 1) + 1j*np.random.randn(n, 1))
    rho = A * A.H
    rho /= np.trace(rho)
    return rho

def getINEFile(nQudits, d=2):
    """This function writes a .INE file to the folder cwd+"/PolytopeFiles/"
    containing the H representation of the specified Lambda polytope. This
    file can then be used with the program LRS.
    
    See the paper for the definition of the Lambda polytope.
    See https://cgm.cs.mcgill.ca/~avis/C/lrs.html for a description of the lrs
    program and of the file format.
    """
    stabs = getStabilizerStates(nQudits, d).todense()
    
    stabs = np.concatenate((np.zeros(shape=(stabs.shape[0], 1)), stabs), axis=1)
    stabs = np.concatenate((stabs, [[-1]+list([1]+[0]*(d**(2*nQudits)-1))]), axis=0)
    
    stabs = np.array(np.round(stabs, 12).astype(float))
    
    string = 'Lambda{}.ine\n'.format(nQudits)
    string += 'H-representation\n'
    string += 'linearity 1 {}\n'.format(stabs.shape[0])
    string += 'begin\n'
    string += '{} {} rational\n'.format(stabs.shape[0], stabs.shape[1])
    for row in stabs:
        for i in row:
            string += str(Rational(str(i)).limit_denominator(1000)) + ' '
        string = string[:-1] + '\n'
    string += 'end'
    string = string.replace(',', '').replace('  ', ' ').replace('\n ', '\n')
    with open(os.getcwd()+'/PolytopeFiles/Lambda_n{}d{}.ine'.format(nQudits, d), 'w') as f:
        f.write(string)

def processExtFile(nQudits, d=2):
    """This function reads a .EXT file produced by the lrs program containing
    the vertices of the Lambda polytope, and returns a numpy array containing
    the vertex data. The array returned has a row for each vertex and the Pauli
    basis coefficients as entries.
    """
    with open(os.getcwd()+'/PolytopeFiles/Lambda_n{}d{}.ext'.format(nQudits, d), 'r') as f:
        data = []
        for row in f:
            if row[:2] == ' 1':
                vertex = [eval(i) for i in row.split()]
                data.append(vertex)
    data = np.array(data)[:,1:]
    if np.all(np.isreal(data)):
        data = np.array(data, dtype=float)
    return data

def getVertex(nQubits, A, verbose=False):
    """This function returns a random vertex of the Lambda polytope. A quantum
    state rho is randomly generated according to the Fubini-Study measure and a
    linear program is solved in the direction of rho with the Lambda polytope
    as the feasible set. By the fundamental theorem of linear programming, the
    maximum is achieved at a vertex of Lambda.
    
    A is the 
    
    Gurobi is used for the linear programming solver.
    """
    import gurobipy as gp
    from gurobipy import GRB
    
    A = A[:, 1:]
    n_rows = A.shape[0]
    n_cols = A.shape[1]
    
    A = sparse.hstack([A, -A], format="csr")
    
    rho = random_FS_state(2**nQubits, real=False)
    b = DM_to_PB(rho)[1:]
    b = sparse.csr_matrix(np.concatenate((b, -b), axis=0))
    
    model = gp.Model('model')
    x = model.addMVar(shape=2*n_cols, vtype=GRB.CONTINUOUS, name='x')
    
    model.addConstr(A @ x >= -np.ones(shape=(n_rows,)), name='c')
    model.setObjective(b @ x, GRB.MAXIMIZE)
    model.optimize()
    
    x = model.getAttr('x')
    x = np.array(x).reshape([2,-1])
    x = np.subtract(x[0], x[1])
    x = np.concatenate(([1],x), axis=0)
    return x

def getVertexExact(nQubits, A):
    """This function is the same as the getVertex function, except it uses the
    lrs program to solve the linear program over the rationals. The result is
    an exact vertex of Lambda with exact rational Pauli basis coefficients,
    rather than the floating point arithmetic used in getVertex.
    """
    n_rows = A.shape[0]
    n_cols = A.shape[1]
    
    if sparse.issparse(A):
        A = A.todense()
    A = np.array(np.round(A, 8), dtype=int)
    
    rho = random_FS_state(2**nQubits, real=False)
    c = [Rational(i).limit_denominator(10000) for i in np.array(np.round(DM_to_PB(rho), 12), dtype=float)]
    
    string = "Lambda.ine vertex finder\n"
    string += "H-representation\n"
    string += "linearity 1 {}\n".format(1)
    string += "begin\n"
    string += "{} {} rational\n".format(n_rows+1, n_cols+1)
    string += "1 -1 " + ("0 "*(n_cols-1))[:-1] + "\n"
    for row in A:
        if len(np.unique(row)) == 2:
            string += "0 " + str(row)[1:-1] + "\n"
        elif len(np.unique(row)) == 3:
            string += "0 " + str(row)[2:-1] + "\n"
        else:
            print("error")
            break
    string += "end\n"
    
    string += "lponly\n"
    string += "maximize 0 " + str(c)[1:-1].replace(',', '')
    
    with open(os.getcwd()+'/temp.ine', 'w') as f:
        f.write(string)
    ret = subprocess.run(["lrs", os.getcwd()+'/temp.ine'], capture_output=True)
    vert = ret.stdout.splitlines()[-5]
    os.remove(os.getcwd()+'/temp.ine')
    return vert