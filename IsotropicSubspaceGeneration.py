import os, pickle
from itertools import combinations, combinations_with_replacement, product
import numpy as np

def add(a, b, d=2):
    """Addition of vectors in \bbZ_d^N represented as tuples.
    """
    return tuple([(a[i]+b[i])%d for i in range(len(a))])

def symplecticInnerProduct(a, b, d=2):
    a = np.asarray(a).reshape(2, -1)
    b = np.asarray(b).reshape(2, -1)
    return (np.dot(a[0], b[1]) - np.dot(a[1], b[0])) % d

def isIsotropic(A, d=2):
    """Return true if the vectors in A pairwise commute, return false otherwise.
    """
    for i in combinations(A, 2):
        if symplecticInnerProduct(i[0], i[1], d) != 0:
            return False
    return True

def isClosedUnderInference(A, d=2):
    for i in combinations_with_replacement(A, 2):
        if symplecticInnerProduct(i[0], i[1], d) == 0:
            if add(i[0], i[1], d) not in A:
                return False
    return True

def isClosed(A, d=2):
    for i in combinations_with_replacement(A, 2):
        if add(i[0], i[1], d) not in A:
            return False
    return True

##########################################################
# functions for generating bases for isotropic subspaces #
##########################################################
def n1dim1(d):
    subspaces = []
    for i in range(0,2):
        for c in product(range(d), repeat=i):
            c = list(c)
            v1 = c[:i] + [1] + [0]*(1-i)
            s = [tuple(v1)]
            if isIsotropic(s, d):
                subspaces.append(s)
    return subspaces

def n2dim2(d):
    subspaces = []
    for i in range(1, 4):
        for j in range(i):
            for c in product(range(d), repeat=i+j-1):
                c = list(c)
                v1 = c[:j] + [0] + c[j:i-1] + [1] + [0]*(3-i)
                c = c[i-1:]
                v2 = c[:j] + [1] + [0]*(3-j)
                s = [tuple(v1), tuple(v2)]
                if isIsotropic(s, d):
                    subspaces.append(s)
    return subspaces

def n3dim3(d):
    subspaces = []
    for i in range(2, 6):
        for j in range(1, i):
            for k in range(j):
                for c in product(range(d), repeat=i+j+k-3):
                    c = list(c)
                    v1 = c[:k] + [0] + c[k:j-1] + [0] + c[j-1:i-2] + [1] + [0]*(5-i)
                    c = c[i-2:]
                    v2 = c[:k] + [0] + c[k:j-1] + [1] + [0]*(5-j)
                    c = c[j-1:]
                    v3 = c[:k] + [1] + [0]*(5-k)
                    s = [tuple(v1), tuple(v2), tuple(v3)]
                    if isIsotropic(s, d):
                        subspaces.append(s)
    return subspaces

def n4dim4(d):
    subspaces = []
    for i in range(3, 8):
        for j in range(2, i):
            for k in range(1, j):
                for l in range(k):
                    for c in product(range(d), repeat=i+j+k+l-6):
                        c = list(c)
                        v1 = c[:l] + [0] + c[l:k-1] + [0] + c[k-1:j-2] + [0] + c[j-2:i-3] + [1] + [0]*(7-i)
                        c = c[i-3:]
                        v2 = c[:l] + [0] + c[l:k-1] + [0] + c[k-1:j-2] + [1] + [0]*(7-j)
                        c = c[j-2:]
                        v3 = c[:l] + [0] + c[l:k-1] + [1] + [0]*(7-k)
                        c = c[k-1:]
                        v4 = c[:l] + [1] + [0]*(7-l)
                        s = [tuple(v1), tuple(v2), tuple(v3), tuple(v4)]
                        if isIsotropic(s, d):
                            subspaces.append(s)
    return subspaces

def generateAndSaveSubspaces():
    # 1 qubit
    subspaces = n1dim1(2)
    with open(os.getcwd()+"/IsotropicSubspaces/subsn1dim1d2.pickle", "wb") as f:
        pickle.dump(subspaces, f)
    
    # 2 qubits
    subspaces = n2dim2(2)
    with open(os.getcwd()+"/IsotropicSubspaces/subsn2dim2d2.pickle", "wb") as f:
        pickle.dump(subspaces, f)
    
    # 3 qubits
    subspaces = n3dim3(2)
    with open(os.getcwd()+"/IsotropicSubspaces/subsn3dim3d2.pickle", "wb") as f:
        pickle.dump(subspaces, f)

    # 4 qubits
    subspaces = n4dim4(2)
    with open(os.getcwd()+"/IsotropicSubspaces/subsn4dim4d2.pickle", "wb") as f:
        pickle.dump(subspaces, f)