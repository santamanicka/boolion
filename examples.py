import torch
from itertools import product
import numpy as np
from boolion import boolion

# example0(_) computes the probability that the output is 1 given the probabilities that the inputs are 1.
# It accepts 'PrInputs' as an argument consisting of a torch vector of the input probabilities.
def example0(PrInputs):

    NumInputs = PrInputs.shape[0]
    NumLUTRowsToOne = 3  # the number of LUT rows that go to output 1 for the OR function

    # LUT entries for the OR function that go to output 1
    LUTtoOne = torch.ones(NumLUTRowsToOne,NumInputs)
    LUTtoOne[0,0] = 0
    LUTtoOne[1,1] = 0

    # Compute the probabilistic LUT: replace 1s and 0s in the original LUT
    # with PrInputs or 1-PrInputs depending on the LUT column and whether the valus is 1 or 0 respectively
    # NOTE: there is an easier way to implement this; see boolion.computeFunctionValueProbabilistic()
    PrLUTtoOne = torch.ones(LUTtoOne.shape)
    for column in range(NumInputs):
        onesidx = LUTtoOne[:,column] == 1
        zerosidx = LUTtoOne[:,column] == 0
        PrLUTtoOne[onesidx, column] = PrInputs[column]
        PrLUTtoOne[zerosidx, column] = 1 - PrInputs[column]

    # Compute the net probability that the output is 1, by multiplying the probabilities in each row
    # and summing them up
    PrOne = torch.prod(PrLUTtoOne,1).sum()  # value of Pr[f(x,y)=1]

    # Compute the same using the boolion.computeFunctionValueProbabilistic() method
    bool = boolion(LUTtoOne)  # creates the boolion object
    input = PrInputs
    PrOneBoolion = bool.computeFunctionValueProbabilistic(input)
    return([PrOne,PrOneBoolion])

Pr_x, Pr_y = 0.1, 0.2
PrInputs = torch.FloatTensor([Pr_x, Pr_y])
PrOne, PrOneBoolion = example0(PrInputs)
print('Probability that the output is 1 = ', PrOne.item())
print('Probability that the output is 1 compute by boolion = ', PrOneBoolion.item())

# example1() computes the gradient vector (1st order partial derivatives) and the Hessian matrix (2nd order partial derivatives)
# for the two-input OR function.
# Arguments: the independent probabilities of the two inputs
# You will notice that only the gradient vector changes when the PrInputs changes.
# This can be seen as follows:
# First, the probablistic algebraic expression of the OR function is:
# f(x,y) = (1-x)*y + x*(1-y) + x*y = 1 - (1-x)*(1-y) = x + y - x*y
# Therefore, df/dx = 1-y and df/dy = 1-x; d2f/dx2 = d2f/dy2 = 0 and d2f/dxdy = d2f/dydx = -1

def example1():

    Pr_x = 0.5  # Pr(x = 1)
    Pr_y = 0.5  # Pr(y = 1)
    PrInputs = torch.FloatTensor([Pr_x, Pr_y])

    NumInputs = PrInputs.shape[0]

    params = torch.zeros(NumInputs)
    params.data = PrInputs
    params.requires_grad = True

    # LUT entries for the OR function that go to output 1
    LUTtoOne = torch.ones(3,NumInputs)
    LUTtoOne[0,0] = 0
    LUTtoOne[1,1] = 0

    zerosx, zerosy = torch.where(LUTtoOne == 0)

    # Compute the probabilistic LUT: replace 1s and 0s in the original LUT
    # with Pr_x or Pr_y (depending on the column) and 1-Pr_x or 1-Pr_y (depending on the column) respectively
    PrLUTtoOne = torch.FloatTensor(params).repeat((LUTtoOne.shape[0],1))
    PrLUTtoOne[zerosx,zerosy] = 1 - PrLUTtoOne[zerosx,zerosy]

    # Compute the net probability that the output is 1, by multiplying the probabilities in each row
    # and summing them up
    PrOne = torch.prod(PrLUTtoOne,1).sum()  # value of Pr[f(x,y)=1]

    # Compute the 1st order partial derivatives: df/dx and df/dy
    GradientVector = torch.autograd.grad(PrOne,params,create_graph=True)[0]

    # Compute the 2nd order partial derivatives: d2f/dx2, d2f/dy2, d2f/dxdy and d2f/dydx
    HessianMatrix = torch.zeros(NumInputs,NumInputs)
    for i in range(NumInputs):
        secondDerivatives = torch.autograd.grad(GradientVector[i],params,create_graph=False,retain_graph=True)[0]
        HessianMatrix[:,i] = secondDerivatives

    print('LUT: \n',LUTtoOne)
    print('Probablistic LUT: \n',PrLUTtoOne.data)
    print('Value of f = ',PrOne.data)  # value of Pr[f(x,y)=1]
    print('Gradient vector: \n',GradientVector.data)
    print('Hessian matrix: \n',HessianMatrix.data)

# example1()

# example2() is the simplest example that shows how to use the boolion class to compute the output of a Boolean function.
# It generates a random LUT for any number of input variables and then calls the boolion methods to compute the output.
def example2():
    numInputs = 4
    l = [[0,1] for i in range(numInputs)]
    fullLUT = np.array(list(product(*l)))
    allIndices = list(range(fullLUT.shape[0]))
    indicesToOne = np.random.choice(allIndices,5,replace=False)  # maps an arbitrary set of 5 LUT rows to 1
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])  # subset of the LUT that goes to 1
    bool = boolion(LUTtoOne)  # creates the boolion object
    input = LUTtoOne[0,:]
    bool.computeFunctionValueTaylor(input)  # computes the output for the given input
    print('Function value of input that\'s known to map to 1:', bool.functionValue.item())
    indicesToZero = np.setdiff1d(allIndices,indicesToOne)
    LUTtoZero = torch.tensor(fullLUT[indicesToZero, :])  # subset of the LUT that goes to 0
    input = LUTtoZero[0, :]
    bool.computeFunctionValueTaylor(input)
    print('Function value of input that\'s known to map to 0:', bool.functionValue.item())

# example2()

# example3() examines the derivatives of two NCF (nested canalyzing function) examples provided in
# Table 1 of Y. Li et al. / Theoretical Computer Science 481 (2013) 24–36
def example3():
    numInputs = 3
    l = [[0, 1] for i in range(numInputs)]
    fullLUT = np.array(list(product(*l)))
    allIndices = list(range(fullLUT.shape[0]))
    indicesToZero = np.array([6]) - 1  # NCF example 3.5 of Table 1
    indicesToOne = np.setdiff1d(allIndices, indicesToZero)
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])
    print('LUT entries that go to 1: \n',LUTtoOne)
    bool = boolion(LUTtoOne)
    bool.decomposeFunction()
    print('Derivatives : \n',bool.derivatives)

    indicesToZero = np.array([1,2,4]) - 1  # NCF example 3.6 of Table 1
    indicesToOne = np.setdiff1d(allIndices, indicesToZero)
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])
    print('LUT entries that go to 1: \n', LUTtoOne)
    bool = boolion(LUTtoOne)
    bool.decomposeFunction()
    print('Derivatives : \n', bool.derivatives)

# example3()

# example4() examines the derivatives of an NCF polynomial with one layer and a core polynomial, and
# a non-NCF polynomial
def example4():
    class BinaryVariable:
        def __init__(self,value=0):
            self.value = value
        def __add__(self, other):
            result = (self.value + other.value) % 2
            result = BinaryVariable(result)
            return (result)
        def __mul__(self, other):
            result = (self.value * other.value) % 2
            result = BinaryVariable(result)
            return (result)

    # David's example:
    # NCF polynomial with one layer and a core polynomial
    # g = (x1 * x2 + x1 + x2 + 1) * (x3 + x4)
    def computeBooleanFunction1(input):
        bv = [BinaryVariable(value) for value in input]
        r = ((bv[0] * bv[1]) + bv[0] + bv[1] + BinaryVariable(1)) * (bv[2] + bv[3])
        return (r.value)

    # David's example:
    # nonNCF polynomial
    # h = x1 * x2 * x3 + x2 * x3 * x4 + x2 * x3 + x1
    def computeBooleanFunction2(input):
        bv = [BinaryVariable(value) for value in input]
        r = ((bv[0] * bv[1] * bv[2]) + (bv[1] * bv[2] * bv[3]) + (bv[1] * bv[2]) + bv[0])
        return (r.value)

    numInputs = 4
    l = [[0, 1] for i in range(numInputs)]
    fullLUT = np.array(list(product(*l)))

    fullLUTOutputs = np.array(list(map(computeBooleanFunction1,fullLUT)))
    indicesToOne = np.where(fullLUTOutputs==1)[0]
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])
    print('LUT entries that go to 1: \n', LUTtoOne)
    bool = boolion(LUTtoOne)
    bool.decomposeFunction()
    print('Derivatives : \n', bool.derivatives)

    fullLUTOutputs = np.array(list(map(computeBooleanFunction2, fullLUT)))
    indicesToOne = np.where(fullLUTOutputs == 1)[0]
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])
    print('LUT entries that go to 1: \n', LUTtoOne)
    bool = boolion(LUTtoOne)
    bool.decomposeFunction()
    print('Derivatives : \n', bool.derivatives)

# example4()

def example5():
    def computeOR(input):
        r = input[0] + input[1] - (input[0] * input[1])
        r = int(r)
        return (r)

    def computeAND(input):
        r = (input[0] * input[1])
        r = int(r)
        return (r)

    def computeXOR(input):
        r = input[0] + input[1] - (2 * input[0] * input[1])
        r = int(r)
        return (r)

    numInputs = 2
    l = [[0, 1] for i in range(numInputs)]
    fullLUT = np.array(list(product(*l)))

    fullLUTOutputs = np.array(list(map(computeOR, fullLUT)))
    indicesToOne = np.where(fullLUTOutputs == 1)[0]
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])
    print('LUT entries that go to 1: \n', LUTtoOne)
    bool = boolion(LUTtoOne)
    bool.decomposeFunction()
    print('Derivatives : \n', bool.derivatives)

    fullLUTOutputs = np.array(list(map(computeAND, fullLUT)))
    indicesToOne = np.where(fullLUTOutputs == 1)[0]
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])
    print('LUT entries that go to 1: \n', LUTtoOne)
    bool = boolion(LUTtoOne)
    bool.decomposeFunction()
    print('Derivatives : \n', bool.derivatives)

    fullLUTOutputs = np.array(list(map(computeXOR, fullLUT)))
    indicesToOne = np.where(fullLUTOutputs == 1)[0]
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])
    print('LUT entries that go to 1: \n', LUTtoOne)
    bool = boolion(LUTtoOne)
    bool.decomposeFunction()
    print('Derivatives : \n', bool.derivatives)

# example5()