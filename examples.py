import torch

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
    from itertools import product
    import numpy as np
    from boolion import boolion
    numInputs = 4
    l = [[0,1] for i in range(numInputs)]
    fullLUT = np.array(list(product(*l)))
    allIndices = list(range(fullLUT.shape[0]))
    indicesToOne = np.random.choice(allIndices,5,replace=False)  # maps an arbitrary set of 5 LUT rows to 1
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :])  # subset of the LUT that goes to 1
    bool = boolion(LUTtoOne)  # creates the boolion object
    input = LUTtoOne[0,:]
    bool.computeFunctionValue(input)  # computes the output for the given input
    print('Function value of input that\'s known to map to 1:', bool.functionValue.item())
    indicesToZero = np.setdiff1d(allIndices,indicesToOne)
    LUTtoZero = torch.tensor(fullLUT[indicesToZero, :])  # subset of the LUT that goes to 0
    input = LUTtoZero[0, :]
    bool.computeFunctionValue(input)
    print('Function value of input that\'s known to map to 0:', bool.functionValue.item())

example2()