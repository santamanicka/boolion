import torch
import numpy as np
from itertools import combinations as comb

# This class provides methods for decomposing a Boolean function using the Taylor series and
# using the series to compute the value of the function for a given input that can assume any value in [0,1]^n

class boolion():

    def __init__(self,LUTtoOne):
        self.LUTtoOne = LUTtoOne  # the subset of LUT rows that go to 1
        self.NumInputs = LUTtoOne.shape[1]  # number of columns of the LUT
        PrInputs = torch.FloatTensor([0.5] * self.NumInputs)  # uniform input distribution implies Pr of every input is 0.5
        self.params = torch.zeros(self.NumInputs)
        self.params.data = PrInputs
        self.params.requires_grad = True
        # Compute the probabilistic LUT: replace 1s and 0s in the original LUT
        # with Pr_x or Pr_y (depending on the column) and 1-Pr_x or 1-Pr_y (depending on the column) respectively
        self.PrLUTtoOne = torch.FloatTensor(self.params).repeat((LUTtoOne.shape[0], 1))
        # Although the below two lines will not change the contents of PrLUTtoOne for PrInputs=[0.5]^n, they are necessary
        # for the correct calculations of gradients and the output.
        zerosx, zerosy = torch.where(LUTtoOne == 0)  # the indices of the LUT rows containing a 0
        self.PrLUTtoOne[zerosx, zerosy] = 1 - self.PrLUTtoOne[zerosx, zerosy]  # replaces Pr_x and Pr_y with 1-Pr_x and 1-Pr_y respectively
        # create all possible input combinations of orders 1 through NumInputs
        inputVariablesList = list(range(self.NumInputs))
        self.inputIndexCombinations = dict()
        for order in range(1, self.NumInputs + 1):
            self.inputIndexCombinations[order] = np.array(list(comb(inputVariablesList, order)))
        self.OutputBias = LUTtoOne.shape[0] / pow(2,self.NumInputs)

    # Computes all the derivatives of f w.r.t all n input variables up to order n
    def decomposeFunction(self):
        PrOne = torch.prod(self.PrLUTtoOne, 1).sum()  # value of Pr[f(x,y)=1]
        GradientVector = torch.autograd.grad(PrOne, self.params, create_graph=True)[0]
        self.derivatives = dict()
        self.derivatives[1] = GradientVector
        for order in range(2,self.NumInputs+1):
            self.derivatives[order] = torch.tensor([])
            for higherOrderCombo in self.inputIndexCombinations[order]:
                for lowerOrderComboIndex in range(len(self.inputIndexCombinations[order-1])):
                    lowerOrderCombo = self.inputIndexCombinations[order-1][lowerOrderComboIndex]
                    if np.all(higherOrderCombo[:(order-1)] == lowerOrderCombo):
                        derivativeToDifferentiate = self.derivatives[order-1][lowerOrderComboIndex]
                        inputToDifferentiateWith = higherOrderCombo[-1]
                        derivative = torch.autograd.grad(derivativeToDifferentiate, self.params, create_graph=True, retain_graph=True, allow_unused=True)[0]
                        derivative = derivative[inputToDifferentiateWith].reshape(1,)
                        self.derivatives[order] = torch.cat((self.derivatives[order],derivative))
        for order in range(1, self.NumInputs + 1):
            self.derivatives[order] = self.derivatives[order].data

    # Puts together the Taylor terms (product of input offsets from the hypercube center and the derivatives) and sums them up to
    # compute the final output of the function
    def computeFunctionValueTaylor(self,input):
        self.decomposeFunction()
        self.inputVariableValues = input - 0.5
        self.inputVariableOffsets = dict()  # all possible combinations of input offsets from the center of the unit hypercube
        for order in range(1, self.NumInputs + 1):
            self.inputVariableOffsets[order] = torch.tensor([])
            for inputIndexCombination in self.inputIndexCombinations[order]:
                inputOffsetProduct = torch.prod(self.inputVariableValues[inputIndexCombination]).reshape(1,)
                self.inputVariableOffsets[order] = torch.cat((self.inputVariableOffsets[order],inputOffsetProduct))
        self.functionValue = self.OutputBias  # 0th order Taylor term
        for order in range(1, self.NumInputs + 1):  # higher order Taylor terms
            self.functionValue += (self.derivatives[order] * self.inputVariableOffsets[order]).sum()

    def computeFunctionValueProbabilistic(self, PrInputs):
        zerosx, zerosy = torch.where(self.LUTtoOne == 0)
        # Compute the probabilistic LUT: replace 1s and 0s in the original LUT
        # with Pr_x or Pr_y (depending on the column) and 1-Pr_x or 1-Pr_y (depending on the column) respectively
        # NOTE: the PrLUTtoOne defined below is local, whereas self.PrLUTtoOne is the one used by the Taylor calculations
        PrLUTtoOne = torch.FloatTensor(PrInputs).repeat((self.LUTtoOne.shape[0], 1))
        PrLUTtoOne[zerosx, zerosy] = 1 - PrLUTtoOne[zerosx, zerosy]
        # Compute the net probability that the output is 1, by multiplying the probabilities in each row
        # and summing them up
        PrOne = torch.prod(PrLUTtoOne, 1).sum()  # value of Pr[f(x,y)=1]
        return(PrOne)
