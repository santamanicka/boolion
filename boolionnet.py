# Implementation of the boolion network

import torch
from torch import tensor
from boolion import boolion

# Possible performance improvements:
# 1) Automatic updates of input combinations from just input updates
# 2) Update() accepts a probability matrix of dim nxs, where s = number of input samples and the number of simulation time steps,
#    and returns a probability matrix of the same dimension

class boolionnet():

    # 4) simulation: a) accepts a probability matrix of dim nxs, where s = number of input samples and the number of simulation time steps,
    #    and returns a probability matrix of the same dimension; b) when states spill beyond [0,1] they should be rounded off.

    def __init__(self,inputsList=[],functionsList=[],derivativesFile=''):
        if inputsList == []:
            raise Exception("Please supply a list of inputs")
        else:
            self.inputsList = inputsList
        # if a derivatives file is supplied load it into a list of dictionaries
        if (derivativesFile != '') and (functionsList != []):
            file = open(derivativesFile, 'r')
            contents = file.read()
            lines = contents.splitlines()
            self.derivativesList = []
            for line in lines:
                self.derivativesList.append(eval(line))
            self.functionsList = functionsList
        elif functionsList != []:  # compute derivatives if a file is not supplied
            self.functionsList = functionsList
        else:
            raise Exception("Please either supply a list of functions or a corresponding file containing the Taylor derivatives")
        self.n = len(self.derivativesList)  # the number of nodes in the network
        # compute a list of boolion objects, one for each node
        self.boolionFuncs = [boolion() for node in range(self.n)]
        for node in range(self.n):
            self.boolionFuncs[node].loadDerivatives(self.derivativesList[node],self.functionsList[node])
            self.boolionFuncs[node].generateInputCombinations()
            outputs = self.functionsList[node]
            bias = outputs.sum()/len(outputs)
            self.boolionFuncs[node].OutputBias = bias
        # set a default current state
        self.currentState = torch.zeros(self.n)

    # Updates the current state of the network using the Taylor expansions of the nodes.
    # If an approximation is used, then it's possible that the updated states spill outside of [0,1], in which case they are rounded to the nearest boundary.
    def update(self,approxUpto='default'):
        if (approxUpto != 'default'):
            if approxUpto < 0:
                raise Exception('Inalid approximation order; valid values are either \'default\' or a positive integer')
        if len(self.currentState) != self.n:
            raise Exception("Length of initial state vector must equal the number of nodes")
        else:
            nextState = torch.FloatTensor([-99]*self.n)
            for node in range(self.n):
                inputVariables = self.inputsList[node]
                PrInputState = self.currentState[inputVariables]
                self.boolionFuncs[node].computeFunctionValueTaylor(PrInputState,approxUpto=approxUpto)
                nextState[node] = self.boolionFuncs[node].functionValue
            self.currentState = nextState
            self.currentState[self.currentState < 0] = 0
            self.currentState[self.currentState > 1] = 1

