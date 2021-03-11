#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import examples as ex
from boolion import boolion
import numpy as np
from itertools import product
import decimal_converter as dc


# In[4]:


#Enter number of variables
numInputs = 2
myarray = [[0,1] for i in range(numInputs)]
print(myarray)
fullLUT = np.array(list(product(*myarray)))
print(fullLUT)
allIndices = list(range(fullLUT.shape[0]))
print(allIndices)


# In[5]:


#Calculate number of loops
power = 2**numInputs
outputs = 2**power
print(outputs)


# In[6]:


#Check derivatives of all functions of n variables
i = 1
while i < outputs-1:
    print(i)
    outputArray = dc.dec2multistate(i,2,power)
    indicesToOne=[]
    print(outputArray)
    for j, k in enumerate(outputArray):
        if k == 1:
            indicesToOne.append(j)
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :]) 
    bool = boolion(LUTtoOne)  # creates the boolion object
    input = LUTtoOne[0,:]
    bool.computeFunctionValue(input)  # computes the output for the given input
    indicesToZero = np.setdiff1d(allIndices,indicesToOne)
    LUTtoZero = torch.tensor(fullLUT[indicesToZero, :]) 
    input = LUTtoZero[0, :]
    bool.computeFunctionValue(input)
    i += 1


# In[7]:


#Check final output for all functions of n variables
i = 1
while i < outputs:
    print(i)
    outputArray = dc.dec2multistate(i,2,power)
    indicesToOne=[]
    print(outputArray)
    for j, k in enumerate(outputArray):
        if k == 1:
            indicesToOne.append(j)
    LUTtoOne = torch.tensor(fullLUT[indicesToOne, :]) 
    bool = boolion(LUTtoOne)  # creates the boolion object
    input = LUTtoOne[0,:]
    bool.computeFunctionValue(input)  # computes the output for the given input
    print('Function value of input that\'s known to map to 1:', bool.functionValue.item())
    indicesToZero = np.setdiff1d(allIndices,indicesToOne)
    LUTtoZero = torch.tensor(fullLUT[indicesToZero, :]) 
    input = LUTtoZero[0, :]
    bool.computeFunctionValue(input)
    print('Function value of input that\'s known to map to 0:', bool.functionValue.item())
    i += 1


# In[ ]:




