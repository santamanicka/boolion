#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import load_database11 as db
import torch
from boolion import boolion
from itertools import product
import os


# In[2]:


folder = "update_rules_cell_collective/" #get the folder
files = os.listdir("update_rules_cell_collective/") #get the model txt files from the folder
#length = len(files) 
#choose a model from files, files[0] is Apoptosis network
(F, I, deg, var, constants) = db.text_to_BN(folder,files[0],"=","NOT","AND","OR"," not "," and "," or ",15,1,10000)
#this prints the outputs from each function in the model
print(F)
lengthF=len(F)


# In[3]:


#Run boolion on the chosen model
#The output is the function output and the derivatives (twice) of the function for each function in the model.
for i in range(lengthF-1):
    numInputs = int(np.log2(len(F[i]))) #this is the number of inputs for each output F[i]
    #print(numInputs)
    print("function", i)
    print(F[i])
    myarray = [[0,1] for i in range(numInputs)]
    #print(myarray)
    fullLUT = np.array(list(product(*myarray)))
    #print(fullLUT)
    allIndices = list(range(fullLUT.shape[0]))
    #print(allIndices)
    outputArray = F[i]
    indicesToOne=[]
    #print(outputArray)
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
    derivatives = bool.computeFunctionValue(input) #I had the boolion function return the derivatives
    bool.decomposeFunction()
    print('Derivatives : \n',bool.derivatives)


# In[ ]:




