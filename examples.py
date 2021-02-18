import torch

params = torch.FloatTensor([0.25,0.75])
params.requires_grad = True

LUTOne = torch.ones(3,2)
LUTOne[0,0] = 0
LUTOne[1,1] = 0

zerosx, zerosy = torch.where(LUTOne == 0)

PrLUTOne = torch.FloatTensor(params).repeat((3,1))
PrLUTOne[zerosx,zerosy] = 1 - PrLUTOne[zerosx,zerosy]

PrOne = torch.prod(PrLUTOne,1).sum()

PrOne.backward()

print(params.grad)