

def multistate2dec(x,p,n):
    
    import numpy as np
    
#x:  the state in multistate representation
#p:  the number of states
#n:  the number of vertices
#for conversion to decimal
    nlist = [*range(n-1,-1,-1)]
    pvec = p*np.ones(n)
    power = np.power(pvec,nlist)
#convert state to decimal
    decx = np.sum(x*power)+1 
    return decx
    
def dec2multistate(y,p,n):
    
    import numpy as np
    
#y:  the state in decimal representation
#p:  the number of states
#n:  the number of vertices
    c = y
    B = np.zeros((n,),dtype=int)
    P = np.empty(0)
    while c>0:
        z = round(p*(c/p-np.fix(c/p)))
        c = np.fix(c/p)
        P = np.append(z,P) 
    B[n-len(P):n]=P
    return B