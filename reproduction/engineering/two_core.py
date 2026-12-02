"""Two-core MPO on original dimensions; no dense inference weight."""
import torch

def layout(out_features, in_features):
    assert out_features in (4096,11008) and in_features in (4096,11008)
    return (in_features//8,8),(out_features//8,8),4 if out_features==in_features==4096 else 6

def costs(in_factors,out_factors,rank):
    m1,m2=in_factors; n1,n2=out_factors
    return dict(parameters=rank*(m1*n1+m2*n2),right_mac=rank*(m1*m2*n2+n2*m1*n1),left_mac=rank*(m2*m1*n1+n1*m2*n2))

def dense(cores):
    a,b=cores[0][0],cores[1][...,0]
    return torch.einsum('ijr,rkl->jlik',a,b).reshape(a.shape[1]*b.shape[2],a.shape[0]*b.shape[1])

def balanced_svd(weight,in_factors,out_factors,rank):
    m1,m2=in_factors; n1,n2=out_factors
    matrix=weight.reshape(n1,n2,m1,m2).permute(2,0,3,1).reshape(m1*n1,m2*n2)
    u,s,vh=torch.linalg.svd(matrix,full_matrices=False)
    root=s[:rank].sqrt()
    return [(u[:,:rank]*root).reshape(1,m1,n1,rank).contiguous(),(root[:,None]*vh[:rank]).reshape(rank,m2,n2,1).contiguous()]

class NativeTwoCore(torch.nn.Module):
    def __init__(self,cores,direction=None):
        super().__init__()
        a,b=cores[0][0].detach(),cores[1][...,0].detach()
        self.m1,self.n1,self.rank=a.shape
        _,self.m2,self.n2=b.shape
        cost=costs((self.m1,self.m2),(self.n1,self.n2),self.rank)
        self.direction=direction or ('right' if cost['right_mac']<=cost['left_mac'] else 'left')
        if self.direction=='right':
            first=b.permute(1,0,2).reshape(self.m2,self.rank*self.n2)
            second=a.permute(0,2,1).reshape(self.m1*self.rank,self.n1)
        else:
            assert self.direction=='left'
            first=a.reshape(self.m1,self.n1*self.rank)
            second=b.permute(1,0,2).reshape(self.m2*self.rank,self.n2)
        self.register_buffer('first',first.contiguous())
        self.register_buffer('second',second.contiguous())
    def forward(self,x):
        lead=x.shape[:-1]; x=x.reshape(-1,self.m1,self.m2); p=x.shape[0]
        if self.direction=='right':
            z=(x.reshape(p*self.m1,self.m2)@self.first).reshape(p,self.m1,self.rank,self.n2)
            y=(z.permute(0,3,1,2).reshape(p*self.n2,self.m1*self.rank)@self.second).reshape(p,self.n2,self.n1).transpose(1,2)
        else:
            z=(x.transpose(1,2).reshape(p*self.m2,self.m1)@self.first).reshape(p,self.m2,self.n1,self.rank)
            y=z.permute(0,2,1,3).reshape(p*self.n1,self.m2*self.rank)@self.second
        return y.reshape(*lead,self.n1*self.n2)

def cpu_checks():
    torch.manual_seed(42); torch.set_num_threads(4); results=[]
    for m1,m2,n1,n2 in [(3,2,3,2),(3,2,5,2),(5,2,3,2)]:
        weight=torch.randn(n1*n2,m1*m2,dtype=torch.float64)
        cores=balanced_svd(weight,(m1,m2),(n1,n2),m2*n2)
        assert torch.allclose(dense(cores),weight,atol=1e-12,rtol=1e-12)
        for direction in ['left','right']:
            x=torch.randn(2,7,m1*m2,dtype=torch.float64,requires_grad=True)
            actual=NativeTwoCore(cores,direction)(x); expected=torch.nn.functional.linear(x,weight)
            assert torch.allclose(actual,expected,atol=1e-12,rtol=1e-12)
            g1=torch.autograd.grad(actual.square().sum(),x,retain_graph=True)[0]
            g2=torch.autograd.grad(expected.square().sum(),x)[0]
            assert torch.allclose(g1,g2,atol=1e-10,rtol=1e-12)
            results.append(dict(shape=list(weight.shape),direction=direction,max_error=float((actual-expected).abs().max())))
    budget={f'{o}x{i}':costs(*layout(o,i)) for o,i in [(4096,4096),(11008,4096),(4096,11008)]}
    total=17*(4*budget['4096x4096']['parameters']+3*budget['11008x4096']['parameters']+8192)
    assert total==287060096 and 1<total/285351936<1.01
    return dict(passed=True,numerical=results,budget=budget,trainable_parameters=total,mixt_trainable_parameters=285351936,parameter_ratio=total/285351936)
