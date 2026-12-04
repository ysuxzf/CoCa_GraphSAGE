




import argparse
import copy
import math
import sys
from collections import defaultdict
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from Data import load_dataset
from main import train_once, normalize_features, set_seed, tensorize, _validate_masks, resolve_run_seeds, describe_run_seeds
from Net import GraphSage
from causal_sampling import _unique_neighbors, _pad

DATASETS = ('cora','pubmed','citeseer','coauthor-cs','ogbn-arxiv')
RATIOS = (.1,.2,.3,.4,.5)
MODES = ('both','train_only','test_only')
MODELS = ('GCN','GAT','GraphSAGE','RL-GraphSAGE','GCNSS','C-GraphSAGE','RN-GLCNMR','CoCa-GraphSAGE')


GCNSS_PARAMS = {
    'cora': (3, .12, 50), 'citeseer': (3, .11, 50),
    'pubmed': (2, .02, 50), 'coauthor-cs': (2, .07, 60),
    
    
    'ogbn-arxiv': (2, .07, 60),
}


def models_for_dataset(dataset, selected=None):
    if dataset not in DATASETS:
        raise ValueError(f'Unknown dataset: {dataset}')
    names = list(MODELS if selected is None else selected)
    if not names or any(name not in MODELS for name in names):
        raise ValueError('Unknown model or empty model selection')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate model selection')
    return names

def validate_features(features, dataset_name):
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError(f"{dataset_name}: node features must be a finite 2-D matrix")
    key = dataset_name.lower().replace("_", "-")
    if key in {"cora", "pubmed", "citeseer"}:
        if not np.logical_or(x == 0.0, x == 1.0).all():
            raise ValueError(
                f"{dataset_name}: Bernoulli-XOR perturbation requires binary 0/1 "
                "features. The script does not silently binarize the input."
            )
    return x


def generate_perturbed_features(clean_features, dataset_name, ratio, seed, dataset_index=None):
    





    if not 0.0 <= float(ratio) <= 1.0:
        raise ValueError("The perturbation ratio must be between 0 and 1")
    clean = validate_features(clean_features, dataset_name)
    key = dataset_name.lower().replace("_", "-")
    if key not in {"cora", "pubmed", "citeseer", "coauthor-cs", "ogbn-arxiv"}:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    if dataset_index is None:
        dataset_index = DATASETS.index(key)

    ratio_code = int(round(float(ratio) * 1_000_000))
    seed_sequence = np.random.SeedSequence(
        [int(seed), int(dataset_index), ratio_code, 2026]
    )
    mask_sequence, noise_sequence = seed_sequence.spawn(2)
    mask_rng = np.random.default_rng(mask_sequence)
    noise_rng = np.random.default_rng(noise_sequence)

    n_nodes, n_features = clean.shape
    perturbed = clean.copy()
    if key in {"cora", "pubmed", "citeseer"}:
        flip_mask = mask_rng.random((n_nodes, n_features)) < float(ratio)
        perturbed = np.logical_xor(clean.astype(bool), flip_mask).astype(np.float32)
    else:
        selected_nodes = mask_rng.random(n_nodes) < float(ratio)
        selected_indices = np.flatnonzero(selected_nodes)
        feature_variance = np.var(clean.astype(np.float64), axis=0, ddof=0)
        feature_std = np.sqrt(np.maximum(feature_variance, 0.0))
        if selected_indices.size:
            noise = noise_rng.normal(
                loc=0.0,
                scale=feature_std.reshape(1, -1),
                size=(selected_indices.size, n_features),
            )
            perturbed[selected_indices] += noise.astype(np.float32)
    return perturbed


def get_phase_features(clean_features, perturbed_features, mode):
    
    if mode == "both":
        return perturbed_features, perturbed_features
    if mode == "train_only":
        return perturbed_features, clean_features
    if mode == "test_only":
        return clean_features, perturbed_features
    raise ValueError(f"Unknown perturbation mode: {mode}")



def training_labels(data):
    
    tr = np.flatnonzero(data.train_mask)
    y = np.full(len(data.x), -1, dtype=np.int64)
    y[tr] = data.y[tr]
    return y


def causal_probabilities(candidates, known_y):
    





    labels = known_y[np.asarray(candidates, dtype=np.int64)]
    if not len(labels): return np.empty(0,dtype=np.float64)
    known = labels >= 0
    w = np.ones(len(labels), dtype=np.float64)
    if known.any():
        _, inverse, counts = np.unique(labels[known], return_inverse=True, return_counts=True)
        w[known] = 1.0 / counts[inverse]
        w[~known] = w[known].mean()
    return w / w.sum()


def sample_sage(roots, fanouts, adjacency, n, rng, known_y=None):
    nodes = [np.asarray(roots, dtype=np.int64)]; masks = []
    for fanout in fanouts:
        out = []; ms = []
        for v in nodes[-1]:
            neighbors = _unique_neighbors(adjacency, v) if v != n else np.empty(0, dtype=np.int64)
            if len(neighbors) > fanout:
                prob = None if known_y is None else causal_probabilities(neighbors, known_y)
                neighbors = rng.choice(neighbors, fanout, replace=False, p=prob)
            a,b = _pad(neighbors, fanout, n); out.append(a); ms.append(b)
        nodes.append(np.concatenate(out)); masks.append(np.concatenate(ms))
    return nodes,masks


class RLSage(nn.Module):
    

    def __init__(self, d, c, fanouts, hidden=128):
        super().__init__(); self.fanouts=fanouts
        self.self1=nn.Linear(d,hidden,bias=False); self.neigh1=nn.Linear(d,hidden,bias=False)
        self.self2=nn.Linear(hidden,hidden,bias=False); self.neigh2=nn.Linear(hidden,hidden,bias=False)
        self.aux=nn.Linear(hidden,c); self.classifier=nn.Linear(hidden,c)
    @staticmethod
    def aggregate(a,b,mask,fanout,self_l,neigh_l):
        b=b.reshape(len(a),fanout,-1); m=mask.reshape(len(a),fanout,1)
        mean=(b*m).sum(1)/m.sum(1).clamp_min(1)
        return F.normalize(F.relu(self_l(a)+neigh_l(mean)),dim=1)
    def forward(self,x,m,with_aux=False):
        first=[self.aggregate(x[i],x[i+1],m[i],self.fanouts[i],self.self1,self.neigh1) for i in range(2)]
        z=self.aggregate(first[0],first[1],m[0],self.fanouts[0],self.self2,self.neigh2)
        final=self.classifier(z)
        return (self.aux(first[0]),final) if with_aux else final


class ValueRegressor(nn.Module):
    
    def __init__(self,d):
        super().__init__(); self.linear=nn.Linear(2*d,1)
        
        nn.init.constant_(self.linear.bias, .1)
    def forward(self,a,b):
        return torch.exp(F.relu(self.linear(torch.cat((a,b),1))).clamp(max=20)).squeeze(1)
    @torch.no_grad()
    def neighbor_cost(self,x,device):
        
        
        
        
        w=self.linear.weight.detach().cpu().numpy()[0]; d=x.shape[1]
        return (x@w[:d]+float(self.linear.bias.item()), x@w[d:])


def sample_rl(roots,fanouts,adj,n,rng,costs):
    nodes=[np.asarray(roots,dtype=np.int64)]; masks=[]
    for fanout in fanouts:
        out=[]; ms=[]
        for v in nodes[-1]:
            cand=_unique_neighbors(adj,v) if v!=n else np.empty(0,dtype=np.int64)
            if len(cand)>fanout:
                cand=rng.permutation(cand)
                value=np.maximum(costs[0][v]+costs[1][cand],0)
                cand=cand[np.argsort(value,kind='stable')[:fanout]]
            a,b=_pad(cand,fanout,n);out.append(a);ms.append(b)
        nodes.append(np.concatenate(out));masks.append(np.concatenate(ms))
    return nodes,masks


def sage_run(name,data,a,b,seed,args):
    set_seed(seed); device=torch.device(args.device)
    tr,va,te=_validate_masks(data,len(data.x)); n=len(a); fanouts=[25,10]
    labels=training_labels(data); c=int(labels.max())+1
    x=normalize_features(a); xt=x if a is b else normalize_features(b)
    y=torch.as_tensor(labels,device=device)
    val_y=np.asarray(data.y[va]); test_y=lambda: np.asarray(data.y[te])
    batch_rng=np.random.default_rng(seed+1000003); srng=np.random.default_rng(seed+2000003)
    causal=labels if name=='C-GraphSAGE' else None
    def choose(roots,rng,cost=None):
        if cost is not None: return sample_rl(roots,fanouts,data.adjacency_dict,n,rng,cost)
        return sample_sage(roots,fanouts,data.adjacency_dict,n,rng,causal)
    def forward(model,roots,features,rng,cost=None,aux=False):
        nodes,masks=choose(roots,rng,cost); ft,mt=tensorize(features,nodes,masks,device)
        return (model(ft,mt,with_aux=aux) if isinstance(model,RLSage) else model(ft,mt)),nodes,masks
    @torch.no_grad()
    def evaluate(model,idx,features,truth,cost=None,offset=0):
        model.eval(); rng=np.random.default_rng(seed+4000037+offset); preds=[]
        for start in range(0,len(idx),args.eval_batch_size):
            z,_,_=forward(model,idx[start:start+args.eval_batch_size],features,rng,cost)
            preds.append(z.argmax(1).cpu().numpy())
        return float(np.mean(np.concatenate(preds)==truth()))
    def new_model():
        if name=='RL-GraphSAGE': return RLSage(x.shape[1],c,fanouts,args.hidden).to(device)
        return GraphSage(x.shape[1],[args.hidden,c],fanouts).to(device)
    def fit(model,cost=None,collect=False):
        opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=5e-4)
        best=-1; state=None; sums=defaultdict(float); visits=defaultdict(int)
        for epoch in range(args.epochs):
            model.train()
            for _ in range(args.batches_per_epoch):
                roots=batch_rng.choice(tr,args.batch_size,replace=len(tr)<args.batch_size)
                logits,nodes,masks=forward(model,roots,x,srng,cost,aux=collect)
                if collect:
                    h1,h2=logits; l1=F.cross_entropy(h1,y[roots],reduction='none'); l2=F.cross_entropy(h2,y[roots],reduction='none')
                    
                    
                    costs=(l1+.9*l2).detach().cpu().numpy()
                    for v,us,ms,value in zip(roots,nodes[1].reshape(-1,fanouts[0]),masks[0].reshape(-1,fanouts[0]),costs):
                        for u in us[ms.astype(bool)]:
                            k=(int(v),int(u)); sums[k]+=float(value); visits[k]+=2
                    loss=(l1+l2).mean()
                else: loss=F.cross_entropy(logits,y[roots])
                opt.zero_grad();loss.backward();opt.step()
            if not collect:
                acc=evaluate(model,va,x,lambda:val_y,cost)
                if acc>best: best=acc;state=copy.deepcopy(model.state_dict())
        if collect: return sums,visits
        model.load_state_dict(state); return model
    if name=='RL-GraphSAGE':
        sums,visits=fit(new_model(),collect=True)
        reg=ValueRegressor(x.shape[1]).to(device)
        if not sums: raise RuntimeError('No RL training edge observations')
        pairs=np.asarray(list(sums),dtype=np.int64)
        target=np.array([sums[tuple(k)]/visits[tuple(k)] for k in pairs],dtype=np.float32)
        opt=torch.optim.Adam(reg.parameters(),lr=.001)
        for _ in range(args.rl_regressor_epochs):
            for ids in np.array_split(batch_rng.permutation(len(pairs)),max(1,math.ceil(len(pairs)/512))):
                p=pairs[ids]; t=torch.as_tensor(target[ids],device=device)
                pred=reg(torch.as_tensor(x[p[:,0]],device=device),torch.as_tensor(x[p[:,1]],device=device))
                loss=F.mse_loss(pred,t);opt.zero_grad();loss.backward();opt.step()
        train_cost=reg.neighbor_cost(x,device); test_cost=reg.neighbor_cost(xt,device)
        model=fit(new_model(),train_cost)
        return evaluate(model,te,xt,test_y,test_cost,7919)
    model=fit(new_model());return evaluate(model,te,xt,test_y,offset=7919)


def adjacency(data):
    n=len(data.x)
    row=np.repeat(np.arange(n,dtype=np.int64),[len(data.adjacency_dict.get(i,[])) for i in range(n)])
    col=np.fromiter((v for i in range(n) for v in data.adjacency_dict.get(i,[])),dtype=np.int64,count=len(row))
    a=sp.csr_matrix((np.ones(len(row),dtype=np.float32),(row,col)),shape=(n,n))
    a=a.maximum(a.T); a.setdiag(1); a.data[:]=1; a.eliminate_zeros(); return a


def norm_adj(a):
    d=np.asarray(a.sum(1)).ravel(); s=sp.diags(1/np.sqrt(np.maximum(d,1)))
    return (s@a@s).tocoo()


def sparse_tensor(a,device):
    a=a.tocoo(); return torch.sparse_coo_tensor(np.vstack((a.row,a.col)),a.data,a.shape,device=device,dtype=torch.float32).coalesce()


class GCN(nn.Module):
    def __init__(self,d,c,hidden=128):
        super().__init__();self.a=nn.Linear(d,hidden,bias=False);self.b=nn.Linear(hidden,c,bias=False)
        nn.init.xavier_uniform_(self.a.weight);nn.init.xavier_uniform_(self.b.weight)
    def forward(self,x,adj):
        x=F.dropout(x,.5,self.training); x=F.relu(torch.sparse.mm(adj,self.a(x)))
        return torch.sparse.mm(adj,self.b(F.dropout(x,.5,self.training)))


class AttentionHead(nn.Module):
    def __init__(self,d,h):
        super().__init__(); self.lin=nn.Linear(d,h,bias=False);self.left=nn.Parameter(torch.empty(h));self.right=nn.Parameter(torch.empty(h));self.bias=nn.Parameter(torch.zeros(h))
        nn.init.xavier_uniform_(self.lin.weight);nn.init.xavier_uniform_(self.left[None,:]);nn.init.xavier_uniform_(self.right[None,:])
    def forward(self,x,edges):
        row,col=edges; z=self.lin(x); e=F.leaky_relu((z@self.left)[row]+(z@self.right)[col],.2)
        w=segment_softmax(e,row,len(x)); w=F.dropout(w,.5,self.training)
        adj=torch.sparse_coo_tensor(edges,w,(len(x),len(x))).coalesce()
        return torch.sparse.mm(adj,z)+self.bias


def segment_softmax(v,row,n):
    maxval=torch.full((n,),-torch.inf,device=v.device,dtype=v.dtype)
    maxval.scatter_reduce_(0,row,v.detach(),reduce='amax',include_self=True)
    ex=(v-maxval[row]).exp();den=torch.zeros_like(maxval).index_add_(0,row,ex)
    return ex/den[row].clamp_min(1e-20)


class GAT(nn.Module):
    def __init__(self,d,c):
        super().__init__();self.first=nn.ModuleList([AttentionHead(d,16) for _ in range(8)]);self.second=nn.ModuleList([AttentionHead(128,c) for _ in range(3)])
    def forward(self,x,edges):
        x=F.dropout(x,.5,self.training); h=F.elu(torch.cat([head(x,edges) for head in self.first],1)); h=F.dropout(h,.5,self.training)
        return torch.stack([head(h,edges) for head in self.second]).mean(0)


class GCNSS(nn.Module):
    
    def __init__(self,d,c,encoder_type):
        super().__init__();self.encoder_type=encoder_type; self.a=nn.Linear(d,128);self.b=nn.Linear(128,c);self.p1=nn.Linear(128,128);self.p2=nn.Linear(128,128)
        for layer in (self.a,self.b) if encoder_type==2 else (self.a,):
            bound=1/math.sqrt(layer.out_features)
            nn.init.uniform_(layer.weight,-bound,bound);nn.init.uniform_(layer.bias,-bound,bound)
    def forward(self,x,adj):
        out=torch.sparse.mm(adj,F.linear(x,self.a.weight))+self.a.bias
        h=F.dropout(F.relu(out),.5,self.training)
        if self.encoder_type==2: logits=torch.sparse.mm(adj,F.linear(h,self.b.weight))+self.b.bias
        else: out=torch.sparse.mm(adj,h);logits=self.b(out)
        return logits,out
    def project(self,z):return F.normalize(self.p2(F.elu(self.p1(z))),dim=1)


def contrastive_loss(z1,z2,pred,debias,chunk=256,tau=.4):
    

    if len(pred)==0:return (z1.sum()+z2.sum())*0
    def direction(a,b):
        total=0
        
        def part_explicit(u,v,aa,bb,classes,all_classes):
            pos=torch.exp((u*v).sum(1,keepdim=True)/tau);mask=classes[:,None]!=all_classes[None,:]
            neg=((torch.exp(u@aa.T/tau)+torch.exp(u@bb.T/tau))*mask).sum(1,keepdim=True);count=2*mask.sum(1,keepdim=True)
            neg=torch.maximum((neg-pos*count*debias)/(1-debias),count*math.exp(-1/tau))
            return torch.log1p(neg/pos).sum()
        for start in range(0,len(pred),chunk):
            s=slice(start,start+chunk)
            total=total+checkpoint(part_explicit,a[s],b[s],a,b,pred[s],pred,use_reentrant=False)
        return total/len(pred)
    return (direction(z1,z2)+direction(z2,z1))/2


def fullgraph_run(name,data,a,b,seed,args,dataset):
    set_seed(seed);device=torch.device(args.device);tr,va,te=_validate_masks(data,len(a)); c=int(data.y[tr].max())+1
    y=torch.as_tensor(data.y[tr],device=device); val=torch.as_tensor(data.y[va],device=device)
    aa=adjacency(data); adj=sparse_tensor(norm_adj(aa),device); edges=adj.indices();x=torch.as_tensor(normalize_features(a),device=device);xt=x if a is b else torch.as_tensor(normalize_features(b),device=device)
    if name=='GCN':model=GCN(x.shape[1],c).to(device)
    elif name=='GAT':model=GAT(x.shape[1],c).to(device)
    else:model=GCNSS(x.shape[1],c,GCNSS_PARAMS[dataset][0]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.005 if name=='GAT' else .01,weight_decay=5e-4)
    def forward(f):
        z=model(f,edges if name=='GAT' else adj);return z[0] if name=='GCNSS' else z
    best=-1;state=None
    for epoch in range(args.epochs):
        model.train();opt.zero_grad();logits=forward(x);loss=F.cross_entropy(logits[tr],y)
        if name=='GCNSS':
            selection=torch.rand(len(x),device=device)<.6;pred=logits.detach()[selection].argmax(1)
            def augment(p):return x*(torch.rand(x.shape[1],device=device)>=p)
            _,o1=model(augment(.3),adj);_,o2=model(augment(.4),adj)
            _,d,warmup=GCNSS_PARAMS[dataset]
            cl=contrastive_loss(model.project(o1)[selection],model.project(o2)[selection],pred,d,args.contrastive_chunk)
            loss=loss+(.0001 if epoch<=warmup else .8)*cl
        loss.backward();opt.step();model.eval()
        with torch.no_grad():score=(forward(x)[va].argmax(1)==val).float().mean().item()
        if score>best:best=score;state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state);model.eval()
    with torch.no_grad():prediction=forward(xt)[te].argmax(1).cpu().numpy()
    return float(np.mean(prediction==data.y[te]))




RN_PARAMS={'cora':(.5,2,.01,.01),'citeseer':(.5,1.5,.01,40),
           'pubmed':(.5,100,.001,.001),'coauthor-cs':(.5,40,1e-5,1e-4),
           'ogbn-arxiv':(.5,40,1e-5,1e-4)}

def renode_weights(a,tr,y,c,lo,hi,alpha=.15):
    



    from scipy.sparse.linalg import cg
    a=a.copy();a.setdiag(0);a.eliminate_zeros()
    norm=norm_adj(a).astype(np.float64).tocsr(); n=a.shape[0]
    system=sp.eye(n,format='csr')-(1-alpha)*norm
    seed=np.zeros((n,c),np.float64)
    for cls in range(c):
        ix=tr[y==cls]
        if len(ix): seed[ix,cls]=1/len(ix)
    def diffuse(rhs):
        try: sol,info=cg(system,alpha*rhs,rtol=1e-9,atol=0,maxiter=1000)
        except TypeError:sol,info=cg(system,alpha*rhs,tol=1e-9,maxiter=1000)
        if info:raise RuntimeError(f'PPR solve did not converge: {info}')
        return sol
    influence=np.column_stack([diffuse(diffuse(seed[:,i])) for i in range(c)])
    scores=influence[tr].sum(1)-influence[tr,y]
    ranks=np.empty(len(tr),dtype=np.int64);ranks[np.argsort(scores,kind='stable')]=np.arange(len(tr))
    return (lo+.5*(hi-lo)*(1+np.cos(np.pi*ranks/len(tr)))).astype(np.float32)


class RNGLCNMR(nn.Module):
    



    def __init__(self,d,c):
        super().__init__();self.q=nn.Linear(d,70,bias=False);self.a=nn.Linear(70,1,bias=False);self.g1=nn.Linear(d,30,bias=False);self.g2=nn.Linear(30,c,bias=False)
        for module in [self.q,self.a,self.g1,self.g2]:nn.init.xavier_uniform_(module.weight)
    def forward(self,x,edges):
        row,col=edges;h=self.q(F.dropout(x,.6,self.training));diff=h[row]-h[col]
        w=segment_softmax(F.relu(self.a(diff.abs()).squeeze(-1)),row,len(x))
        
        s=torch.sparse_coo_tensor(edges,w,(len(x),len(x))).coalesce()
        z=F.relu(torch.sparse.mm(s,self.g1(F.dropout(x,.6,self.training))))
        logits=torch.sparse.mm(s,self.g2(F.dropout(z,.6,self.training)))
        
        
        graph=(w*diff.square().sum(1)).sum()+w.square().sum()
        p=logits.softmax(1); smooth=.5*(w*(p[row]-p[col]).square().sum(1)).sum()
        return logits,graph,smooth


def rn_run(data,a,b,seed,args,dataset):
    set_seed(seed);device=torch.device(args.device);tr,va,te=_validate_masks(data,len(a));yt=np.asarray(data.y[tr]);c=int(yt.max())+1
    lo,hi,l1,l2=RN_PARAMS[dataset]; adj=adjacency(data)
    weights=torch.as_tensor(renode_weights(adj,tr,yt,c,lo,hi),device=device)
    edges=sparse_tensor(adj,device).indices(); y=torch.as_tensor(yt,device=device);val=torch.as_tensor(data.y[va],device=device)
    x=torch.as_tensor(normalize_features(a),device=device);xt=x if a is b else torch.as_tensor(normalize_features(b),device=device)
    model=RNGLCNMR(x.shape[1],c).to(device);opt=torch.optim.Adam(model.parameters(),lr=.005,weight_decay=1e-4)
    best=-1;state=None
    for epoch in range(args.epochs):
        model.train();opt.zero_grad();z,g,s=model(x,edges)
        loss=(F.cross_entropy(z[tr],y,reduction='none')*weights).mean()+l1*g+l2*s
        loss.backward();opt.step();model.eval()
        with torch.no_grad():score=(model(x,edges)[0][va].argmax(1)==val).float().mean().item()
        if score>best:best=score;state=copy.deepcopy(model.state_dict())
        if (epoch+1)%100==0:
            for pg in opt.param_groups:pg['lr']*=.9
    model.load_state_dict(state);model.eval()
    with torch.no_grad():pred=model(xt,edges)[0][te].argmax(1).cpu().numpy()
    return float(np.mean(pred==data.y[te]))


def run_one(name,data,a,b,seed,args,dataset):
    if name=='CoCa-GraphSAGE':
        return train_once(data,seed,[10,10],[10,10],args.hidden,args.epochs,args.batches_per_epoch,args.batch_size,args.eval_batch_size,.01,5e-4,torch.device(args.device),train_features=a,test_features=b)
    if name in ('GraphSAGE','C-GraphSAGE','RL-GraphSAGE'):return sage_run(name,data,a,b,seed,args)
    if name in ('GCN','GAT','GCNSS'):return fullgraph_run(name,data,a,b,seed,args,dataset)
    if name=='RN-GLCNMR':return rn_run(data,a,b,seed,args,dataset)
    raise ValueError(name)


def main():
    p=argparse.ArgumentParser(description='Eight-model robustness experiments on all five datasets. No clean/zero-ratio runs.')
    p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--data-root', required=True, help='Local dataset path; no network download.');p.add_argument('--models',nargs='+',choices=MODELS)
    p.add_argument('--num-runs',type=int,default=10);p.add_argument('--master-seed',type=int,default=None);p.add_argument('--seeds',nargs='+',default=None,help='Replay explicit seeds (space- or comma-separated)');p.add_argument('--ratios',nargs='+',type=float,choices=RATIOS,default=list(RATIOS));p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--batches-per-epoch',type=int,default=20);p.add_argument('--batch-size',type=int,default=50);p.add_argument('--eval-batch-size',type=int,default=64);p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--rl-regressor-epochs',type=int,default=50);p.add_argument('--contrastive-chunk',type=int,default=256);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--pubmed-binary-presence',action='store_true',help='Explicitly binarize Pubmed nonzero feature entries before XOR; use only if this is the intended protocol.')
    p.add_argument('--audit-only',action='store_true',help='Print actual degree/enumeration counts instead of running experiments.')
    p.add_argument('--allow-impractical-exact',action='store_true',help='Acknowledge the measured exact-CoCa workload; no coalitions are truncated.')
    args=p.parse_args();names=models_for_dataset(args.dataset,args.models)
    try:
        args.seeds, master_seed = resolve_run_seeds(args.num_runs, args.seeds, args.master_seed)
    except ValueError as exc:
        p.error(str(exc))
    if len(set(names))!=len(names) or len(set(args.seeds))!=len(args.seeds) or len(set(args.ratios))!=len(args.ratios) or len(set(args.modes))!=len(args.modes):p.error('Duplicate model/seed/ratio/mode.')
    if min(args.epochs,args.batches_per_epoch,args.batch_size,args.eval_batch_size,args.hidden,args.rl_regressor_epochs,args.contrastive_chunk)<1 or min(args.seeds)<0 or max(args.seeds)>=2**32:p.error('Positive training settings and nonnegative seeds required.')
    data=load_dataset(args.dataset,args.data_root)
    degrees=np.array([len(data.adjacency_dict.get(i,[])) for i in range(len(data.x))],dtype=np.int64)
    counts=[int(t)*math.comb(int(t)-1,9) for t in degrees if t>10]
    worst=max(counts,default=0)
    if args.audit_only:
        print(f'{args.dataset}: n={len(degrees)}, max_degree={degrees.max()}, nodes_degree_gt_10={len(counts)}, max_candidate_coalitions={worst}, all_nodes_one_layer={sum(counts)}')
        return
    
    
    
    if 'CoCa-GraphSAGE' in names and worst>=10**12 and not args.allow_impractical_exact:
        p.error(f'Exact CoCa: observed maximum degree {degrees.max()}, {worst:,} candidate-context terms for one center. No truncation is allowed. Use --audit-only to inspect, or --allow-impractical-exact to explicitly run the original exhaustive algorithm. Other models can be run with --models.')
    if args.pubmed_binary_presence:
        if args.dataset!='pubmed':p.error('Binarization flag is for Pubmed only.')
        data=data._replace(x=(data.x!=0).astype(np.float32))
    clean=validate_features(data.x,args.dataset)
    
    print(describe_run_seeds(args.seeds, master_seed), file=sys.stderr, flush=True)
    result={(n,m,r):[] for n in names for m in args.modes for r in args.ratios}
    for seed in args.seeds:
        for ratio in args.ratios:
            noisy=generate_perturbed_features(clean,args.dataset,ratio,seed)
            for mode in args.modes:
                a,b=get_phase_features(clean,noisy,mode)
                for name in names:
                    acc=run_one(name,data,a,b,seed,args,args.dataset)
                    if not np.isfinite(acc) or not 0<=acc<=1:raise RuntimeError(f'{name}: invalid accuracy {acc}')
                    result[name,mode,ratio].append(100*acc)
    def fmt(a):return f'{np.mean(a):.1f}±{np.std(a,ddof=1):.1f}' if len(a)>1 else f'{a[0]:.1f} (single run)'
    titles={'both':'Test data perturbed','train_only':'Test data non perturbed','test_only':'Train data non perturbed'}
    print(f'{args.dataset} | Accuracy (%)')
    for mode in args.modes:
        print('\n'+titles[mode]);print('Model | '+' | '.join(str(r) for r in args.ratios))
        for name in names:print(name+' | '+' | '.join(fmt(result[name,mode,r]) for r in args.ratios))

if __name__=='__main__':main()
