"""Paired CEM adaptation study. No outcome reporting on the GPU."""
from pathlib import Path
import hashlib
import os
import numpy as np


def agreement(actual, predicted):
    i,j = np.triu_indices(len(actual),1)
    x,y = np.asarray(actual),np.asarray(predicted)
    delta = np.sign(x[i]-x[j])
    order = delta*np.sign(y[i]-y[j])
    return (1+order[delta!=0].mean())/2


def interaction(h):
    if h.shape!=(3,2,64) or h.dtype!=np.bool_:
        raise ValueError('incomplete stream')
    d = np.diff(h.mean(-1),axis=1)[:,0]
    return 100*(d[1]-d[0])


def grid(arm, step):
    tasks = {('cem',k):8 for k in ('l2','train')}
    if step in (0,64):
        if arm!='cem_sfa':
            searches = ('cem','random') if arm=='random_l2' else ('cem','random','iid')
            tasks.update({(s,k):8 for s in searches for k in ('l2','train','random')
                          if (s,k)!=('iid','random')})
        if arm!='random_l2':
            tasks.update({('cem',k):64 for k in ('l2','train')})
    return tasks


def digest(net):
    sha = hashlib.sha256()
    for name,v in net.state_dict().items():
        sha.update(name.encode()); sha.update(v.detach().cpu().numpy().tobytes())
    return sha.hexdigest()


def choose(m, pos, target, seed, search, metric):
    import cem, online, torch
    with torch.inference_mode():
        z,g = online._codes(m,[pos,target]).cuda()
        finite = torch.tensor(True,device='cuda')
        def cost(a):
            d = m.roll(z,a)-g
            if metric!='l2':
                d = d@m.fit[metric]
            val = d.square().sum(-1)
            finite.logical_and_(torch.isfinite(val).all())
            return val
        if search=='cem':
            plan = cem.plan(cost,seed=seed,device='cuda')*m.std+m.mu
        elif search=='random':
            raw = torch.as_tensor(m.random(seed),device='cuda')
            plan = raw[cost((raw-m.mu)/m.std).argmin()]
        elif search=='iid':
            rng = torch.Generator(device='cuda').manual_seed(seed)
            a = torch.randn(9000,25,2,device='cuda',generator=rng)
            plan = a[torch.cat([cost(b) for b in a.split(300)]).argmin()]*m.std+m.mu
        else:
            raise ValueError(search)
        if not finite.item() or not torch.isfinite(plan).all():
            raise FloatingPointError('invalid decision')
        return plan.cpu().numpy()


def episode(m, pair, gain, seed, search, metric, learner=None):
    import online
    pos,target = pair
    losses = []
    for step in range(6):
        cmd = choose(m,pos,target,seed+step,search,metric)
        path = online._execute(m,pos,cmd,gain)
        if not np.isfinite(path).all():
            raise FloatingPointError('invalid path')
        if learner is None:
            hit = np.flatnonzero(np.linalg.norm(path-target,axis=1)<16)
            if len(hit):
                return 25*step+int(hit[0])+1
        else:
            frames = online._codes(m,np.vstack([pos,path[:-1]])).numpy()
            loss = learner.observe(frames,cmd)
            if loss is not None:
                losses.append(loss)
        pos = path[-1]
    return 0 if learner is None else losses


def diagnostic(m, pairs, gain, seed):
    import torch,online
    rows = []
    with torch.inference_mode():
        for j,(pos,target) in enumerate(pairs[:8]):
            a = m.random(seed+6*j)
            ends = np.stack([online._execute(m,pos,b,gain)[-1] for b in a])
            z,g = online._codes(m,[pos,target]).cuda()
            y = online._codes(m,ends).cuda()
            pred = m.roll(z,(torch.as_tensor(a,device='cuda')-m.mu)/m.std)
            delta = torch.stack([pred-y,pred-g,y-g])
            row = torch.cat([delta.square().sum(-1),(delta@m.fit['train']).square().sum(-1)]).cpu().numpy()
            rows.append(np.vstack([row,np.linalg.norm(ends-target,axis=1)]))
    out = np.stack(rows)
    if not np.isfinite(out).all():
        raise FloatingPointError('invalid diagnostic')
    return out


def run(name,stream,gain):
    import bridge,online,ttt,torch
    assert name in ('3072','3073','3074','lewm') and 0<=stream<12 and gain in (.7,1.)
    root = Path('public').resolve()
    pairs = bridge.tasks(root,68000000+stream,128)
    train,test = pairs[:64],pairs[64:]
    seed = 69000000+1024*stream
    result = dict(pairs=pairs,model=name,stream=stream,gain=gain,seed=seed,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),manifest=hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest())
    dest = Path('results')/f'{name}_{round(10*gain)}_{stream:02}.npz'
    if dest.exists():
        raise FileExistsError(dest)
    def evaluate(arm,n):
        key = f'{arm}_{n}'
        signature = digest(m._net)
        for (search,metric),count in grid(arm,n).items():
            result[f'{key}_{search}_{metric}'] = np.array([episode(m,pair,gain,seed+384+6*j,search,metric) for j,pair in enumerate(test[:count])],dtype=np.int16)
        if arm=='start' or (arm=='cem_l2' and n==64):
            result[key+'_diag'] = diagnostic(m,test,gain,seed+384)
        assert signature==digest(m._net)
        result[key+'_hash'] = signature
        print(dest,arm,n,flush=True)
    for arm in ('cem_l2','cem_sfa','random_l2'):
        torch.manual_seed(42)
        m = bridge.load(root,name,'cuda',keys=('P',))
        m.fit['train'] = m.fit.pop('P')
        with np.load(f'{name}-random.npz') as f:
            m.fit['random'] = torch.as_tensor(f['P'],device='cuda')
        net=m._net
        if name=='lewm':
            net.shared_core=net.predictor
            net.predictor_output=torch.nn.Identity()
        learner=ttt.Learner(net,m.mu,m.std,(np.eye(192)/np.sqrt(192)).astype('f'),seed=70000000+stream)
        if arm=='cem_l2':
            evaluate('start',0)
        assert digest(net)==result['start_0_hash']
        losses=[]
        for j,pair in enumerate(train):
            losses.extend(episode(m,pair,gain,seed+6*j,'random' if arm=='random_l2' else 'cem','train' if arm=='cem_sfa' else 'l2',learner))
            if j+1==64 or (arm!='random_l2' and j+1 in (8,16,32)):
                evaluate(arm,j+1)
        assert len(losses)==131 and len(learner.replay)==8384 and np.isfinite(losses).all()
        assert digest(net)!=result['start_0_hash']
        result[arm+'_losses']=np.array(losses)
        del learner,net,m
    tmp=dest.with_suffix('.partial')
    with tmp.open('xb') as f:
        np.savez(f,**result)
    os.rename(tmp,dest)


if __name__=='__main__':
    import torch,sys
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    for index in map(int,sys.argv[2:]):
        run(sys.argv[1],index//2,(.7,1.)[index%2])
