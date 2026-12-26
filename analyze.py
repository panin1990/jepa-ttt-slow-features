"""Analyze only complete paired stages, using the fixed stream resampling table."""
from pathlib import Path
import hashlib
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





def passes(estimate,lower):
    return bool(estimate>=5 and lower>0)


def analyze(model):
    folder=Path(__file__).resolve().parent/'data'
    indices=np.random.default_rng(3072).integers(12,size=(100000,12))
    out={}
    for gain in (7,10):
        coords=[]; rows=[]; data=[]; mech=[]
        for s in range(12):
            with np.load(folder/f'{model}_{gain}_{s:02}.npz') as f:
                assert f['model']==model and f['stream']==s and f['gain']==gain/10
                assert f['seed']==69000000+1024*s
                coords.append(f['pairs']); cells={}
                for arm in ('start','cem_l2','cem_sfa','random_l2'):
                    if arm!='start':
                        loss=f[arm+'_losses'];assert loss.shape==(131,) and np.isfinite(loss).all()
                    for step in ([0] if arm=='start' else [64] if arm=='random_l2' else [8,16,32,64]):
                        key=f'{arm}_{step}'
                        assert len(f[key+'_hash'].item())==64
                        for (search,metric),n in grid(arm,step).items():
                            k=f'{key}_{search}_{metric}'; hits=f[k]
                            assert hits.shape==(n,) and hits.dtype.kind=='i' and np.all((hits>=0)&(hits<=150))
                            cells[k]=hits>0
                data.append(cells)
                h=np.array([[cells[f'{k}_cem_{metric}'] for metric in ('l2','train')] for k in ('start_0','cem_l2_64','cem_sfa_64')])
                rows.append(interaction(h))
                before,after=f['start_0_diag'],f['cem_l2_64_diag']
                assert before.shape==after.shape==(8,7,64) and np.isfinite([before,after]).all()
                assert np.array_equal(before[:,[2,5,6]],after[:,[2,5,6]])
                mech.append([[[[r[i].mean(),agreement(r[i+2],r[i+1]),r[6,r[i+1].argmin()]] for i in (0,3)] for r in a] for a in (before,after)])
        assert hashlib.sha256(np.stack(coords).tobytes()).hexdigest()=='2f4f6201e8735598930d847fc6ed293920a0a39bb04c1cd08bdc3d4f089224e0'
        def summary(x):
            draws=x[indices].mean(1)
            return dict(pp=x.mean(),ci95=np.percentile(draws,[2.5,97.5]).tolist(),ci7=np.percentile(draws,[2.5/7,100-2.5/7]).tolist(),streams=x.tolist(),positive=int((x>0).sum()),median=np.median(x),loo=((x.sum()-x)/11).tolist())
        v={k:np.stack([d[k] for d in data]) for k in data[0]}
        def difference(arm,search,metric,n=8):
            return 100*(v[arm+'_'+search+'_'+metric][:,:n].mean(1)-v[arm+'_'+search+'_l2'][:,:n].mean(1))
        def delta(arm,search='cem',metric='train',n=8):
            return difference(arm,search,metric,n)-difference('start_0',search,metric,n)
        main=delta('cem_l2_64',n=64);np.testing.assert_array_equal(main,rows)
        r=dict(primary=summary(main),sfa_collection=summary(delta('cem_sfa_64',n=64)),counts={k:int(x.sum()) for k,x in v.items()},mechanism=np.mean(mech,axis=(0,2)).tolist(),controls={})
        for arm in ('cem_l2_64','random_l2_64'):
            for search in ('random','cem','iid'):
                if search=='iid' and arm=='random_l2_64':continue
                for metric in ('train','random'):
                    if search=='iid' and metric=='random':continue
                    r['controls'][arm+'_'+search+'_'+metric]=summary(delta(arm,search,metric))
            for metric in ('train','random'):
                r['controls'][arm+'_search_difference_'+metric]=summary(delta(arm,'cem',metric)-delta(arm,'random',metric))
        for arm in ('cem_l2','cem_sfa'):
            r[arm+'_curve']=[summary(delta(f'{arm}_{j}')) for j in (8,16,32,64)]
        out[str(gain)]=r
    p=out['7']['primary'];out['pass_stage1']=passes(p['pp'],p['ci95'][0]) if model=='3073' else None
    return out


def report(results):
    import csv
    root = Path(__file__).resolve().parent
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="480" viewBox="0 0 920 480">',
           '<rect width="920" height="480" fill="#f7fafc"/>',
           '<g font-family="Arial,sans-serif" fill="#142b40" font-size="16">',
           '<text x="30" y="36" font-size="22" font-weight="bold">Change in the SFA advantage over L2 after adaptation</text>',
           '<text x="30" y="64">TwoRoom · CEM 300 × 30 · experience collected with L2 · percentage points</text>']
    for i in range(0,81,20):
        x=250+7*i
        svg.append(f'<path d="M{x} 98v308" stroke="#cbd5df"/><text x="{x}" y="91" text-anchor="middle">{i}</text>')
    with (root/'results.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('model gain before_L2 before_SFA after_L2 after_SFA n interaction_pp lower upper positive_streams'.split())
        for j,(model,res) in enumerate(results.items()):
            for i,g in enumerate(('7','10')):
                row=res[g]; p=row['primary']; main=(model,g)==('3073','7')
                lo,hi=p['ci95' if main else 'ci7']; est=p['pp']
                hits=[row['counts'][arm+'_cem_'+metric] for arm in ('start_0','cem_l2_64') for metric in ('l2','train')]
                writer.writerow([model,int(g)/10,*hits,768,est,lo,hi,p['positive']])
                print(model,g,hits,round(est,2),round(lo,2),round(hi,2),p['positive'],passes(est,lo))
                y=116+78*j+30*i; color=('#006c70','#754c99')[i]
                label='Original LeWM' if model=='lewm' else 'SADL '+model
                if not i:
                    svg.append(f'<text x="30" y="{y+20}" font-weight="bold">{label}</text>')
                svg.append(f'<text x="175" y="{y+5}" fill="{color}">×{int(g)/10}</text><path d="M{250+7*lo} {y}H{250+7*hi}" stroke="{color}" stroke-width="4"/><circle cx="{250+7*est}" cy="{y}" r="7" fill="{color}"/><text x="{266+7*hi}" y="{y+5}">+{est:.2f}</text>')
    svg.append('<text x="30" y="438" font-size="15">×0.7 = weakened movement · ×1.0 = standard movement · 12 paired streams per row</text><text x="30" y="462" font-size="15">Stream bootstrap: 95% for SADL 3073 ×0.7; Bonferroni-adjusted for the other seven comparisons.</text></g></svg>')
    (root/'interaction.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    report({m:analyze(m) for m in ('3072','3073','3074','lewm')})
