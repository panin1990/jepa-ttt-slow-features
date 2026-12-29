"""Encode shared RGB segments with the frozen model in public/."""
from pathlib import Path
import numpy as np


def save(out, model, stream, frames, actions, encode):
    count = 4 if stream == 12 else 128
    x, a = frames[:count], actions[:count]
    if x.shape[:2] != (count,75) or a.shape != (count,75,2) or not np.isfinite(a).all():
        raise ValueError('incomplete offline input')
    z = np.asarray(encode(x.reshape(-1,*x.shape[2:])))
    if z.shape != (count*75,192) or not np.isfinite(z).all():
        raise ValueError('invalid offline codes')
    with (out/f'{stream}.npz').open('xb') as f:
        np.savez(f,model=model,stream=stream,z=z.reshape(count,75,192),a=a.astype('f'))


if __name__=='__main__':
    import sys,torch,bridge
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    model=sys.argv[1]
    net=bridge.load(Path('public'),model,'cuda',keys=('P',))
    out=Path('offline');out.mkdir(exist_ok=True)
    for stream in map(int,sys.argv[2:]):
        with np.load(Path('../raw')/f'{stream}.npz') as f:
            save(out,model,stream,f['frames'],f['actions'],net.encode)
