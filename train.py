"""Native Windows ARM64 PyTorch PPO with the Unity Crawler rigid-body simulation."""
import argparse, ctypes, hashlib, json, math, platform, socket, struct, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--player',type=Path,default=ROOT/'Build-Crawler-ARM64/CrawlerTutorial.exe')
SIZES = {'small': (96,64), 'large': (512,512,512)}
parser.add_argument('--model',choices=SIZES,default='small',help='Hidden layers for both the actor and the critic')
parser.add_argument('--updates',type=int,default=150)
parser.add_argument('--seed',type=int,default=241)
parser.add_argument('--eval',type=Path,help='Evaluate a local state_dict without training')
parser.add_argument('--compare',type=Path,help='Compare this baseline checkpoint with --eval')
parser.add_argument('--watch',action='store_true',help='Show one pair of live episodes')
parser.add_argument('--capture',action='store_true',help='Run the viewer in batch mode and save both final frames')
parser.add_argument('--run',default=time.strftime('%Y%m%d-%H%M%S'))
args = parser.parse_args()
if args.capture: args.watch=True
if args.watch and not args.compare or args.compare and not args.eval: parser.error('Use --compare initial.pt --eval policy-N.pt')
if args.updates < 1: parser.error("Specify a positive update count")
if not args.player.is_file(): parser.error('Build the ARM64 Player first or specify --player')
if not args.run or Path(args.run).name!=args.run or args.run in ('.','..'): parser.error('Use a single folder name for --run')
run = ROOT/'runs'/args.run
run.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(1)
torch.manual_seed(args.seed)

def pe_machine(path):
    with open(path,'rb') as f:
        f.seek(60)
        f.seek(int.from_bytes(f.read(4),'little')+4)
        return hex(int.from_bytes(f.read(2),'little'))

def architecture():
    process, native = ctypes.c_ushort(),ctypes.c_ushort()
    kernel = ctypes.windll.kernel32
    if not kernel.IsWow64Process2(kernel.GetCurrentProcess(),ctypes.byref(process),ctypes.byref(native)):
        raise ctypes.WinError()
    machines = {key:pe_machine(path) for key,path in {
        'python':sys.executable, 'torch_cpu':Path(torch.__file__).parent/'lib/torch_cpu.dll',
        'player':args.player}.items()}
    if process.value != 0 or native.value != 0xaa64 or set(machines.values()) != {'0xaa64'}:
        raise RuntimeError(f'Native ARM64 required: {machines}')
    return dict(machine=platform.machine(),python=platform.python_version(),torch=torch.__version__,
                device='cpu',pe=machines,emulated=False)

def receive(sock,size):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        n = sock.recv_into(view)
        if not n: raise EOFError('Player stopped. Check player.log')
        view = view[n:]
    return buf

class Unity:
    def __enter__(self):
        with socket.socket() as server:
            server.bind(('127.0.0.1',0))
            server.listen(1)
            server.settimeout(1)
            flags = ['-ppoWatch','-screen-fullscreen','0','-screen-width','1280','-screen-height','720'] if args.watch else ['-batchmode','-nographics']
            if args.capture: flags += ['-batchmode','-ppoCapture',str(run)]
            self.player = subprocess.Popen([str(args.player.resolve()),*flags,
                '-logFile',str(run/'player.log'),'-ppoPort',str(server.getsockname()[1])],
                creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                for _ in range(80):
                    try:
                        self.sock,_ = server.accept()
                        break
                    except socket.timeout:
                        if self.player.poll() is not None: raise RuntimeError('Check player.log')
                else: raise TimeoutError('Unity did not connect')
                self.sock.settimeout(45)
                self.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                magic,self.n,self.h,self.repeat,self.dt = struct.unpack('<4if',receive(self.sock,20))
                if magic!=0x41524d36 or not 1<=self.n<=32 or self.h!=64: raise ValueError('Unexpected player')
                print('Unity connected:',self.n,'crawlers,',self.h,'steps, dt',self.dt,flush=True)
                return self
            except BaseException:
                self.player.terminate()
                self.player.wait()
                raise

    def send(self,data):
        self.sock.sendall(data)
        a = torch.from_numpy(np.frombuffer(receive(self.sock,self.n*35*4),dtype='<f4').reshape(self.n,35))
        if not torch.isfinite(a).all(): raise ValueError('Non-finite simulation data')
        return a[:,3:],a[:,0],a[:,1],a[:,2]

    def __exit__(self,kind,exc,tb):
        try:
            self.sock.sendall(struct.pack('<i',0))
        except OSError: pass
        self.sock.close()
        try: code = self.player.wait(timeout=18)
        except subprocess.TimeoutExpired:
            self.player.terminate()
            self.player.wait()
            raise
        if not kind and code: raise RuntimeError(f'Unity exited {code}')

def network(outputs,gain):
    layers = []
    width = 32
    for hidden in SIZES[args.model]:
        layers.extend((nn.Linear(width,hidden),nn.Tanh()))
        width = hidden
    layers.append(nn.Linear(width,outputs))
    net = nn.Sequential(*layers)
    for layer in layers[::2]:
        nn.init.orthogonal_(layer.weight,gain if layer is layers[-1] else math.sqrt(2))
        nn.init.zeros_(layer.bias)
    return net

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = network(20,0.01)
        self.value = network(1,1.)
        self.logstd = nn.Parameter(torch.full((20,),-0.6))
    def distribution(self,x):
        return torch.distributions.Normal(self.actor(x),self.logstd.exp())

def digest(model):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.actor.parameters())).hexdigest()

@torch.no_grad()
def rollout(env,model,seed,train):
    obs,*_ = env.send(struct.pack('<ii',1,seed))
    batch = []
    for t in range(env.h):
        dist = model.distribution(obs)
        raw = dist.sample() if train else dist.mean
        # PPO ratios use the pre-tanh action. The bijection's Jacobian cancels.
        nxt,reward,progress,up = env.send(struct.pack('<i',2)+torch.tanh(raw).numpy().tobytes())
        batch.append((obs,raw,dist.log_prob(raw).sum(-1),model.value(obs).squeeze(-1),reward,up))
        obs = nxt
    states,raw,old_log,values,rewards,up = map(torch.stack,zip(*batch))
    stats = dict(mean_progress=float(progress.mean()),mean_return=float(rewards.sum(0).mean()),
                 mean_upright=float(up.mean()),per_arena=progress.tolist())
    if not train: return stats
    # Terminal boundary is exactly the fixed horizon in every arena.
    advantages = torch.zeros_like(rewards)
    gae = next_value = 0.
    for t in reversed(range(env.h)):
        delta = rewards[t]+0.99*next_value-values[t]
        gae = delta+0.99*0.95*gae
        advantages[t] = gae
        next_value = values[t]
    returns = advantages+values
    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    return stats,[x.flatten(0,1) for x in (states,raw,old_log,advantages,returns)]

def update(model,opt,batch):
    max_grad = 0.
    for _ in range(4):
        for idx in torch.randperm(len(batch[0])).split(128):
            s,a,old,adv,ret = (v[idx] for v in batch)
            dist = model.distribution(s)
            ratio = (dist.log_prob(a).sum(-1)-old).exp()
            actor = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            critic = (model.value(s).squeeze(-1)-ret).square().mean()
            loss = actor+0.5*critic-0.001*dist.entropy().sum(-1).mean()
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(),0.5,error_if_nonfinite=True)
            max_grad = max(max_grad,float(grad))
            opt.step()
    return max_grad

def main():
    start = time.monotonic()
    result = architecture()
    print(run,result,flush=True)
    model = Policy()
    result.update(model=args.model,hidden_layers=SIZES[args.model],threads=torch.get_num_threads(),
                  actor_parameters=sum(p.numel() for p in model.actor.parameters()),
                  training_parameters=sum(p.numel() for p in model.parameters()))
    print(args.model,'parameters',result['training_parameters'],flush=True)
    if args.eval: model.load_state_dict(torch.load(args.eval,map_location='cpu',weights_only=True))
    initial = digest(model)
    result.update(seed=args.seed,initial_actor=initial,eval_seed=994422,
                  task='12-unit forward goal with +/-10 deg yaw',method='custom PPO' if not args.eval else 'evaluation')
    opt = torch.optim.Adam(model.parameters(),lr=0.0008,eps=1e-5) if not args.eval else None
    with Unity() as env, (run/'metrics.jsonl').open('w') as log:
        result.update(arenas=env.n,horizon=env.h,repeat=env.repeat,physics_dt=env.dt)
        def report(i,eval_stats=None,**data):
            row=dict(update=i,transitions=i*env.h*env.n,**data)
            if eval_stats: row['evaluation']=eval_stats
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            print(i,row['transitions'],data.get('training_progress'), 'eval',eval_stats and eval_stats['mean_progress'],flush=True)
        if args.compare:
            base = Policy()
            base.load_state_dict(torch.load(args.compare,map_location='cpu',weights_only=True))
            result.update(baseline_actor=digest(base),method='paired evaluation',eval_seed=71501)
            trials=[]
            for seed in range(71501,71502 if args.watch else 71506):
                a=rollout(env,base,seed,False)
                b=rollout(env,model,seed,False)
                trials.append(dict(seed=seed,baseline=a,trained=b))
                print(seed,a['mean_progress'],b['mean_progress'],flush=True)
            result['pairs']=trials
            for name in ['baseline','trained']:
                vals=np.array([row[name]['per_arena'] for row in trials])
                result[name]=dict(n=vals.size,mean_progress=float(vals.mean()),mean_remaining=float(12-vals.mean()),
                                  within_two=int((vals>=10).sum()),minimum=float(vals.min()),maximum=float(vals.max()))
            for key in ('baseline','trained'):
                stats=result[key]
                print(f"{key:>10}  mean distance {stats['mean_remaining']:.2f}   within 2 units {stats['within_two']}/{stats['n']}",flush=True)
            print(json.dumps(result['pairs'],allow_nan=False),file=log,flush=True)
        else:
            before=rollout(env,model,994422,False)
            report(0,before)
            result['before' if not args.eval else 'evaluation']=before
        steps=0
        if not args.eval:
            torch.save(model.state_dict(),run/'initial.pt')
            for i in range(1,args.updates+1):
                stats,batch=rollout(env,model,args.seed*10000+i,True)
                grad=update(model,opt,batch)
                steps=i*env.n*env.h
                val=None
                if i%10==0 or i==args.updates:
                    torch.save(model.state_dict(),run/f'policy-{i}.pt')
                    val=rollout(env,model,994422,False)
                report(i,val,training_progress=stats['mean_progress'],training_return=stats['mean_return'],grad_norm=grad)
            result['after']=val
            if digest(model)==initial or grad<=0: raise RuntimeError('No update')
        result.update(transitions=steps,final_actor=digest(model))
    result.update(seconds=time.monotonic()-start,clean_exit=True)
    (run/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('Complete',run,flush=True)

if __name__ == '__main__': main()
