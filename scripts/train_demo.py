"""From-scratch training on the released subset; not a full-paper table rerun."""
from pathlib import Path
import sys,argparse,json,time,platform
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from da_cfp.io import ROOT,load,select_rows,records_from_scores,summarise,write_csv
from da_cfp.runtime import make_model,tensorize,pick,predict,scores

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=150)
    p.add_argument('--seed',type=int,default=3)
    p.add_argument('--gate',choices=['axis','shared'],default='axis')
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args();assert args.epochs>=5
    out=args.output or ROOT/f'outputs/train_{args.gate}_s{args.seed}_{args.epochs}epochs'
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose a fresh --output directory; existing runs are never overwritten')
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();torch.set_num_threads(1);torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed);a,rows=load();data=tensorize(a)
    tr=select_rows(rows,'train');val=select_rows(rows,'validation');te=select_rows(rows,'test')
    model=make_model(args.gate=='shared')
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.001)
    raw=np.abs(a['ba'][tr]-a['y'][tr])[a['valid'][tr]]
    scale=torch.tensor(np.maximum(np.median(raw,axis=0),1.),dtype=torch.float32)
    history=[];best=float('inf');state=None;best_epoch=None
    for ep in range(1,args.epochs+1):
        model.train();losses=[]
        for group in np.array_split(rng.permutation(len(tr)),int(np.ceil(len(tr)/32))):
            b=pick(data,tr[group]);pred,_,_=model(b)
            point=((pred-b['y']).abs()/scale).sum(-1)
            loss=((point*b['valid']).sum(1)/b['valid'].sum(1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();model.project_decays()
            losses.append(float(loss.detach()))
        if ep%5==0 or ep==args.epochs:
            pred=predict(model,data,val)
            record=records_from_scores(scores(pred,pick(data,val)).numpy(),[rows[i] for i in val],'demo')
            metric=float(np.mean([q['ADE'] for q in summarise(record)]))
            history.append(dict(epoch=ep,train_loss=float(np.mean(losses)),validation_ADE=metric))
            if metric<best:
                best=metric;best_epoch=ep;state={k:v.detach().clone() for k,v in model.state_dict().items()}
    assert state is not None;model.load_state_dict(state)
    # The test subset is touched only after the validation checkpoint is fixed.
    pred=predict(model,data,te)
    records=records_from_scores(scores(pred,pick(data,te)).numpy(),[rows[i] for i in te],f'Demo-{args.gate}')
    write_csv(out/'training_history.csv',history);write_csv(out/'test_sequences.csv',records);write_csv(out/'summary.csv',summarise(records))
    np.savez_compressed(out/'weights.npz',**{k:v.cpu().numpy() for k,v in state.items()})
    protocol=dict(scope='Released-subset training demonstration, not the full-data archived checkpoint or paper mean/std',gate=args.gate,seed=args.seed,epochs=args.epochs,optimizer='AdamW',lr=.001,weight_decay=.001,batch_size=32,gradient_clip=1.,selection='Inner validation: equally weighted cutoff-wise ship-macro ADE, checked every 5 epochs; run all epochs',best_epoch=best_epoch,best_validation_ADE=best,loss_scale_m=scale.numpy().tolist(),lambda_cross=1.,loss_regularizers=False,train_vessels=4,validation_vessels=2,test_vessels=2,device='cpu',torch=torch.__version__,python=platform.python_version(),elapsed_s=time.perf_counter()-start)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(json.dumps(protocol,indent=2))

if __name__=='__main__':main()
