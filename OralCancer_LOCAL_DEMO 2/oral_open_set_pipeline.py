"""OralCancer BE 2026: reproducible Colab-first classification and open-set experiments.
Research prototype only; never use for diagnosis or real clinical decisions.
Run: python oral_open_set_pipeline.py --config config.json
"""
from __future__ import annotations
import argparse, collections, datetime, hashlib, json, math, os, random, re, shutil, sys, warnings, zipfile
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

SMART_CLASSES = ['Normal', 'Variation from Normal', 'OPMD', 'Oral Cancer']
IMG_EXTS = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
IMAGENET_MEAN=[.485,.456,.406]
IMAGENET_STD=[.229,.224,.225]


def json_dump(obj, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def clean(x):
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,Path): return str(x)
        if isinstance(x,(np.ndarray,)): return x.tolist()
        if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        if isinstance(x,float) and not math.isfinite(x): return None
        return x
    path.write_text(json.dumps(clean(obj),indent=2,ensure_ascii=False),encoding='utf-8')


def ensure_dirs(path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True);return path


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def sha256_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def safe_extract_zip(zpath,target):
    target=ensure_dirs(target).resolve()
    with zipfile.ZipFile(zpath) as z:
        members=z.infolist()
        for m in members:
            dst=(target/m.filename).resolve()
            if not dst.is_relative_to(target):raise ValueError(f'Unsafe archive entry: {m.filename}')
            if m.filename.startswith('__MACOSX/') or m.filename.startswith('.'): continue
        z.extractall(target)
    (target/'.extraction_complete').write_text(str(Path(zpath).stat().st_size))


def download_smart(c):
    out=ensure_dirs(c['local_cache_dir'])
    explicit=c.get('smart_root','').strip()
    if explicit and Path(explicit).exists():
        print('Using existing SMART-OM root:',explicit,flush=True);return Path(explicit)
    zpath=Path(c.get('smart_zip_path') or str(out/'SMART_OM.zip'))
    extracted=out/'SMART_OM_DATA'
    if not (extracted/'.extraction_complete').exists():
        if not zpath.is_file() or not zipfile.is_zipfile(zpath):
            if zpath.exists(): zpath.unlink()
            api=f"https://api.figshare.com/v2/articles/{int(c.get('figshare_article_id',31341790))}"
            resp=requests.get(api,timeout=45);resp.raise_for_status()
            files=resp.json().get('files',[])
            archives=[f for f in files if str(f.get('name','')).lower().endswith('.zip')]
            if not archives:raise RuntimeError('No ZIP archive in Figshare listing: '+', '.join(f.get('name','') for f in files))
            archives=sorted(archives,key=lambda f:(('smart' in str(f.get('name','')).lower()),int(f.get('size') or 0)),reverse=True)
            target=archives[0]
            print('Downloading publicly available SMART-OM archive:',target['name'], 'bytes:',target.get('size'),flush=True)
            from tqdm.auto import tqdm
            dl=requests.get(target['download_url'],stream=True,timeout=(30,120));dl.raise_for_status()
            with open(str(zpath)+'.partial','wb') as f, tqdm(total=int(target.get('size') or 0), unit='B',unit_scale=True,desc='Download SMART-OM') as bar:
                for chunk in dl.iter_content(chunk_size=4*1024*1024):
                    if chunk:f.write(chunk);bar.update(len(chunk))
            os.replace(str(zpath)+'.partial',zpath)
        print('Extracting SMART-OM (once per runtime)',flush=True)
        safe_extract_zip(zpath,extracted)
    roots=[p for p in extracted.rglob('*') if p.is_dir() and p.name.lower()=='smart-om']
    root=roots[0] if roots else extracted
    if not any(p.name.startswith('01. Normal') for p in root.iterdir() if p.is_dir()):
        raise FileNotFoundError('Could not locate SMART-OM class folders. Inspect '+str(extracted))
    print('SMART-OM root:',root,flush=True)
    return root


def normalize_pid(v):
    v=str(v).strip().upper()
    if v in ('NAN','NONE',''):return ''
    v=re.sub(r'[\s-]+','',v)
    m=re.fullmatch(r'([A-Z]+)0*(\d+)',v)
    if m:return f'{m.group(1)}{int(m.group(2)):06d}'
    return v


def load_official_id_set(root,project):
    sheets=[];found=set()
    for x in root.rglob('*.xlsx'):
        try:
            book=pd.ExcelFile(x)
            for sn in book.sheet_names:
                tab=pd.read_excel(book,sheet_name=sn)
                col=next((j for j in tab.columns if re.sub('[^a-z0-9]','',str(j).lower())=='smitaid'),None)
                if col is not None:
                    ids={normalize_pid(v) for v in tab[col].dropna()}
                    ids.discard('')
                    found|=ids
                    sheets.append({'file':str(x.relative_to(root)),'sheet':sn,'id_column':str(col),'ids':len(ids)})
        except Exception as e:
            print('Metadata workbook issue:',x.name,repr(e),flush=True)
    json_dump({'metadata_sources':sheets,'distinct_metadata_ids':len(found)},project/'audit'/'official_metadata_sources.json')
    return found


def smart_class(path):
    for part in path.parts:
        s=part.lower()
        if s.startswith('01. normal'):return 'Normal'
        if s.startswith('02. variation from normal'):return 'Variation from Normal'
        if s.startswith('03. opmd'):return 'OPMD'
        if s.startswith('04. oral cancer'):return 'Oral Cancer'
    return None


def find_region(path):
    for part in path.parts:
        if any(t in part.lower() for t in ('dorsal tongue','ventral tongue','buccal mucosa','upper lip','lower lip','upper arch','lower arch')):
            return part
    return 'Unknown'


def create_smart_manifest(root,project,c):
    """Audit raw images, official metadata matches, hash duplicates and exclusion reasons.

    The filename token is not silently equated to a verified patient ID if it
    does not match the official SMART-OM SMITA_ID table. Corrections require an
    explicit evidence-backed mapping; the algorithm never guesses identity.
    """
    out=ensure_dirs(project/'audit')
    pth=out/'smart_manifest.csv'
    # Avoid stale cache when an explicit mapping file is used or the cohort changes.
    if pth.exists() and c.get('reuse_audit',False) and not c.get('patient_id_map_csv'):
        d=pd.read_csv(pth,keep_default_na=False)
        if len(d) and Path(str(d.iloc[0]['path'])).is_file() and 'exclusion_reason' in d.columns:
            for col in ['valid_image','duplicate','metadata_match','keep','hash_conflict']:
                d[col]=d[col].astype(str).str.lower().eq('true')
            print('Reusing audited manifest (disable reuse_audit if the source or metadata changed)',flush=True)
            return d
    official_ids=load_official_id_set(root,project)
    raw_map={}
    map_path=str(c.get('patient_id_map_csv','')).strip()
    if map_path:
        mapping=pd.read_csv(map_path,dtype=str).fillna('')
        required={'image_prefix_id','official_patient_id','evidence'}
        if not required.issubset(mapping.columns):
            raise ValueError('Patient mapping requires: image_prefix_id, official_patient_id, evidence')
        for row in mapping.itertuples(index=False):
            prefix=normalize_pid(row.image_prefix_id)
            official=normalize_pid(row.official_patient_id)
            evidence=str(row.evidence).strip()
            if not prefix or not official or not evidence:
                raise ValueError('Mapping has blank image_prefix_id, official_patient_id, or evidence')
            if official not in official_ids:
                raise ValueError(f'Mapped patient ID {official} is not present in official SMART-OM metadata')
            if prefix in raw_map and raw_map[prefix][0]!=official:
                raise ValueError(f'Contradictory mapping for filename patient token {prefix}')
            raw_map[prefix]=(official,evidence)
        mapping.to_csv(out/'provided_id_mapping_original.csv',index=False)
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTS and '01. Unannotated' in p.parts)
    if not files:
        raise ValueError('No SMART-OM unannotated image folders found')
    from tqdm.auto import tqdm
    records=[]
    for p in tqdm(files,desc='Auditing SMART-OM'):
        raw=normalize_pid(p.stem.split('_')[0]); remap=raw_map.get(raw)
        mapped=remap[0] if remap else raw
        match=bool(official_ids) and mapped in official_ids
        rec={'path':str(p),'filename':p.name,'relative_path':str(p.relative_to(root)),
             'class_label':smart_class(p),'raw_patient_prefix':raw,'patient_id':mapped,
             'mapping_evidence':remap[1] if remap else '',
             'id_mapping_status':'evidence_backed_manual_mapping' if remap else ('official_metadata_exact' if match else 'unmatched'),
             'metadata_match':match,'region':find_region(p),
             'valid_image':False,'sha256':'','width':0,'height':0,'error':''}
        try:
            with Image.open(p) as im:im.verify()
            with Image.open(p) as im:rec['width'],rec['height']=im.size
            rec['sha256']=sha256_file(p);rec['valid_image']=True
        except Exception as e:rec['error']=repr(e)
        records.append(rec)
    d=pd.DataFrame(records)
    hashes=d.loc[d.sha256.ne('')].groupby('sha256')['class_label'].nunique()
    conflicting=set(hashes[hashes>1].index)
    d['hash_conflict']=d.sha256.isin(conflicting)
    d['duplicate']=d.sha256.ne('') & d.duplicated('sha256',keep='first')
    # Mutually exclusive reasons ensure 2469 = retained + all excluded reasons.
    d['exclusion_reason']='kept'
    d.loc[~d.valid_image,'exclusion_reason']='unreadable_image'
    d.loc[d.valid_image & ~d.class_label.isin(SMART_CLASSES),'exclusion_reason']='unrecognized_class'
    d.loc[d.valid_image & d.class_label.isin(SMART_CLASSES)&d.hash_conflict,'exclusion_reason']='conflicting_labels_for_same_hash'
    d.loc[d.exclusion_reason.eq('kept')&d.duplicate,'exclusion_reason']='duplicate_copy'
    d['keep']=d.exclusion_reason.eq('kept')
    d.to_csv(pth,index=False)
    chosen=d[d.keep]; selected_ids=set(chosen.patient_id)
    unmatched=chosen[~chosen.metadata_match].copy()
    unmatched_counts=(unmatched.groupby(['raw_patient_prefix','class_label'],dropna=False)
                      .size().reset_index(name='n_images').sort_values('n_images',ascending=False))
    unmatched_counts.to_csv(out/'unmatched_id_groups_with_counts.csv',index=False)
    (out/'unmatched_patient_ids.txt').write_text('\n'.join(sorted(set(unmatched.raw_patient_prefix))),encoding='utf-8')
    excluded=(d.groupby('exclusion_reason',dropna=False).size().reset_index(name='n_images'))
    excluded.to_csv(out/'exclusive_exclusion_reasons.csv',index=False)
    if sum(excluded.n_images)!=len(d):raise AssertionError('Exclusion accounting does not reconcile')
    all_match=bool(official_ids) and len(unmatched)==0
    status='OFFICIAL_METADATA_ID_MATCHES_ALL' if all_match else 'UNVERIFIED_FULL_SET'
    summary={'images_before_cleaning':int(len(d)),'images_after_cleaning':int(d.keep.sum()),
             'exact_duplicate_copies':int(d.duplicate.sum()),'conflicting_hash_rows':int(d.hash_conflict.sum()),
             'unreadable_images':int((~d.valid_image).sum()),
             'exclusive_exclusion_counts':dict(zip(excluded.exclusion_reason,excluded.n_images.astype(int))),
             'image_patient_prefix_ids':int(chosen.raw_patient_prefix.nunique()),
             'official_metadata_ids':int(len(official_ids)),
             'image_ids_unmatched_to_metadata':int(unmatched.raw_patient_prefix.nunique()),
             'unmatched_retained_images':int(len(unmatched)),
             'matched_retained_images':int((chosen.metadata_match).sum()),
             'patient_id_verification':status,
             'mapping_provided':bool(raw_map),
             'warning':'Full-data patient grouping not established if any filename prefixes are unmatched; official matching alone cannot rule out undisclosed aliases. Do not report verified full-dataset patient splitting unless provenance is checked.'}
    json_dump(summary,out/'smart_audit.json')
    print('SMART-OM exclusion reasons:',excluded.to_string(index=False),flush=True)
    print('SMART-OM audit:',json.dumps(summary,indent=2),flush=True)
    if not all_match and c.get('require_official_patient_ids',True) and c.get('smart_patient_policy')!='matched_subset':
        raise RuntimeError('Not all IDs matched. Either provide an evidence-backed patient mapping or explicitly use smart_patient_policy=matched_subset; inspect audit/ files.')
    return d



def choose_splits(df,seed,classes):
    """Return one patient-group-disjoint train/val/test split. Do not use model scores."""
    assert len(df)>0
    gg=df.groupby('patient_id')['label_id'].max().reset_index().rename(columns={'label_id':'strat_label'})
    if (gg['patient_id']=='').any():raise ValueError('Blank patient/group ID')
    vc=gg['strat_label'].value_counts()
    # Try group label stratification if every class has enough independent groups.
    try:
        if len(vc)==len(classes) and vc.min()>=5:
            tval,tst=train_test_split(gg,test_size=.20,random_state=seed,stratify=gg['strat_label'])
            tr,val=train_test_split(tval,test_size=.20,random_state=seed+1,stratify=tval['strat_label'])
            result={'train':set(tr.patient_id),'val':set(val.patient_id),'test':set(tst.patient_id)}
            candidate=df.copy();candidate['split']=candidate['patient_id'].map({g:k for k,v in result.items() for g in v})
            if all(set(candidate.loc[candidate['split']==s,'label_id'])==set(range(len(classes))) for s in result):return candidate
    except ValueError:pass
    # Deterministic search over patient-level partitions; never see images' model predictions.
    groupids=gg['patient_id'].to_numpy()
    best=None;best_penalty=1e9
    for iteration in range(150):
        rng=np.random.default_rng(seed+iteration)
        shuffled=rng.permutation(groupids)
        n=len(shuffled)
        nt=max(1,int(n*.20));nv=max(1,int(n*.16))
        groups={'test':set(shuffled[:nt]),'val':set(shuffled[nt:nt+nv]),'train':set(shuffled[nt+nv:])}
        if not all(groups.values()):continue
        tmp=df.copy();tmp['split']=tmp['patient_id'].map({g:s for s,ids in groups.items() for g in ids})
        counts=pd.crosstab(tmp['split'],tmp['label_id']).reindex(index=['train','val','test'],columns=range(len(classes)),fill_value=0)
        # No zero-support class if possible, otherwise force transparent warning in downstream metrics.
        penalty=int((counts==0).sum().sum())*100000 + abs((counts.loc['test'].sum()/len(df))-.20)*10
        if penalty<best_penalty:best=tmp;best_penalty=penalty
        if penalty<1:break
    if best is None:raise RuntimeError('Could not group-split dataset')
    counts=pd.crosstab(best['split'],best['label_id']).reindex(index=['train','val','test'],columns=range(len(classes)),fill_value=0)
    print('Patient split counts:',counts.to_string(),flush=True)
    if any((counts.loc['train']==0)):raise RuntimeError('No training images for some known classes; more subjects required.')
    if (counts.loc['test']==0).any():warnings.warn('Some classes absent in test: metrics for those classes cannot support sensitivity claims.')
    sets=[set(best.loc[best.split==s,'patient_id']) for s in ['train','val','test']]
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    return best


class PadImage:
    def __init__(self,size=224):self.size=size
    def __call__(self,img):return ImageOps.pad(img,(self.size,self.size),method=Image.Resampling.BILINEAR,color=(0,0,0))


def tfms(size,train):
    items=[PadImage(size)]
    if train:items += [transforms.RandomHorizontalFlip(.5),transforms.RandomRotation(8,fill=(0,0,0)),
                       transforms.ColorJitter(brightness=.10,contrast=.10,saturation=.07)]
    return transforms.Compose(items+[transforms.ToTensor(),transforms.Normalize(IMAGENET_MEAN,IMAGENET_STD)])


class ImageTableDataset(Dataset):
    def __init__(self,df,size,train):
        self.df=df.reset_index(drop=True).copy()
        if 'label_id' not in self.df.columns:self.df['label_id']=-1  # Unknown-test labels are NEVER used for optimization.
        self.trans=tfms(size,train)
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        with Image.open(r['path']) as im:
            x=self.trans(ImageOps.exif_transpose(im).convert('RGB'))
        return x,int(r['label_id'])


class OralNet(nn.Module):
    def __init__(self,nclass,pretrained=False):
        super().__init__()
        weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.net=mobilenet_v3_small(weights=weights)
        self.net.classifier[-1]=nn.Linear(self.net.classifier[-1].in_features,nclass)
    def forward(self,x):
        z=self.net.features(x);z=self.net.avgpool(z);f=torch.flatten(z,1)
        return self.net.classifier(f),F.normalize(f,dim=1)


def build_loader(df,c,train=False):
    return DataLoader(ImageTableDataset(df,int(c['img_size']),train),batch_size=int(c['batch_size']),shuffle=train,
                      num_workers=int(c.get('num_workers',2)),pin_memory=torch.cuda.is_available())


def predict(net,df,c,dev):
    if len(df)==0:return np.empty((0,0)),np.empty((0,576)),np.empty((0,),dtype=int)
    loader=build_loader(df,c,False)
    net.eval();logits=[];features=[];ys=[]
    with torch.inference_mode():
        for x,y in loader:
            lg,ft=net(x.to(dev));logits.append(lg.cpu().numpy());features.append(ft.cpu().numpy());ys.append(y.numpy())
    return np.concatenate(logits),np.concatenate(features),np.concatenate(ys)


def softmax(logits):
    a=logits-logits.max(axis=1,keepdims=True)
    e=np.exp(a);return e/e.sum(axis=1,keepdims=True)


def fit_centroids(net,tr,c,dev,nc):
    _,emb,labels=predict(net,tr,c,dev)
    centers=[]
    for i in range(nc):
        f=emb[labels==i]
        if len(f)==0:raise RuntimeError(f'No training features for class {i}')
        v=f.mean(axis=0);centers.append(v/(np.linalg.norm(v)+1e-9))
    return np.stack(centers)


def novelty_scores(logits,emb,centroids):
    if len(logits)==0:return {x:np.array([]) for x in ('msp','energy','distance')}
    return {'msp':1-softmax(logits).max(axis=1),
            'energy':-np.logaddexp.reduce(logits,axis=1),
            'distance':1-(emb @ centroids.T).max(axis=1)}


def calibrate(scores,acceptance=.95):
    """All calibration is done on KNOWN validation only: no unknown labels used."""
    calibrated={}
    for m,a in scores.items():
        if len(a)==0:raise RuntimeError('Known validation set empty; cannot calibrate novelty')
        med=float(np.median(a));sd=float(np.subtract(*np.quantile(a,[.75,.25])))
        if sd<1e-6:sd=max(float(np.std(a)),1e-6)
        calibrated[m]={'median':med,'scale':sd}
    return calibrated


def apply_novelty(scores,stats):
    result=dict(scores)
    result['fusion']=.5*((scores['energy']-stats['energy']['median'])/stats['energy']['scale']+
                          (scores['distance']-stats['distance']['median'])/stats['distance']['scale'])
    return result


def get_thresholds(val_scores,acceptance):
    return {k:float(np.quantile(v,acceptance)) for k,v in val_scores.items()}


def class_metrics(labels,logits,classes):
    if len(logits)==0:return {'error':'Empty test set'}
    pred=logits.argmax(1);num=len(classes)
    report=classification_report(labels,pred,labels=list(range(num)),target_names=classes,output_dict=True,zero_division=0)
    conf=confusion_matrix(labels,pred,labels=list(range(num)))
    out={'n_images':len(labels),'accuracy':float(accuracy_score(labels,pred)),
         'balanced_accuracy':float(balanced_accuracy_score(labels,pred)),
         'macro_f1':float(f1_score(labels,pred,labels=list(range(num)),average='macro',zero_division=0)),
         'confusion_matrix':conf.tolist(),'class_report':report}
    if 'Oral Cancer' in classes:
        i=classes.index('Oral Cancer');tp=int(conf[i,i]);fn=int(conf[i].sum()-tp)
        out['oral_cancer_sensitivity']=float(tp/(tp+fn)) if tp+fn else None
        out['oral_cancer_support']=tp+fn
    return out


def save_cm(y,lg,classes,p):
    cm=confusion_matrix(y,lg.argmax(1),labels=list(range(len(classes))))
    fig,ax=plt.subplots(figsize=(8,6));ConfusionMatrixDisplay(cm,display_labels=classes).plot(ax=ax,cmap='Blues',colorbar=False)
    ax.set_title('Held-out known-test confusion matrix');ax.tick_params(axis='x',rotation=30)
    fig.tight_layout();fig.savefig(p,dpi=160);plt.close(fig)


def train_net(tr,val,classes,c,folder,seed):
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ensure_dirs(folder)
    ckpt=folder/'model.pt';hist_path=folder/'history.csv'
    # No silent reuse across changed hyperparameters, split membership or sample labels.
    parameters={k:c.get(k) for k in ['seed','img_size','epochs_head','epochs_fine','lr_head','lr_fine','pretrained']}
    examples=lambda d:sorted([(str(r.path),int(r.label_id),str(r.patient_id)) for r in d.itertuples()])
    signature=hashlib.sha256(json.dumps({'train':examples(tr),'val':examples(val),'classes':classes,
                                         'seed':seed,'parameters':parameters},sort_keys=True).encode()).hexdigest()
    sigpath=folder/'training_signature.json'
    prevsig=json.loads(sigpath.read_text()).get('signature') if sigpath.exists() else None
    if ckpt.exists() and (folder/'training_complete.flag').exists() and prevsig==signature and c.get('reuse_training',True):
        net=OralNet(len(classes),pretrained=False).to(dev)
        blob=torch.load(ckpt,map_location=dev,weights_only=True)
        net.load_state_dict(blob['state_dict']);net.eval()
        print('Reusing matching completed model:',ckpt,flush=True)
        return net,dev
    if ckpt.exists() and prevsig != signature:
        print('Model parameters or train/val split changed. Retraining instead of reusing a stale checkpoint.',flush=True)
    (folder/'training_complete.flag').unlink(missing_ok=True)
    set_seed(seed)
    net=OralNet(len(classes),pretrained=bool(c.get('pretrained',True))).to(dev)
    counts=np.bincount(tr['label_id'].to_numpy(dtype=int),minlength=len(classes))
    if (counts==0).any():raise RuntimeError('Training set missing a class')
    # Moderated class weighting for severe imbalance: inverse square-root, not inverse frequency.
    w=1/np.sqrt(counts.astype(float));w=w/w.mean()
    criterion=nn.CrossEntropyLoss(weight=torch.as_tensor(w,dtype=torch.float32,device=dev))
    loader_train=build_loader(tr,c,True);loader_val=build_loader(val,c,False)
    best=-1;history=[]
    stages=[('head',int(c.get('epochs_head',3)),float(c.get('lr_head',.001))),
            ('fine',int(c.get('epochs_fine',6)),float(c.get('lr_fine',1e-5)))]
    for stage,epochs,lr in stages:
        for p in net.net.features.parameters():p.requires_grad=False
        if stage=='fine':
            for sub in list(net.net.features.children())[-3:]:
                for p in sub.parameters():p.requires_grad=True
        params=[p for p in net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)
        for epoch in range(epochs):
            net.train()
            if stage=='head':net.net.features.eval()
            running=0;seen=0
            for x,y in loader_train:
                x=x.to(dev);y=y.to(dev)
                opt.zero_grad(set_to_none=True)
                out,_=net(x);loss=criterion(out,y)
                loss.backward();opt.step()
                running+=loss.item()*len(y);seen+=len(y)
            val_logits,_,val_true=predict(net,val,c,dev)
            f=float(f1_score(val_true,val_logits.argmax(1),labels=list(range(len(classes))),average='macro',zero_division=0))
            record={'stage':stage,'epoch':epoch+1,'train_loss':running/max(seen,1),'val_macro_f1':f,
                    'val_accuracy':float(accuracy_score(val_true,val_logits.argmax(1)))}
            history.append(record);pd.DataFrame(history).to_csv(hist_path,index=False)
            print('TRAIN',folder.name,record,flush=True)
            if f>best:
                best=f
                torch.save({'state_dict':net.state_dict(),'classes':classes,'img_size':int(c['img_size']),
                            'seed':seed,'best_val_macro_f1':best},str(ckpt)+'.tmp')
                os.replace(str(ckpt)+'.tmp',ckpt)
    if not ckpt.exists():raise RuntimeError('No training epochs. Set epochs_head or epochs_fine > 0')
    blob=torch.load(ckpt,map_location=dev,weights_only=True)
    net.load_state_dict(blob['state_dict']);net.eval()
    json_dump({'signature':signature,'parameters':parameters,'classes':classes,'seed':seed},sigpath)
    (folder/'training_complete.flag').write_text('yes\n')
    if history:
        fig,ax=plt.subplots(figsize=(6,4));ax.plot([x['val_macro_f1'] for x in history],label='Val macro-F1');ax.plot([x['val_accuracy'] for x in history],label='Val accuracy')
        ax.legend();ax.set_xlabel('Epoch');fig.tight_layout();fig.savefig(folder/'training_curves.png',dpi=160);plt.close(fig)
    return net,dev


def run_closedset(df,classes,c,folder,prefix='SMART'):
    folder=ensure_dirs(folder)
    d=df.copy();d['label_id']=d['class_label'].map({n:i for i,n in enumerate(classes)})
    if d.label_id.isna().any():raise ValueError('Unknown class in closed-set dataset')
    d['label_id']=d['label_id'].astype(int)
    d=choose_splits(d,int(c['seed']),classes)
    d.to_csv(folder/'split_manifest.csv',index=False)
    tr=d[d.split=='train'];val=d[d.split=='val'];te=d[d.split=='test']
    net,dev=train_net(tr,val,classes,c,folder,int(c['seed']))
    vlg,vft,_=predict(net,val,c,dev)
    tlg,tft,ty=predict(net,te,c,dev)
    centroids=fit_centroids(net,tr,c,dev,len(classes))
    stats=calibrate(novelty_scores(vlg,vft,centroids))
    vsc=apply_novelty(novelty_scores(vlg,vft,centroids),stats)
    thresholds=get_thresholds(vsc,float(c['known_acceptance']))
    test_scores=apply_novelty(novelty_scores(tlg,tft,centroids),stats)
    m=class_metrics(ty,tlg,classes)
    m.update({'dataset':prefix,'model':'MobileNetV3-Small','seed':int(c['seed']),
              'groups':{s:int(d[d.split==s]['patient_id'].nunique()) for s in ['train','val','test']},
              'n_by_split':{s:int(len(d[d.split==s])) for s in ['train','val','test']},
              'grouping_status':c.get('grouping_status','SOURCE_PATIENT_ID'),
              'known_validation_calibration_target':float(c['known_acceptance']),
              'warning':'Research model only. Rare OC examples; not clinically validated.'})
    json_dump(m,folder/'closed_set_metrics.json')
    pd.DataFrame({'path':te.path,'patient_id':te.patient_id,'true_label':te.class_label,
                  'predicted_label':[classes[i] for i in tlg.argmax(1)],
                  'max_probability':softmax(tlg).max(1),**{f'novelty_{k}':v for k,v in test_scores.items()}}).to_csv(folder/'test_predictions.csv',index=False)
    save_cm(ty,tlg,classes,folder/'confusion_matrix.png')
    json_dump({'classes':classes,'thresholds':thresholds,'normalization':stats,
               'known_acceptance':float(c['known_acceptance']),
               'threshold_source':'known validation images ONLY; not unknown test labels'},folder/'calibration.json')
    np.save(folder/'centroids.npy',centroids)
    print(prefix,'test macro-F1:',m['macro_f1'],'test support:',len(te),flush=True)
    return net,dev


def cluster_auc_ci(y,s,groups,seed=42,B=200):
    """Cluster bootstrap by patient; valid only if both groups represented in each draw."""
    y=np.asarray(y);s=np.asarray(s);groups=np.asarray(groups)
    try:point=float(roc_auc_score(y,s))
    except ValueError:return {'auroc':None,'ci95':None}
    rng=np.random.default_rng(seed);ids0=np.unique(groups[y==0]);ids1=np.unique(groups[y==1])
    vals=[]
    for _ in range(B):
        selected=list(rng.choice(ids0,len(ids0),replace=True))+list(rng.choice(ids1,len(ids1),replace=True))
        indices=np.concatenate([np.flatnonzero(groups==g) for g in selected])
        if len(np.unique(y[indices]))>1:vals.append(roc_auc_score(y[indices],s[indices]))
    return {'auroc':point,'ci95':list(map(float,np.quantile(vals,[.025,.975]))) if len(vals)>30 else None,
            'bootstrap_repetitions':len(vals)}


def novelty_results(net,dev,tr,val,known_test,unknown_test,classes,c,folder,protocol):
    folder=ensure_dirs(folder)
    val_l,val_f,_=predict(net,val,c,dev)
    kt_l,kt_f,kt_y=predict(net,known_test,c,dev)
    ut_l,ut_f,_=predict(net,unknown_test,c,dev)
    centers=fit_centroids(net,tr,c,dev,len(classes))
    valraw=novelty_scores(val_l,val_f,centers)
    stats=calibrate(valraw);vals=apply_novelty(valraw,stats)
    th=get_thresholds(vals,float(c['known_acceptance']))
    ks=apply_novelty(novelty_scores(kt_l,kt_f,centers),stats)
    us=apply_novelty(novelty_scores(ut_l,ut_f,centers),stats)
    y=np.r_[np.zeros(len(known_test)),np.ones(len(unknown_test))]
    gs=np.r_[known_test.patient_id.values,unknown_test.patient_id.values]
    rows=[]
    for name,t in th.items():
        mixed=np.r_[ks[name],us[name]]
        auc=cluster_auc_ci(y,mixed,gs,seed=int(c['seed']))
        row={'method':name,'threshold':t,'target_known_validation_acceptance':float(c['known_acceptance']),
             'known_test_count':len(known_test),'unknown_test_count':len(unknown_test),
             'known_test_false_rejection_rate':float(np.mean(ks[name]>t)),
             'unknown_test_recall':float(np.mean(us[name]>t)),
             'unknown_auroc':auc['auroc'],'auroc_cluster_bootstrap_95ci':auc['ci95'],
             'auroc_below_chance_warning': bool(auc['auroc'] is not None and auc['auroc'] < .5),
             'accepted_known_classification_accuracy':float(np.mean(kt_l.argmax(1)[ks[name]<=t]==kt_y[ks[name]<=t])) if (ks[name]<=t).sum() else None}
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/'open_set_comparison.csv',index=False)
    json_dump({'protocol':protocol,'n_known_test':len(known_test),'n_unknown_test':len(unknown_test),
               'known_test_patient_groups':int(known_test.patient_id.nunique()),
               'unknown_test_patient_groups':int(unknown_test.patient_id.nunique()),
               'thresholds_fixed_on_known_validation_only':True,'comparison':rows,
               'research_cohort_grouping_status':c.get('grouping_status','NOT_SET'),
               'warning':'Unknown rejection is a research evaluation, not clinical validation; AUROC may reflect domain shift.'},folder/'open_set_results.json')
    df_predictions=pd.concat([
        pd.DataFrame({'path':known_test.path,'group_id':known_test.patient_id,'subset':'known_test','true_label':known_test.class_label}),
        pd.DataFrame({'path':unknown_test.path,'group_id':unknown_test.patient_id,'subset':'unknown_test','true_label':unknown_test.class_label})],ignore_index=True)
    for name in th:df_predictions[f'{name}_score']=np.r_[ks[name],us[name]]
    df_predictions.to_csv(folder/'open_set_test_predictions.csv',index=False)
    # Risk/coverage: risk among ACCEPTED known test images at thresholds chosen from known validation only.
    r=[];pred=kt_l.argmax(1)
    for name in th:
        for acceptance in np.linspace(.05,1.0,20):
            cutoff=float(np.quantile(vals[name],acceptance));accepted=ks[name]<=cutoff
            r.append({'method':name,'target_val_coverage':float(acceptance),'test_known_coverage':float(accepted.mean()),
                      'accepted_known_error_rate':float(np.mean(pred[accepted]!=kt_y[accepted])) if accepted.any() else None})
    pd.DataFrame(r).to_csv(folder/'risk_coverage.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for name in th:
        rr=[v for v in r if v['method']==name and v['accepted_known_error_rate'] is not None]
        ax.plot([p['test_known_coverage'] for p in rr],[p['accepted_known_error_rate'] for p in rr],label=name)
    ax.set_xlabel('Known-test coverage (fraction accepted)');ax.set_ylabel('Error rate among accepted known images');ax.set_title('Risk–coverage on held-out known images');ax.legend();fig.tight_layout();fig.savefig(folder/'risk_coverage.png',dpi=160);plt.close(fig)
    return rows


def run_category_holdout(df,c,folder):
    """SMART broad-class holdout is a DEMONSTRATION, NOT diagnosis-level open set research."""
    folder=ensure_dirs(folder)
    excluded=str(c.get('smart_unknown_class','Variation from Normal'))
    if excluded not in SMART_CLASSES:raise ValueError('Invalid unknown SMART class')
    present=set(df.class_label.unique())
    if excluded not in present:raise ValueError(f'Holdout class {excluded} absent from evaluated cohort')
    classes=[x for x in SMART_CLASSES if x in present and x!=excluded]
    if len(classes)<2:raise RuntimeError('At least two known classes required for the category-holdout experiment')
    unknown_groups=set(df.loc[df.class_label==excluded,'patient_id'])
    unknown=df[df.class_label==excluded].copy()
    known=df[(df.class_label!=excluded)&(~df.patient_id.isin(unknown_groups))].copy()
    if len(unknown)<5 or len(known)<20:raise RuntimeError('Insufficient distinct known/unknown data for class-holdout example.')
    known['label_id']=known.class_label.map({x:i for i,x in enumerate(classes)}).astype(int)
    known=choose_splits(known,int(c['seed'])+11,classes)
    known.to_csv(folder/'known_split_manifest.csv',index=False)
    unknown.to_csv(folder/'heldout_unknown_manifest.csv',index=False)
    tr=known[known.split=='train'];val=known[known.split=='val'];kt=known[known.split=='test']
    assert not(set(unknown.patient_id)&set(known.patient_id))
    net,dev=train_net(tr,val,classes,c,folder,int(c['seed'])+11)
    lg,_,yt=predict(net,kt,c,dev)
    m=class_metrics(yt,lg,classes)
    json_dump({'heldout_broad_class':excluded,'known_classes':classes,'known_metrics':m,
               'protocol':'SMART-OM CATEGORY-HOLDOUT PROOF OF CONCEPT. Does not establish diagnosis-level unseen-lesion recognition.',
               'excluded_all_images_from_patients_with_heldout_class':True,
               'cohort_grouping_status':c.get('grouping_status','NOT_SET')},folder/'known_test_metrics.json')
    save_cm(yt,lg,classes,folder/'confusion_matrix.png')
    rows=novelty_results(net,dev,tr,val,kt,unknown,classes,c,folder,
            protocol='SMART-OM held-out BROAD CLASS (not unseen diagnosis). Unknown patient groups excluded from all known partitions.')
    print('SMART holdout',excluded,'unknown count',len(unknown),'results',[(r['method'],r['unknown_auroc']) for r in rows],flush=True)


def load_memosa(c,project):
    csvpath=Path(c.get('memosa_manifest_csv',''))
    if not csvpath.is_file():raise FileNotFoundError('Approved MeMoSA manifest not found: '+str(csvpath))
    frame=pd.read_csv(csvpath,dtype=str).fillna('')
    required=['image_path','patient_id','diagnosis','class_label']
    miss=[x for x in required if x not in frame.columns]
    if miss:raise ValueError('MeMoSA manifest requires columns '+','.join(required)+'; missing '+str(miss))
    base=Path(c.get('memosa_images_root') or csvpath.parent)
    frame['path']=[str((Path(p) if Path(p).is_absolute() else base/p).resolve()) for p in frame.image_path]
    bad=frame[~frame.path.map(lambda x:Path(x).is_file())]
    if len(bad):raise FileNotFoundError(f'{len(bad)} MeMoSA files missing, example: {bad.iloc[0].path}')
    for k in ['patient_id','diagnosis','class_label']:frame[k]=frame[k].str.strip()
    frame['diagnosis']=frame['diagnosis'].str.casefold()
    if frame[required].eq('').any().any():raise ValueError('Blank required field in MeMoSA manifest')
    if frame.path.duplicated().any():raise ValueError('Duplicate MeMoSA image paths; clean manifest before use')
    return frame


def choose_heldout_diagnoses(df,c):
    user=[str(x).strip().casefold() for x in c.get('memosa_holdout_diagnoses',[]) if str(x).strip()]
    if user:
        missing=set(user)-set(df.diagnosis)
        if missing:raise ValueError('Requested MeMoSA held-out diagnoses not found: '+str(sorted(missing)))
        return user
    # Deterministic protocol selection based only on metadata frequencies; no model predictions or test metrics.
    table=df.groupby(['class_label','diagnosis']).patient_id.nunique().reset_index(name='patients')
    eligible=table[(table.patients>=int(c.get('memosa_min_unknown_patients',10))) &
                   (~table.diagnosis.isin(['others','other','unknown','unspecified','no diagnosis']))]
    rng=np.random.default_rng(int(c['seed']))
    chosen=[]
    for lab,part in eligible.groupby('class_label'):
        all_diagnoses=df[df.class_label==lab].diagnosis.nunique()
        if all_diagnoses>=3 and len(part)>=1:
            ordered=part.sort_values('diagnosis').diagnosis.to_list()
            chosen.append(ordered[int(rng.integers(len(ordered)))])
    # Restrict to <=3 distinct diagnoses, no guessing categories with insufficient support.
    chosen=list(dict.fromkeys(chosen))[:3]
    if not chosen:raise RuntimeError('No suitable diagnosis holdout chosen automatically. Inspect counts and set memosa_holdout_diagnoses explicitly.')
    return chosen


def run_memosa(c,project):
    base=ensure_dirs(project/'memosa_diagnosis_holdout')
    df=load_memosa(c,project)
    held=choose_heldout_diagnoses(df,c)
    unknown_groups=set(df.loc[df.diagnosis.isin(held),'patient_id'])
    unk=df[df.diagnosis.isin(held)].copy()
    known=df[(~df.diagnosis.isin(held)) & (~df.patient_id.isin(unknown_groups))].copy()
    labels=sorted(known.class_label.unique())
    if len(labels)<2:raise RuntimeError('MeMoSA known training has fewer than two categories')
    known['label_id']=known.class_label.map({n:i for i,n in enumerate(labels)}).astype(int)
    known=choose_splits(known,int(c['seed'])+31,labels)
    assert not(set(known.patient_id)&set(unk.patient_id))
    known.to_csv(base/'known_split_manifest.csv',index=False)
    unk.to_csv(base/'unknown_diagnosis_manifest.csv',index=False)
    json_dump({'specific_heldout_diagnoses':held,'known_class_labels':labels,
               'unknown_images':len(unk),'unknown_groups':len(unknown_groups),
               'protocol':'Diagnosis-level open-set evaluation; selected from metadata prior to training. No unknown examples used for threshold tuning.',
               'metadata_columns_required':['image_path','patient_id','diagnosis','class_label']},base/'protocol.json')
    tr=known[known.split=='train'];val=known[known.split=='val'];kt=known[known.split=='test']
    net,dev=train_net(tr,val,labels,c,base,int(c['seed'])+31)
    lg,_,y=predict(net,kt,c,dev)
    json_dump(class_metrics(y,lg,labels),base/'known_test_metrics.json')
    save_cm(y,lg,labels,base/'confusion_matrix.png')
    novelty_results(net,dev,tr,val,kt,unk,labels,c,base,
                    protocol='MeMoSA patient-disjoint diagnosis-level holdout. Unknown diagnoses do not occur in training/validation.')
    # Only the first main run has a SMART checkpoint at this project root.
    # Replicate MeMoSA models in separate folders without assuming a SMART model exists there.
    if (Path(project)/'smart_four_class'/'model.pt').is_file():
        run_external_smart_on_memosa(c,project,df,held)
    return df,held



def run_external_smart_on_memosa(c,project,frame,heldout):
    """Optional SMART->MeMoSA same-domain known/unknown test. Explicit class mapping required."""
    folder=ensure_dirs(Path(project)/'external_smart_to_memosa')
    if 'smart_compatible_class' not in frame.columns:
        (folder/'NOT_RUN.txt').write_text(
            'External SMART->MeMoSA requires a carefully verified `smart_compatible_class` column in the normalized MeMoSA CSV. '
            'Values must be one of the exact four SMART classes for genuinely equivalent known diagnoses, or blank for unmappable diagnoses. '
            'No automatic mapping from MeMoSA 6 lesion categories is scientifically safe.\n')
        print('External cross-dataset evaluation SKIPPED: explicit smart_compatible_class mapping not supplied.',flush=True)
        return
    source=Path(project)/'smart_four_class'
    net,dev,classes,cal,centers,_=load_demo(source)
    known=frame[(~frame.diagnosis.isin(heldout))&frame.smart_compatible_class.isin(classes)].copy()
    unknown=frame[frame.diagnosis.isin(heldout)].copy()
    bad=set(unknown.patient_id)
    known=known[~known.patient_id.isin(bad)].copy()
    if len(known)<3 or len(unknown)<3:
        (folder/'NOT_RUN.txt').write_text('Insufficient explicitly mapped external known images or heldout diagnosis images.\n')
        return
    known['label_id']=known.smart_compatible_class.map({n:i for i,n in enumerate(classes)}).astype(int)
    # Explicitly separate known-condition generalization from genuinely withheld diagnoses.
    kl,kf,ky=predict(net,known,c,dev)
    ul,uf,_=predict(net,unknown,c,dev)
    kscore=apply_novelty(novelty_scores(kl,kf,centers),cal['normalization'])
    uscore=apply_novelty(novelty_scores(ul,uf,centers),cal['normalization'])
    rows=[];yy=np.r_[np.zeros(len(known)),np.ones(len(unknown))]
    gs=np.r_[known.patient_id.values,unknown.patient_id.values]
    for name,t in cal['thresholds'].items():
        auc=cluster_auc_ci(yy,np.r_[kscore[name],uscore[name]],gs,seed=int(c['seed']))
        rows.append({'method':name,'threshold_from_smart_known_validation':t,
                     'unknown_auroc':auc['auroc'],'auroc_cluster_bootstrap_95ci':auc['ci95'],
             'auroc_below_chance_warning': bool(auc['auroc'] is not None and auc['auroc'] < .5),
                     'external_known_false_rejection':float(np.mean(kscore[name]>t)),
                     'external_heldout_diagnosis_unknown_recall':float(np.mean(uscore[name]>t))})
    json_dump({'description':'Four-class SMART-OM-trained model evaluated on SAME external MeMoSA source for separately mapped known cases and heldout diagnoses.',
               'external_mapping_source':'User-verified `smart_compatible_class` column; NOT automatic six-to-four mapping',
               'threshold_source':'SMART known validation, no MeMoSA tuning',
               'known_classification_metrics':class_metrics(ky,kl,classes),
               'known_images':len(known),'unknown_images':len(unknown),
               'known_patient_groups':int(known.patient_id.nunique()),'unknown_patient_groups':int(unknown.patient_id.nunique()),
               'heldout_diagnoses':heldout,'comparison':rows,
               'caution':'AUC can reflect dataset capture shifts; no clinical validation or dataset-overlap audit has been completed.'},folder/'external_metrics.json')
    pd.DataFrame(rows).to_csv(folder/'external_method_comparison.csv',index=False)
    print('External known/unknown comparison SAVED:',folder,flush=True)


def create_handoff(project,c):
    project=Path(project)
    sections=['# OralCancer Research — automatic experiment handoff','',
      '> This is a research prototype, not a clinically validated oral-cancer detector. Do not fabricate scores or publish unverified patient independence.','',
      '## Core research idea','Explicitly evaluate whether a lightweight image classifier can reject **unseen oral diagnoses**. Compare MSP, logit energy, feature centroid distance, and a predetermined fusion at fixed known-validation acceptance.','',
      '## Papers / data sources','- SMART-OM: https://doi.org/10.1038/s41597-026-06954-5  (data: https://doi.org/10.6084/m9.figshare.31341790)',
      '- MeMoSA: https://doi.org/10.1038/s41597-026-06998-7  (restricted access: https://workbench.memosa.my)','',
      '## Experimental distinction','- SMART four-class: baseline classifier (not open-set diagnosis experiment).',
      '- SMART category holdout: preliminary demonstration only; a broad held-out class is not an unseen specific diagnosis.',
      '- MeMoSA diagnosis holdout: the intended principal research experiment; run only with authorized data and patient/diagnosis metadata.','',
      '## Methods and leakage safeguards','- Original unannotated images only; exclude exact duplicates before splits.',
      '- Group-disjoint split on patient IDs. SMART research group IDs are admitted only if matched to official SMITA_ID metadata (or an evidence-backed manual correction); the full-dataset identity audit may remain UNVERIFIED, and matched-subset selection bias must be reported.',
      '- Select model checkpoint on validation macro-F1; never tune using final test labels.',
      '- Select novelty thresholds using **known validation** images only. Unknown test images are never used for tuning.',
      '- Holdout diagnosis patients do not appear in known train/validation/test partitions.',
      '- Default evaluation: target 95% known acceptance on validation; report *actual* known test rejection and unknown test recall.',
      '- Report macro-F1, per-class support, cancer sensitivity (with denominator), AUROC and patient cluster-bootstrap CI, risk–coverage.',
      '- MeMoSA data licensing and patient privacy must be honored; no model trained on unauthorized data.','',
      '## Files to copy into paper appendix','- `audit/smart_audit.json`, `audit/smart_manifest.csv`, `audit/official_metadata_sources.json`',
      '- `smart_four_class/split_manifest.csv`, `closed_set_metrics.json`, `confusion_matrix.png`, `training_curves.png`, `test_predictions.csv`',
      '- `smart_category_holdout/open_set_comparison.csv`, `open_set_results.json`, `risk_coverage.png`, and protocol notes',
      '- If authorized: `memosa_diagnosis_holdout/protocol.json`, `known_split_manifest.csv`, `unknown_diagnosis_manifest.csv`, `open_set_comparison.csv`, and raw per-image prediction tables.',
      '- Optional `external_smart_to_memosa/external_metrics.json`, only when MeMoSA CSV supplies independently verified `smart_compatible_class` mappings. Never automatically equate its six classes to SMART four.',
      '- Source notebook, `oral_open_set_pipeline.py`, config.json, dependencies and run environment information.','',
      '## Publication-critical limitations','- Only 20 cancer images in the original SMART-OM release; sensitivity estimates are unstable.',
      '- Dataset capture differences can be mistaken for novelty; external known and unknown images must be analyzed separately.',
      '- SMART category holdout cannot substitute for MeMoSA diagnosis-level unseen tests.',
      '- Predictions are research outputs, not clinical diagnosis, referral decisions, or safety guarantees.',
      '- Small sample sizes, group ID ambiguities, label verification, and approval/licensing must be disclosed.',
      '- Novelty/publication is not guaranteed; complete current literature review before claiming originality.','',
      '## Reproducibility settings','```json',json.dumps(c,indent=2),'```','',
      '## Run results (automatically discovered)','']
    for name in ['audit/smart_audit.json','smart_four_class/closed_set_metrics.json','smart_category_holdout/open_set_results.json','memosa_diagnosis_holdout/open_set_results.json']:
        p=project/name
        if p.exists():
            data=json.loads(p.read_text())
            sections.extend([f'### {name}','```json',json.dumps(data,indent=2)[:18000],'```',''])
        else:sections.extend([f'### {name}','Not yet generated.',''])
    (project/'RESEARCH_HANDOFF.md').write_text('\n'.join(sections),encoding='utf-8')
    (project/'SUBMISSION_CHECKLIST.md').write_text('''# BE submission checklist

- [ ] Inspect `audit/smart_audit.json` (do not claim verified patient splitting unless VERIFIED).
- [ ] Inspect train/val/test counts and rare-class denominators.
- [ ] Confirm `smart_four_class/model.pt` and evaluation PNG/CSV/JSON files exist.
- [ ] Confirm `smart_category_holdout/open_set_comparison.csv` exists; label as category-holdout proof of concept.
- [ ] Demonstrate the Gradio app on authorized/nonprivate images. It is not a diagnostic tool.
- [ ] Capture real app screenshots and the experimental architecture figure.
- [ ] Convert measured outputs into your BE report; use actual values only.
- [ ] If approved MeMoSA is unavailable, mark diagnosis-level research as FUTURE WORK, not completed.
- [ ] Provide the research handoff, source notebook, script, config, and permissions/data provenance to the paper writer.
- [ ] Do not redistribute restricted MeMoSA images or patient-level data without permission.
''',encoding='utf-8')
    json_dump({'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'torch':torch.__version__,'torchvision':__import__('torchvision').__version__,
               'pandas':pd.__version__,'numpy':np.__version__,'cuda':torch.cuda.is_available(),
               'device_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
               'seed':c['seed'],'config':c},project/'environment.json')


def make_bundle(project):
    # Make a clean deliverables ZIP: do NOT embed raw images, patient metadata, restricted datasets, or massive weights.
    project=Path(project);target=project/'OralCancer_SUBMISSION_AND_RESEARCH_HANDOFF.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        wanted={'json','csv','md','png','txt','py','ipynb'}
        for p in project.rglob('*'):
            if p.is_file() and p!=target and p.suffix.lstrip('.').lower() in wanted:
                # Raw per-image manifests/predictions include dataset paths and IDs, include in private handoff only.
                # MeMoSA outputs are excluded by default to respect access/licensing.
                if 'memosa_diagnosis_holdout' in p.parts and p.suffix.lower() in ('.csv', '.json'):
                    if p.name not in ('protocol.json','open_set_results.json','open_set_comparison.csv','risk_coverage.csv','known_test_metrics.json'):continue
                if p.stat().st_size>30_000_000:continue
                z.write(p,arcname=p.relative_to(project))
    return target


def main(c):
    """Audit before training; default paper-oriented cohort requires official-ID matches."""
    set_seed(int(c['seed']))
    proj=ensure_dirs(c['project_dir']); ensure_dirs(proj/'audit')
    json_dump(c,proj/'config.json')
    print('=== ORALCANCER PATIENT-AWARE RESEARCH PIPELINE ===',flush=True)
    print('Project folder:',proj,flush=True)
    print('CUDA:',torch.cuda.is_available(),flush=True)
    root=download_smart(c)
    manifest=create_smart_manifest(root,proj,c)
    all_clean=manifest.loc[manifest.keep].copy().reset_index(drop=True)
    cohort=all_clean.copy()
    policy=c.get('smart_patient_policy','matched_subset')
    if policy=='matched_subset':
        cohort=cohort.loc[cohort.metadata_match].copy().reset_index(drop=True)
        if len(cohort)==0:
            raise RuntimeError('No officially matched images. Inspect official_metadata_sources.json and unmatched_id_groups_with_counts.csv')
        c['grouping_status']='OFFICIAL_METADATA_MATCHED_SUBSET'
    elif policy=='all_verified':
        if not bool(cohort.metadata_match.all()):
            raise RuntimeError('All-verified cohort requested but unmatched patient IDs exist. Use matched_subset with explicit exclusions or repair mapping first.')
        c['grouping_status']='OFFICIAL_METADATA_ID_MATCHES_ALL'
    elif policy=='provisional_all':
        if not c.get('allow_provisional_training',False):
            raise RuntimeError('Provisional filename grouping is disallowed unless allow_provisional_training=True explicitly.')
        c['grouping_status']='UNVERIFIED_FILENAME_GROUPING_NOT_FOR_PUBLICATION'
    else:
        raise ValueError('Invalid smart_patient_policy; choose matched_subset, all_verified, provisional_all')
    if cohort.patient_id.eq('').any():raise ValueError('Blank patient IDs in selected cohort')
    cohort.to_csv(proj/'audit'/'research_cohort_manifest.csv',index=False)
    kept_ids=set(cohort.path)
    manifest['included_in_research_cohort']=manifest.path.isin(kept_ids)
    manifest['cohort_exclusion_reason']=np.where(~manifest.keep,manifest.exclusion_reason,
                  np.where(manifest.included_in_research_cohort,'included', 'not_matched_to_official_metadata'))
    manifest.to_csv(proj/'audit'/'smart_manifest.csv',index=False)
    json_dump({'cohort_images':int(len(cohort)),
               'original_cleaned_images':int(len(all_clean)),
               'additional_images_excluded_due_to_patient_policy':int(len(all_clean)-len(cohort)),
               'cohort_patients':int(cohort.patient_id.nunique()),
               'patient_grouping_status':c['grouping_status'],
               'selection_rule':policy,
               'research_warning':'Matched-subset results may exhibit selection bias. Patient-ID match is not an independent clinical identity audit.'},
              proj/'audit'/'research_cohort_summary.json')
    json_dump(c,proj/'config.json')
    if str(c.get('run_mode','audit_only'))=='audit_only':
        print('AUDIT ONLY COMPLETE: no training ran. Review audit/ and switch RUN_MODE to full when ready.',flush=True)
        return proj
    if c.get('run_mode')!='full':raise ValueError('run_mode must be audit_only or full')
    unique_labels=set(cohort.class_label)
    if unique_labels!=set(SMART_CLASSES):
        raise RuntimeError('Selected patient cohort lost one or more known classes; cannot train four-class model. Label counts: '+str(cohort.class_label.value_counts().to_dict()))
    if c.get('grouping_status','').startswith('UNVERIFIED'):
        warnings.warn('PROVISIONAL grouping only. Do NOT claim patient-independent validation or paper-ready metrics.')
    seeds=[int(x) for x in c.get('research_seeds',[int(c['seed'])])]
    if not seeds or len(seeds)!=len(set(seeds)):
        raise ValueError('research_seeds must be a nonempty sequence of distinct integers')
    seed_rows=[]
    for i,seed in enumerate(seeds):
        rc={**c,'seed':seed}
        destination=proj if i==0 else ensure_dirs(proj/'replications'/('seed_'+str(seed)))
        print('======= RESEARCH SEED',seed,'=======',flush=True)
        run_closedset(cohort,SMART_CLASSES,rc,destination/'smart_four_class',prefix='SMART-OM OFFICIAL-ID-MATCHED COHORT' if policy!='provisional_all' else 'SMART-OM PROVISIONAL')
        if rc.get('run_smart_category_holdout',True):
            run_category_holdout(cohort,rc,destination/'smart_category_holdout')
        m=json.loads((destination/'smart_four_class'/'closed_set_metrics.json').read_text())
        row={'seed':seed,'cohort_images':len(cohort),'grouping_status':c['grouping_status'],
             'closed_set_accuracy':m.get('accuracy'),'closed_set_macro_f1':m.get('macro_f1'),
             'cancer_test_support':m.get('oral_cancer_support'),'cancer_test_recall':m.get('oral_cancer_sensitivity')}
        if rc.get('run_smart_category_holdout',True):
            h=json.loads((destination/'smart_category_holdout'/'open_set_results.json').read_text())
            for method in h['comparison']:
                row['unknown_auroc_'+method['method']]=method['unknown_auroc']
                row['unknown_recall_'+method['method']]=method['unknown_test_recall']
        seed_rows.append(row)
    pd.DataFrame(seed_rows).to_csv(proj/'replication_results.csv',index=False)
    if c.get('run_memosa',False):
        # MeMoSA research is run once per frozen metadata-selected diagnosis protocol.
        run_memosa(c,proj)
    else:
        (proj/'memosa_NOT_RUN.txt').write_text('MeMoSA not executed: authorized image files and diagnosis metadata not supplied. Diagnosis-level claims are not supported.\n',encoding='utf-8')
        print('MeMoSA diagnosis-level study NOT RUN: requires approved research images.',flush=True)
    create_handoff(proj,c)
    bundle=make_bundle(proj)
    print('RESULTS SAVED:',proj,'\nBUNDLE:',bundle,flush=True)
    return proj



def load_demo(folder,device=None):
    folder=Path(folder)
    blob=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    classes=blob['classes'];n=OralNet(len(classes),pretrained=False)
    n.load_state_dict(blob['state_dict'])
    dev=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    n=n.to(dev).eval()
    calibration=json.loads((folder/'calibration.json').read_text())
    centroids=np.load(folder/'centroids.npy')
    return n,dev,classes,calibration,centroids,int(blob['img_size'])


def demo_predict_image(image,demo_bundle):
    net,dev,classes,cal,centers,size=demo_bundle
    if image is None:return {},'Upload an oral image for this research demo.'
    x=tfms(size,False)(ImageOps.exif_transpose(image).convert('RGB')).unsqueeze(0).to(dev)
    with torch.inference_mode():
        out,emb=net(x)
    lg=out.cpu().numpy();fe=emb.cpu().numpy();pr=softmax(lg)[0]
    raw=novelty_scores(lg,fe,centers);sc=apply_novelty(raw,cal['normalization'])
    reject=bool(sc['fusion'][0]>cal['thresholds']['fusion'])
    best=int(pr.argmax())
    msg=('**UNKNOWN / UNCERTAIN — specialist assessment recommended.**' if reject else f'**Model-assigned known category: {classes[best]}**')
    msg+=f'  \nConfidence score: {pr[best]:.3f}; fused novelty score: {sc["fusion"][0]:.3f} (threshold {cal["thresholds"]["fusion"]:.3f}).'
    msg+='  \nResearch prototype ONLY, not medical diagnosis or reassurance. Any concerning lesion should be examined by a qualified specialist regardless of model output.'
    return {cls:float(p) for cls,p in zip(classes,pr)},msg


def launch_gradio_demo(project,share=False):
    import gradio as gr
    bundle=load_demo(Path(project)/'smart_four_class')
    def go(image):return demo_predict_image(image,bundle)
    with gr.Blocks(title='OralCancer Open-Set Research Demo') as app:
        gr.Markdown('# OralCancer — Open-set research prototype')
        gr.Markdown('**Not for clinical diagnosis.** The UNKNOWN/UNCERTAIN flag is calibrated on known SMART-OM validation images; its ability to detect unseen diagnoses requires separate MeMoSA testing.')
        with gr.Row():
            image=gr.Image(type='pil',label='Oral image (only authorized/public images)')
            with gr.Column():
                probs=gr.Label(label='Known-class scores',num_top_classes=4)
                result=gr.Markdown()
        gr.Button('Analyze image').click(fn=go,inputs=[image],outputs=[probs,result])
    return app.launch(share=share,debug=False,prevent_thread_lock=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--config',required=True)
    args=arg.parse_args()
    main(json.loads(Path(args.config).read_text(encoding='utf-8')))
