from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['LEVEL','UPHILL','DOWNHILL','WHEEL_SLIP','BLOCKED']
FEATURES = ['MeanPitch','MeanLeftLoad','MeanRightLoad','MeanLeftSpeed','MeanRightSpeed','StdAx','StdAy','StdAz','StdGy','StdGz']
COLS = 'Dataset,ClassID,Label,TrialID,Time,Ax,Ay,Az,Pitch,Roll,Gx,Gy,Gz,LeftAngle,RightAngle,LeftSpeed,RightSpeed,LeftLoad,RightLoad'.split(',')
WINDOW = 6

def extract(split):
    files = sorted((ROOT/'data'/split).glob('*.csv'))
    if not files: raise ValueError(f'No CSV files for {split}')
    raw = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if list(raw.columns) != COLS or raw.isna().any().any(): raise ValueError('Invalid columns or missing values')
    if not np.isfinite(raw.drop(columns=['Dataset','Label']).to_numpy(dtype=float)).all(): raise ValueError('Nonfinite readings')
    if not raw.Dataset.eq(split).all(): raise ValueError('Incorrect dataset label')
    if raw.duplicated(['ClassID','TrialID','Time']).any(): raise ValueError('Duplicate samples')
    expected = {'train':20,'validation':5,'test':10}[split]
    rows=[]
    for (cid,tid), g in raw.groupby(['ClassID','TrialID']):
        if cid not in range(5) or not g.Label.eq(LABELS[int(cid)]).all(): raise ValueError('Invalid class label')
        g=g.sort_values('Time')
        if len(g)!=20 or np.max(np.abs(g.Time.to_numpy()-np.arange(20)*50))>2: raise ValueError(f'Invalid timing/count: {cid}, {tid}')
        w=g.iloc[:WINDOW]
        values=[w[c].mean() for c in ['Pitch','LeftLoad','RightLoad','LeftSpeed','RightSpeed']]+[w[c].std(ddof=0) for c in ['Ax','Ay','Az','Gy','Gz']]
        rows.append(dict(Dataset=split,ClassID=int(cid),Label=LABELS[int(cid)],TrialID=tid,**dict(zip(FEATURES,values))))
    out=pd.DataFrame(rows)
    if out.groupby('ClassID').size().to_dict() != dict.fromkeys(range(5),expected): raise ValueError('Unexpected trial counts')
    (ROOT/'results').mkdir(exist_ok=True)
    out.to_csv(ROOT/'results'/f'{split}_features.csv',index=False)
    print(f'{split}: {len(raw)} readings -> {len(out)} feature vectors')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('split',choices=['train','validation','test']); extract(p.parse_args().split)
