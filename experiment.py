"""Reproduce the split, cross-validation, feature ablation and final test evaluation."""
from pathlib import Path
import hashlib
import json
import time
import zipfile
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                            f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
SEED = 42
REMOVED = ['Age', 'Sex', 'Education', 'Income']
SCALED = ['BMI','MentHlth','PhysHlth','GenHlth','Age','Education','Income']
THRESHOLDS = np.arange(5, 86, 2) / 100
MARGINS = np.linspace(-1.5, 0.5, 81)

def candidates(X):
    scaler = ColumnTransformer([('numeric', StandardScaler(), [c for c in SCALED if c in X])],
                               remainder='passthrough')
    for c in [0.1, 1.0]:
        for w in [None,'balanced']:
            yield 'Logistic regression', f'C={c}, weight={w}', make_pipeline(clone(scaler), LogisticRegression(C=c,class_weight=w,max_iter=500))
    for depth in [5,9]:
        yield 'Decision tree', f'depth={depth}, leaf=30', DecisionTreeClassifier(max_depth=depth,min_samples_leaf=30,random_state=SEED)
    for leaf in [5,25]:
        yield 'Random forest', f'leaf={leaf}, trees=80', RandomForestClassifier(n_estimators=80,min_samples_leaf=leaf,max_features='sqrt',random_state=SEED,n_jobs=2)
    for leaves in [7,15]:
        yield 'Gradient boosting', f'leaves={leaves}, iter=100', HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=100,learning_rate=.07,early_stopping=False,random_state=SEED)
    for c in [0.1,1.0]:
        yield 'Linear SVM', f'C={c}', make_pipeline(clone(scaler), LinearSVC(C=c,dual=False,random_state=SEED))
    for k in [15,31]:
        yield 'KNN', f'k={k}, uniform', make_pipeline(clone(scaler), KNeighborsClassifier(n_neighbors=k,algorithm='brute'))

def score(model, X):
    if hasattr(model,'predict_proba'):
        return model.predict_proba(X)[:,1]
    return model.decision_function(X)

def measures(y,s,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p),
                f1=f1_score(y,p),macro_f1=f1_score(y,p,average='macro'),accuracy=accuracy_score(y,p),
                roc_auc=roc_auc_score(y,s),ap=average_precision_score(y,s),tn=tn,fp=fp,fn=fn,tp=tp)

def fast_fold_f1(y,s,thresholds):
    order=np.argsort(s)
    start=np.searchsorted(s[order],thresholds)
    positives=y.sum()-np.r_[0,np.cumsum(y[order])][start]
    return 2*positives/(y.sum()+len(s)-start)

def run():
    OUT.mkdir(exist_ok=True)
    archive=ROOT/'data/brfss2015.zip'
    with zipfile.ZipFile(archive) as z:
        df=pd.read_csv(z.open('diabetes_012_health_indicators_BRFSS2015.csv')).astype('int16')
        binary=pd.read_csv(z.open('diabetes_binary_health_indicators_BRFSS2015.csv')).astype('int16')
    X=df.drop(columns='Diabetes_012')
    assert X.equals(binary.iloc[:,1:]) and set(df.Diabetes_012.unique())=={0,1,2}
    pd.crosstab(df.Diabetes_012,binary.Diabetes_binary).to_csv(OUT/'label_audit.csv')
    y=(df.Diabetes_012>0).to_numpy(dtype=int)
    groups=X.groupby(list(X.drop(columns=REMOVED).columns),sort=False).ngroup().to_numpy()
    pool,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,y,groups))
    # Group sampling preserves identical profiles under BOTH feature sets.
    ids,counts=np.unique(groups[pool],return_counts=True)
    order=np.random.default_rng(SEED).permutation(len(ids))
    chosen=ids[order[np.cumsum(counts[order])<=30000]]
    dev=pool[np.isin(groups[pool],chosen)]
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(dev,y[dev],groups[dev]))
    assert not set(groups[test]).intersection(groups[dev])
    partition=np.full(len(y),'unused',dtype=object)
    partition[test]='test'
    for i,(a,b) in enumerate(folds):
        assert not set(groups[dev[a]]).intersection(groups[dev[b]])
        partition[dev[b]]=f'cv{i+1}'
    pd.DataFrame({'csv_row_index':np.arange(len(y)),'group':groups,'partition':partition}).to_csv(OUT/'splits.csv.gz',index=False)
    pd.DataFrame({'partition':partition,'positive':y}).groupby('partition').positive.agg(['size','sum','mean']).to_csv(OUT/'split_summary.csv')
    pd.DataFrame({'min':X.min(),'max':X.max(),'unique':X.nunique(),'mean':X.mean()}).to_csv(OUT/'feature_audit.csv')
    cvrows=[]; chosen_models={}; predictions={}; importance=[]; coefs=[]
    for feature_set, cols in [('full',list(X)),('reduced',list(X.drop(columns=REMOVED)))]:
        xd=X.loc[dev,cols].reset_index(drop=True); yd=y[dev]
        best={}
        for name,params,model in candidates(xd):
            tic=time.perf_counter()
            thresholds=MARGINS if name=='Linear SVM' else THRESHOLDS
            scores=[]
            for a,b in folds:
                fitted=clone(model).fit(xd.iloc[a],yd[a])
                scores.append(fast_fold_f1(yd[b],score(fitted,xd.iloc[b]),thresholds))
            fs=np.array(scores)
            idx=int(fs.mean(axis=0).argmax())
            row=dict(features=feature_set,model=name,params=params,threshold=thresholds[idx],
                     cv_f1=fs[:,idx].mean(),fold_sd=fs[:,idx].std(ddof=1),seconds=time.perf_counter()-tic,
                     **{f'fold{i+1}':v for i,v in enumerate(fs[:,idx])})
            cvrows.append(row)
            if name not in best or row['cv_f1']>best[name][0]['cv_f1']:
                best[name]=(row,model)
        chosen_models[feature_set]=(best,cols)
        print(feature_set,'selection complete',flush=True)
    all_results=[]
    for feature_set,(best,cols) in chosen_models.items():
        xd=X.loc[dev,cols]; xt=X.loc[test,cols]
        winner=max(best,key=lambda n:best[n][0]['cv_f1'])
        for name,(row,est) in best.items():
            fitted=clone(est).fit(xd,y[dev]); s=score(fitted,xt)
            predictions[feature_set+'_'+name]=s
            all_results.append({**row,'selected':name==winner,**measures(y[test],s,s>=row['threshold'])})
            if feature_set=='full' and name=='Logistic regression':
                pipe=fitted
                coefs=list(zip(pipe[0].get_feature_names_out(),pipe[-1].coef_[0]))
            if feature_set=='full' and name==winner:
                for i,(a,b) in enumerate(folds):
                    m=clone(est).fit(xd.iloc[a],y[dev[a]])
                    pi=permutation_importance(m,xd.iloc[b],y[dev[b]],scoring='average_precision',n_repeats=3,random_state=SEED+i)
                    importance.extend((i+1,c,v) for c,v in zip(cols,pi.importances_mean))
    dummy=DummyClassifier(strategy='most_frequent').fit(X.iloc[dev],y[dev])
    all_results.append({'features':'full','model':'Majority baseline',**measures(y[test],score(dummy,X.iloc[test]),dummy.predict(X.iloc[test]))})
    pd.DataFrame(all_results).to_csv(OUT/'test_metrics.csv',index=False)
    pd.DataFrame(cvrows).to_csv(OUT/'cv_grid.csv',index=False)
    pd.DataFrame(importance,columns=['fold','feature','ap_drop']).to_csv(OUT/'permutation.csv',index=False)
    pd.DataFrame(coefs,columns=['feature','log_odds_coefficient']).to_csv(OUT/'logistic_coefficients.csv',index=False)
    pd.DataFrame({'csv_row_index':test,'original_label':df.Diabetes_012.iloc[test].values,'positive':y[test],**predictions}).to_csv(OUT/'test_scores.csv.gz',index=False)
    (OUT/'audit.json').write_text(json.dumps({'seed':SEED,'rows':len(df),'positive':int(y.sum()),'unique_reduced_profiles':int(len(set(groups))),'missing_cells':int(df.isna().sum().sum()),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
