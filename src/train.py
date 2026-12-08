from pathlib import Path
import json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,accuracy_score
from xgboost import XGBClassifier
from .data import read_orders,clean_orders
from .features import build_features
from .segments import fit_segments
ROOT=Path(__file__).resolve().parents[1]

def run():
    raw=read_orders(ROOT/'data/raw/orders.csv'); clean=clean_orders(raw); clean.to_csv(ROOT/'data/processed/orders_clean.csv',index=False)
    feat=build_features(clean); feat.to_csv(ROOT/'data/processed/orders_features.csv',index=False)
    seg_scores,profile,k=fit_segments(feat,ROOT)
    df=pd.read_csv(ROOT/'data/processed/orders_model.csv')
    y=df.refund_requested.astype(int)
    X=df.drop(columns=['refund_requested','order_id','customer_id'],errors='ignore').copy()
    X['segment']=X['segment'].astype(str)
    cat=list(X.select_dtypes(include=['object','category']).columns); num=[c for c in X.columns if c not in cat]
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models={'logistic':LogisticRegression(max_iter=2000,class_weight='balanced'),'random_forest':RandomForestClassifier(n_estimators=30,min_samples_leaf=2,oob_score=True,class_weight='balanced_subsample',random_state=42,n_jobs=1),'xgboost':XGBClassifier(n_estimators=20,max_depth=3,learning_rate=.04,subsample=.85,colsample_bytree=.85,eval_metric='logloss',random_state=42,n_jobs=1)}
    cv=StratifiedKFold(5,shuffle=True,random_state=42); results=[]; fitted={}
    for name,est in models.items():
        pipe=Pipeline([('prep',prep),('model',est)])
        scores=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring='roc_auc',n_jobs=1)
        pipe.fit(Xtr,ytr); fitted[name]=pipe; p=pipe.predict_proba(Xte)[:,1]; pred=p>=.5
        results.append({'model':name,'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred,zero_division=0),'f1':f1_score(yte,pred,zero_division=0),'roc_auc':roc_auc_score(yte,p),'cv_auc_mean':scores.mean(),'cv_auc_std':scores.std()})
    # Tuning uses training split only; optimize ROC AUC.
    rf=Pipeline([('prep',prep),('model',RandomForestClassifier(random_state=42,class_weight='balanced_subsample',n_jobs=-1,oob_score=True))])
    grid=GridSearchCV(rf,{'model__n_estimators':[10,20,30],'model__max_depth':[3,5,7],'model__min_samples_leaf':[1,2,3]},cv=cv,scoring='roc_auc',n_jobs=1).fit(Xtr,ytr)
    xgb=Pipeline([('prep',prep),('model',XGBClassifier(eval_metric='logloss',random_state=42,n_jobs=2))])
    rand=RandomizedSearchCV(xgb,{'model__n_estimators':[10,20,30,40],'model__max_depth':[2,3,4,5],'model__learning_rate':[.02,.04,.07,.1],'model__subsample':[.7,.85,1.0],'model__colsample_bytree':[.7,.85,1.0]},n_iter=5,cv=cv,scoring='roc_auc',random_state=42,n_jobs=1).fit(Xtr,ytr)
    candidates={'rf_tuned':grid.best_estimator_,'xgb_tuned':rand.best_estimator_}
    # Champion is selected by cross-validation score only.
    champ_name,champ=max([('rf_tuned',grid.best_score_,grid.best_estimator_),('xgb_tuned',rand.best_score_,rand.best_estimator_)],key=lambda z:z[1])[0],None
    champ_score=max(grid.best_score_,rand.best_score_); champ=candidates[champ_name]
    # baseline v1: best untuned baseline selected on CV score
    base_name=max(results,key=lambda r:r['cv_auc_mean'])['model']; base=fitted[base_name]
    joblib.dump({'pipeline':base,'features':list(X.columns)},ROOT/'models/model_v1.pkl')
    joblib.dump({'pipeline':champ,'features':list(X.columns)},ROOT/'models/model_v2.pkl')
    prob=champ.predict_proba(Xte)[:,1]; thresh=[]
    for t in [.2,.3,.4,.5]:
        pr=prob>=t; tn,fp,fn,tp=confusion_matrix(yte,pr).ravel(); thresh.append({'threshold':t,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'precision':precision_score(yte,pr,zero_division=0),'recall':recall_score(yte,pr,zero_division=0),'f1':f1_score(yte,pr,zero_division=0),'cost_inr':int(fp*15+fn*120)})
    from . import predict
    predict.RISK_THRESHOLD=min(thresh,key=lambda r:r['cost_inr'])['threshold']
    report={'segment_scores':seg_scores.to_dict('records'),'segment_profile':profile.to_dict('records'),'chosen_k':k,'class_counts':{'train':ytr.value_counts().to_dict(),'test':yte.value_counts().to_dict()},'always_no_refund_accuracy':float((yte==0).mean()),'models':results,'rf_best_params':grid.best_params_,'rf_cv_score':grid.best_score_,'xgb_best_params':rand.best_params_,'xgb_cv_score':rand.best_score_,'champion':champ_name,'champion_cv_score':champ_score,'thresholds':thresh,'risk_threshold':predict.RISK_THRESHOLD,'champion_test_auc':roc_auc_score(yte,prob),'champion_test_f1':f1_score(yte,prob>=predict.RISK_THRESHOLD)}
    (ROOT/'data/processed/training_metrics.json').write_text(json.dumps(report,indent=2,default=float))
    print(json.dumps(report,indent=2,default=float),flush=True)
if __name__=='__main__': run()
