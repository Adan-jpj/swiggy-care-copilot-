from pathlib import Path
import json, numpy as np,pandas as pd,joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_score,recall_score,roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
def run():
 d=pd.read_csv(ROOT/'data/processed/orders_model.csv'); y=d.refund_requested.astype(int); X=d.drop(columns=['refund_requested','order_id','customer_id'],errors='ignore'); X.segment=X.segment.astype(str)
 cat=list(X.select_dtypes(include=['object','category']).columns); num=[c for c in X.columns if c not in cat]
 prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',OneHotEncoder(handle_unknown='ignore'),cat)])
 Xt,Xv,yt,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
 lr=Pipeline([('prep',prep),('model',LogisticRegression(max_iter=2000,class_weight='balanced'))]).fit(Xt,yt)
 rf=Pipeline([('prep',prep),('model',RandomForestClassifier(n_estimators=80,min_samples_leaf=2,oob_score=True,class_weight='balanced_subsample',random_state=42,n_jobs=1))]).fit(Xt,yt)
 names=rf.named_steps['prep'].get_feature_names_out(); imp=rf.named_steps['model'].feature_importances_; top=np.argsort(imp)[::-1][:10]
 perm=permutation_importance(rf,Xv,yv,n_repeats=5,random_state=42,scoring='roc_auc',n_jobs=1); permidx=np.argsort(perm.importances_mean)[::-1][:10]
 l2=Pipeline([('prep',prep),('model',LogisticRegression(penalty='l2',C=1,solver='lbfgs',max_iter=2000))]).fit(Xt,yt)
 l1=Pipeline([('prep',prep),('model',LogisticRegression(penalty='l1',C=1,solver='liblinear',max_iter=2000))]).fit(Xt,yt)
 champ=joblib.load(ROOT/'models/model_v2.pkl')['pipeline']; p=champ.predict_proba(Xv)[:,1]; pred=p>=.2
 dfv=d.loc[Xv.index]; city_map=pd.read_csv(ROOT/'data/processed/orders_clean.csv').set_index('order_id').city_tier
 groups=city_map.loc[dfv.order_id].to_numpy(); actual_all=yv.to_numpy(); fairness=[]
 for group in ['Metro','Tier-2']:
  mask=groups==group; actual=actual_all[mask]; pr=pred[mask]
  fairness.append({'group':group,'n':int(mask.sum()),'positives':int(actual.sum()),'predicted_risky_share':float(pr.mean()),'recall':float(recall_score(actual,pr,zero_division=0)),'precision':float(precision_score(actual,pr,zero_division=0))})
 out={'train_auc':{'logistic':float(roc_auc_score(yt,lr.predict_proba(Xt)[:,1])),'random_forest':float(roc_auc_score(yt,rf.predict_proba(Xt)[:,1])),'xgboost':float(roc_auc_score(yt,joblib.load(ROOT/'models/model_v1.pkl')['pipeline'].predict_proba(Xt)[:,1]))},'rf_oob_score':float(rf.named_steps['model'].oob_score_),'rf_top10':[{'feature':str(names[i]),'importance':float(imp[i])} for i in top],'permutation_top10':[{'feature':str(names[i]),'importance_mean':float(perm.importances_mean[i]),'importance_std':float(perm.importances_std[i])} for i in top],'l1_zero_coefficients':int((l1.named_steps['model'].coef_==0).sum()),'l2_zero_coefficients':int((l2.named_steps['model'].coef_==0).sum()),'l1_removed_features':[str(names[i]) for i,v in enumerate(l1.named_steps['model'].coef_[0]) if v==0],'fairness':fairness}
 (ROOT/'data/processed/advanced_metrics.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':run()
