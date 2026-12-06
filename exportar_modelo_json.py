import json, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance
art = joblib.load("modelo_manutencao.joblib"); m, F, lim = art["modelo"], art["features"], art["limiar"]
df = pd.read_csv("data/ai4i2020.csv")
df.columns = df.columns.str.replace(r"\[.*?\]", "", regex=True).str.strip().str.replace(" ", "_").str.lower()
df["temp_diff"]=df["process_temperature"]-df["air_temperature"]; df["power_w"]=df["torque"]*df["rotational_speed"]*2*np.pi/60
df["wear_torque"]=df["tool_wear"]*df["torque"]; df["type_enc"]=df["type"].map({"L":0,"M":1,"H":2})
X,y=df[F],df["machine_failure"]
_,Xte,_,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
p=m.predict_proba(Xte)[:,1]; pr=(p>=lim).astype(int)
imp=permutation_importance(m,Xte,yte,scoring="average_precision",n_repeats=10,random_state=42,n_jobs=-1).importances_mean
trees=[]
for e in m.estimators_:
    t=e.tree_; v=t.value[:,0,:]; leafp=(v[:,1]/v.sum(1))
    trees.append([t.feature.tolist(),[round(x,3) for x in t.threshold.tolist()],t.children_left.tolist(),t.children_right.tolist(),[round(x,4) for x in leafp.tolist()]])
out={"threshold":float(lim),"trees":trees,
 "importance":dict(zip(F,[round(float(x),4) for x in imp])),
 "metrics":{"precision":precision_score(yte,pr),"recall":recall_score(yte,pr),"f1":f1_score(yte,pr),"auc":roc_auc_score(yte,p),"pr_auc":average_precision_score(yte,p),"confusion":confusion_matrix(yte,pr).tolist(),"n_test":len(yte),"failure_rate":float(y.mean())}}
json.dump(out,open("rf_model.json","w"),separators=(",",":"))
x=Xte.values[0]; s=0
for f,th,l,r,v in trees:
    n=0
    while l[n]!=-1: n=l[n] if x[f[n]]<=th[n] else r[n]
    s+=v[n]
print("check",s/len(trees),p[0])
print(out["threshold"], out["metrics"], out["importance"])
