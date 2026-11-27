import hashlib,json,pickle,platform,sqlite3
import numpy as np,pandas as pd,sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from etl import ROOT,clean

def choose_thresholds(y,probability):
 thresholds=[]
 for j in range(y.shape[1]):
  if y[:,j].sum()<5:thresholds.append(.5);continue
  grid=[.1,.2,.3,.4,.5,.6,.7];thresholds.append(max(grid,key=lambda t:f1_score(y[:,j],probability[:,j]>=t,zero_division=0)))
 return np.array(thresholds)
def score(y,pred,names):
 precision,recall,f1,support=precision_recall_fscore_support(y,pred,average=None,zero_division=0)
 return dict(micro_F1=float(f1_score(y,pred,average='micro',zero_division=0)),macro_F1=float(f1_score(y,pred,average='macro',zero_division=0)),per_label=[dict(label=n,precision=float(p),recall=float(r),F1=float(f),positive_support=int(s)) for n,p,r,f,s in zip(names,precision,recall,f1,support)])
def main():
 if (ROOT/'runtime/evaluation-ledger.json').exists():raise SystemExit('Final evaluation already exists; preserve this run for honest replication.')
 data=ROOT/'runtime/data';keys,text,y,names,audit=clean(pd.read_csv(data/'disaster_messages.csv'),pd.read_csv(data/'disaster_categories.csv'))
 train,rest=train_test_split(np.arange(len(keys)),test_size=.4,random_state=42);validation,test=train_test_split(rest,test_size=.5,random_state=42)
 assert not set(train)&set(test) and not set(validation)&set(train)
 with sqlite3.connect(ROOT/'runtime/messages.sqlite') as db:
  db.execute('CREATE TABLE IF NOT EXISTS messages(group_hash TEXT PRIMARY KEY,message TEXT,labels_json TEXT)')
  db.executemany('INSERT OR REPLACE INTO messages VALUES(?,?,?)',[(hashlib.sha256(k.encode()).hexdigest(),t,json.dumps(row.tolist())) for k,t,row in zip(keys,text,y)])
 positive=y[train].sum(0);supported=(positive>=20)&((len(train)-positive)>=20);idx=np.where(supported)[0];labels=[names[j] for j in idx];unsupported=[dict(label=names[j],training_positive=int(positive[j]),test_positive=int(y[test,j].sum()),reason='fewer than 20 training positives or negatives') for j in np.where(~supported)[0]]
 vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=10000,min_df=2,stop_words='english');x=vectorizer.fit_transform([text[i] for i in train]);vx=vectorizer.transform([text[i] for i in validation]);tx=vectorizer.transform([text[i] for i in test]);models=[];prob=[]
 with threadpool_limits(limits=1):
  for j in idx:
   model=LogisticRegression(C=1,solver='liblinear',class_weight='balanced',max_iter=300,random_state=42);model.fit(x,y[train,j]);models.append(model);prob.append(model.predict_proba(vx)[:,1])
 thresholds=choose_thresholds(y[validation][:,idx],np.column_stack(prob));(ROOT/'runtime/evaluation-ledger.json').write_text(json.dumps(dict(seed=42,groups=len(keys),train=train.tolist(),validation=validation.tolist(),test=test.tolist())))
 test_scores=np.column_stack([m.predict_proba(tx)[:,1] for m in models]);prediction=test_scores>=thresholds;majority=(y[train][:,idx].mean(0)>=.5).astype(int);baseline=np.tile(majority,(len(test),1));results=dict(majority=score(y[test][:,idx],baseline,labels),tfidf_logistic=score(y[test][:,idx],prediction,labels))
 with (ROOT/'runtime/model.pkl').open('wb') as f:pickle.dump((vectorizer,models,labels,thresholds,unsupported),f)
 audit.update(training=len(train),validation=len(validation),test=len(test),group_overlap=0)
 report=dict(summary=f"{len(keys):,} normalized message groups; {len(labels)}/{len(names)} labels learned. Duplicate groups never cross splits.",table=[['Model','Micro F1','Macro F1']]+[[k,round(v['micro_F1'],4),round(v['macro_F1'],4)] for k,v in results.items()],figure='/docs/assets/evaluation.png',results=results,thresholds={n:float(t) for n,t in zip(labels,thresholds)},unsupported=unsupported,coverage=dict(learned=len(labels),total=len(names)),etl=audit,source=json.loads((data/'source.json').read_text()),environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__),features=len(vectorizer.vocabulary_),limits=['Scores apply to supported labels; unsupported labels and support counts are disclosed, not silently removed from the dataset.','Ambiguous IDs/nonbinary labels are excluded; duplicate normalized text unions annotations, which may preserve labeling noise.','Random group holdout does not establish generalization to future disasters or new languages.','Translated historical messages and incomplete dataset licensing metadata; raw records/SQLite/model artifacts stay local.','Classifier outputs are not calibrated confidence or emergency decisions.'])
 (ROOT/'docs/evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(report['table']);print(audit);print('unsupported',unsupported)
if __name__=='__main__':main()
