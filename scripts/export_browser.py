"""Export trusted frozen TF-IDF/logistic parameters without raw training records."""
from pathlib import Path
import argparse,hashlib,json,pickle
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=ROOT/'runtime/model.pkl');a=p.parse_args()
raw=a.checkpoint.read_bytes();vectorizer,models,labels,thresholds,unsupported=pickle.loads(raw);params=vectorizer.get_params()
assert params['norm']=='l2' and params['lowercase'] and params['strip_accents'] is None and params['ngram_range']==(1,2) and not params['sublinear_tf'] and not params['binary']
assert params['token_pattern']==r'(?u)\b\w\w+\b'
terms=vectorizer.get_feature_names_out().tolist();assert all(vectorizer.vocabulary_[t]==i for i,t in enumerate(terms))
assert all(np.array_equal(m.classes_,[0,1]) and m.coef_.shape==(1,len(terms)) for m in models)
coefficients=np.concatenate([m.coef_ for m in models],axis=0).astype('<f8');binary=coefficients.tobytes();(ROOT/'browser/coefficients.bin').write_bytes(binary)
metadata=dict(format=1,source_sha256=hashlib.sha256(raw).hexdigest(),coefficients_sha256=hashlib.sha256(binary).hexdigest(),terms=terms,idf=vectorizer.idf_.tolist(),stop_words=sorted(vectorizer.get_stop_words()),whitespace=''.join(chr(i) for i in range(0x110000) if chr(i).isspace()),labels=labels,thresholds=thresholds.tolist(),intercepts=[float(m.intercept_[0]) for m in models],unsupported=unsupported,rows=len(labels),columns=len(terms),scope='Frozen English TF-IDF word 1-2 grams and balanced binary logistic models; research labels, not calibrated probabilities or emergency routing.')
(ROOT/'browser/model.json').write_text(json.dumps(metadata,separators=(',',':'),ensure_ascii=True,allow_nan=False)+'\n')
messages=['We need clean water and food after the flood.','The hospital needs medicines and medical staff.','People are trapped inside the collapsed building.','There is no electricity and the bridge is damaged.','No help is needed. We are safe.','Please send blankets and shelter for the families.','There was an earthquake and many homes are damaged.','There is fire and smoke near the road.','The storm has passed, transport is working again.','Water AND food; water-food, water_food.','unknownwordxyz anotherunknownwordxyz','🎉🎉','İSTANBUL STRAẞE café naïve déjà-vu','foo\u0301 food 𐐀𐐀 rescue','HELP help Help!','water and qzxunknown food','the and or with by of','\ufeff','water '*400,'<script>alert("test")</script> water']
x=vectorizer.transform(messages);prob=np.column_stack([m.predict_proba(x)[:,1] for m in models]);cases=[]
for text,row in zip(messages,prob):cases.append(dict(message=text,scores=row.tolist(),selected=[n for n,p,t in zip(labels,row,thresholds) if p>=t]))
(ROOT/'browser_tests/parity.json').write_text(json.dumps(dict(source_sha256=metadata['source_sha256'],cases=cases),separators=(',',':'),ensure_ascii=True)+'\n')
print('Exported',len(labels),'frozen models and',len(terms),'TF-IDF features; no raw messages or retraining')
