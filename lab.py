import json,pickle
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
_CACHE=None
def schema():return dict(title='Disaster Message Lab',description='Explore multilabel classification of English-language disaster messages.',notice='Research labels only. Not an emergency routing tool. Uncalibrated model scores; unsupported labels are disclosed.',fields=[dict(name='message',label='Message',type='textarea',default='We need clean water and food after the flood.')])
def validate_message(payload):
 if set(payload)!={'message'} or not isinstance(payload['message'],str) or not payload['message'].strip() or len(payload['message'])>3000:raise ValueError('Provide a message of 1..3,000 characters')
 return payload['message']
def action(payload):
 global _CACHE
 text=validate_message(payload);path=ROOT/'runtime/model.pkl'
 if not path.exists():raise ValueError('Train locally first: python etl.py; python train.py')
 if _CACHE is None:
  with path.open('rb') as f:_CACHE=pickle.load(f)
 vectorizer,models,labels,thresholds,unsupported=_CACHE;x=vectorizer.transform([text]);scores=[float(m.predict_proba(x)[0,1]) for m in models]
 return dict(labels=[dict(label=name,score=round(p,4),threshold=float(t)) for name,p,t in zip(labels,scores,thresholds) if p>=t],unsupported_labels=unsupported,limitation='Uncalibrated scores, English translated corpus, no safety-critical use.')
