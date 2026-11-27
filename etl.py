import hashlib,json,re,sqlite3,urllib.request
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
def normalize(text):return re.sub(r'\W+',' ',text.casefold()).strip()
def clean(messages,categories):
 if not {'id','message'}<=set(messages) or not {'id','categories'}<=set(categories):raise ValueError('Missing source columns')
 m=messages[['id','message']].drop_duplicates();c=categories[['id','categories']].drop_duplicates();ambiguous=set(m.loc[m.id.duplicated(False),'id'])|set(c.loc[c.id.duplicated(False),'id'])
 merged=m[~m.id.isin(ambiguous)].merge(c[~c.id.isin(ambiguous)],on='id',validate='one_to_one');names=None;groups={};excluded=0
 for row in merged.itertuples(index=False):
  if not isinstance(row.message,str) or not normalize(row.message):excluded+=1;continue
  parsed={}
  for item in row.categories.split(';'):
   key,value=item.rsplit('-',1)
   if key in parsed:raise ValueError('Duplicate label name')
   parsed[key]=int(value)
  if names is None:names=list(parsed)
  if list(parsed)!=names:raise ValueError('Category schema differs between rows')
  if any(v not in (0,1) for v in parsed.values()):excluded+=1;continue
  key=normalize(row.message);values=np.array(list(parsed.values()),np.int64)
  if key in groups:groups[key][1]=np.maximum(groups[key][1],values)
  else:groups[key]=[row.message,values]
 if not groups:raise ValueError('No valid message groups')
 keys=sorted(groups);return keys,[groups[k][0] for k in keys],np.stack([groups[k][1] for k in keys]),names,dict(raw_messages=len(messages),raw_categories=len(categories),ambiguous_ids_excluded=len(ambiguous),invalid_rows_excluded=excluded,valid_joined_rows=len(merged)-excluded,normalized_groups=len(keys),duplicates_grouped=len(merged)-excluded-len(keys))
def fetch():
 root=ROOT/'runtime/data';root.mkdir(parents=True,exist_ok=True);source={}
 for name in ('disaster_messages.csv','disaster_categories.csv'):
  url='https://raw.githubusercontent.com/sajal2692/disaster-message-classifier/master/data/'+name;path=root/name
  if not path.exists():path.write_bytes(urllib.request.urlopen(url,timeout=45).read())
  source[name]=dict(url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 (root/'source.json').write_text(json.dumps(dict(files=source,cached_utc=datetime.now(timezone.utc).isoformat()),indent=2))
if __name__=='__main__':fetch()
