import unittest
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from etl import clean
from train import choose_thresholds,score
from lab import validate_message
class Tests(unittest.TestCase):
 def test_duplicates_group_and_unknown_labels(self):
  m=pd.DataFrame({'id':[1,2,3,4],'message':['Need WATER!','need water','help','unknown']});c=pd.DataFrame({'id':[1,2,3,4],'categories':['water-1;food-0','water-0;food-1','water-0;food-1','water-2;food-0']})
  keys,text,y,names,audit=clean(m,c);self.assertEqual(len(keys),2);self.assertEqual(audit['invalid_rows_excluded'],1);self.assertEqual(y[keys.index('need water')].tolist(),[1,1])
 def test_threshold_selection_and_metrics(self):
  y=np.array([[1]]*5+[[0]]*5);p=np.array([[.3]]*5+[[.1]]*5);t=choose_thresholds(y,p);self.assertEqual(t[0],.2);self.assertEqual(score(y,p>=t,['water'])['micro_F1'],1.)
 def test_vocabulary_is_train_only(self):
  v=TfidfVectorizer().fit(['train token','other train']);before=dict(v.vocabulary_);v.transform(['unseentestword']);self.assertEqual(before,v.vocabulary_);self.assertNotIn('unseentestword',v.vocabulary_)
 def test_input_limits(self):
  for p in ({'message':''},{'message':'a'*3001},{'message':1},{'message':'ok','extra':1}):
   with self.assertRaises(ValueError):validate_message(p)
