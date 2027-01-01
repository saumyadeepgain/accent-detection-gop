import unittest
import numpy as np
from features import describe, original
from extract_local import plan
from train_local import audit, metrics, select_rank, normscore, model
class Checks(unittest.TestCase):
    def test_features_shape_and_finite(self):
        t=np.arange(2*16000)/16000
        x=(np.sin(2*np.pi*220*t)*.15 + np.sin(2*np.pi*440*t)*.01).reshape(-1,1).astype("float32")
        out=describe(x,16000)
        self.assertEqual(len(out["legacy"]),140)
        self.assertTrue(all(np.isfinite(v).all() for v in out.values()))
        np.testing.assert_array_equal(out["legacy"],original(x,16000))
    def test_silence_and_nonfinite_fail(self):
        with self.assertRaises(ValueError):describe(np.zeros((24000,1)),16000)
        with self.assertRaises(ValueError):describe(np.full((24000,1),np.nan),16000)
    def test_split_deterministic_and_locked(self):
        labels=["english","spanish","arabic","mandarin","french","korean"]
        lens=[579,162,102,65,63,52]
        names=[f"{tag}{i}.mp3" for tag,n in zip(labels,lens) for i in range(n)]
        names += [f"other{i}.mp3" for i in range(2138-len(names))]
        p,a=plan(names);q,b=plan(names[::-1])
        self.assertEqual((p,a),(q,b));self.assertEqual(len(p),530)
        self.assertEqual(sum(s=="benchmark_test" for _,s,_ in p.values()),72)
        self.assertEqual(sum(s=="fresh_test" for _,s,_ in p.values()),40)
        self.assertEqual(sum(s=="train_extra" for _,s,_ in p.values()),178)
        with self.assertRaises(ValueError):plan(names[:-1]+[names[0]])
        rows=list(p.values())
        data=dict(y=np.array([x[0] for x in rows]),split=np.array([x[1] for x in rows]),rank=np.array([x[2] for x in rows]))
        for k in ["legacy","mfcc","mel","temporal","prosody"]:data[k]=np.zeros((len(rows),1))
        self.assertTrue(audit(data)["same_fixed_counts"])
        data["rank"][1]=data["rank"][0]
        with self.assertRaises(ValueError):audit(data)
    def test_metrics_absent_label_is_explicit(self):
        m=metrics(np.array([0,0,1,1]),np.array([0,5,1,0]))
        self.assertEqual(m["accuracy"],.5)
        self.assertIsNone(m["recall"][5])
        self.assertEqual(m["confusion_matrix"][0][5],1)
        self.assertEqual(m["covered_labels"],["English","Spanish"])
    def test_val_order_and_ties(self):
        self.assertEqual(select_rank([dict(macro_f1=.4,accuracy=.6),dict(macro_f1=.5,accuracy=.4),dict(macro_f1=.5,accuracy=.4)]),[1,2,0])
    def test_normalized_scores_finite(self):
        np.testing.assert_allclose(normscore(np.array([[2,2,2]])),0)
    def test_standardizer_training_only(self):
        X=np.arange(72).reshape(12,6);Y=np.repeat(np.arange(6),2)
        p=model("ridge",10,False).fit(X,Y)
        np.testing.assert_allclose(p.steps[0][1].mean_,X.mean(0))
        p.decision_function(np.full((6,6),1e7))
        np.testing.assert_allclose(p.steps[0][1].mean_,X.mean(0))
if __name__=="__main__":unittest.main()
