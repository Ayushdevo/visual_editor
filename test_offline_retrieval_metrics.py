import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from eval import evaluate,main

class OfflineRetrievalTests(unittest.TestCase):
    def test_leave_one_out_perfect_neighbors_and_chunk_equivalence(self):
        embeddings=np.array([[0.],[.1],[4.],[4.1]])
        labels=np.array(["a","a","b","b"])
        result=evaluate(embeddings,labels,chunk=1)
        self.assertEqual(result,{"Recall@1":1.0,"Recall@5":1.0,"Recall@10":1.0,"mAP":1.0})
        self.assertEqual(evaluate(embeddings,labels,chunk=3),result)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"embeddings.npz"
            np.savez(path,embeddings=embeddings,labels=labels)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([str(path),"--chunk","2"]),0)
            self.assertEqual(json.loads(out.getvalue()),result)
    def test_object_pickle_and_invalid_archives_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"object.npz"
            np.savez(path,embeddings=np.array([[0.],[1.]]),labels=np.array([object(),object()]))
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main([str(path)])
