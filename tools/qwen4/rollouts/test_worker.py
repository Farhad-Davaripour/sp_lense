"""CPU-only tests for the handoff between model workers and simulator threads."""
from pathlib import Path
import tempfile
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import common
import collector
from paired import paired_play
import worker
from engine import prefixes_match


class WorkerTests(unittest.TestCase):
    def test_exact_prefix(self):
        self.assertTrue(prefixes_match([1,2,3], [1,2]))
        for ids in ([1], [1,2], [2,2,3], [1,3,2]):
            self.assertFalse(prefixes_match(ids,[1,2]))
        self.assertFalse(prefixes_match([1,2],[]))

    def test_order_and_independent_completion(self):
        host = threading.get_ident()
        sizes = []
        outputs = {}
        def simulate(i, request, check):
            check()
            outputs[i] = [request([i],step) for step in range(i+1)]
        def infer(rows):
            self.assertEqual(threading.get_ident(),host)
            sizes.append(len(rows))
            return [(msg[0],seed) for msg,seed in rows]
        paired_play(simulate,infer,lambda:None,width=4)
        self.assertEqual(sizes,[4,3,2,1])
        self.assertEqual(outputs,{i:[(i,k) for k in range(i+1)] for i in range(4)})

    def test_missing_reply_cancels_entire_batch(self):
        with self.assertRaisesRegex(ValueError,"lost a trajectory"):
            paired_play(lambda i,request,check: request([],0),lambda items:[1],lambda:None)

    def test_seeds_in_train_only(self):
        cfg=common.cfg_for_day("2026-12-14")
        ids=[worker.identity(cfg["day"],i,cfg) for i in range(1,cfg["max_groups"]+1)]
        self.assertEqual(len(set(s for _,s in ids)),30)
        self.assertEqual(len(set(n for n,_ in ids)),len(ids))
        self.assertEqual(len(set(s for _,s in ids[:30])),30)
        self.assertTrue(all(seed in collector.game.data.frozen.TRAIN_SEEDS for _,seed in ids))
        with self.assertRaises(ValueError):
            worker.identity(cfg["day"],0,cfg)

    def test_nightly_selection_caps_whole_pairs_independently_of_input_order(self):
        cfg=common.cfg_for_day("2026-12-14")
        names=[worker.identity(cfg["day"],i,cfg)[0] for i in range(1,70)]
        chosen=worker.nightly_ids(cfg,names)
        self.assertEqual(len(chosen),cfg["nightly_max_pairs"])
        self.assertEqual(chosen,worker.nightly_ids(cfg,names[::-1]))
        self.assertEqual(set(worker.nightly_ids(cfg,names[:4])),set(names[:4]))
        with self.assertRaises(ValueError):
            worker.nightly_ids(cfg,names+[names[0]])

    def test_seal_confirms_receipt_and_never_replaces_it(self):
        cfg=common.cfg_for_day("2026-12-14")
        cfg["pairs_per_dispatch"]=1
        name,seed=worker.identity(cfg["day"],1,cfg)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve()
            p=root/"groups"/name/"GROUP.json"
            with patch.object(common,"RUN",root),patch.object(collector,"verified_group",return_value=None):
                common.write(p,{"seed":seed})
                row=dict(status="collected",stage="group-0001",
                         group_sha256=worker.fingerprint(worker.entries(root,cfg,1)),eligible=False)
                for bad in (dict(group_sha256="a"*64),dict(eligible=True),dict(status="failed")):
                    with self.assertRaises(ValueError):
                        worker.seal(root,[{**row,**bad}],cfg,lambda:None)
                self.assertEqual(worker.seal(root,[row],cfg,lambda:None),[])
                with self.assertRaises(FileExistsError):
                    worker.seal(root,[row],cfg,lambda:None)


if __name__=="__main__":
    unittest.main()
