import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import torch
from torchvision.transforms import Normalize

from airbench.engine import fit, ref, split_indices, subset
from airbench.protocol import cfg, design, key, save, select, tables
from airbench.updates import Variant, transform


class AirBenchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.ns = staticmethod(ref.zeropower_via_newtonschulz5.__wrapped__)

    def test_reference(self):
        a = torch.nn.Parameter(torch.randn(5, 3, 3, 3).half())
        b = torch.nn.Parameter(a.detach().clone())
        old = ref.Muon([a], lr=.24, momentum=.6, nesterov=True)
        new = Variant([b], cfg("keller"), self.ns)
        with patch.object(ref, "zeropower_via_newtonschulz5", self.ns):
            for _ in range(4):
                a.grad = torch.randn_like(a)
                b.grad = a.grad.clone()
                old.step()
                new.step()
                self.assertTrue(torch.equal(a,b))

    def test_transforms(self):
        for x in [torch.randn(3,7), torch.randn(9,3), torch.diag(torch.tensor([1.,0.,2.]))]:
            q = self.ns(x)
            for method in ("rms","fixed","adaptive","qr","power"):
                y, w = transform(x, method, self.ns)
                self.assertEqual(y.shape,x.shape)
                self.assertTrue(y.isfinite().all())
                zero, _ = transform(x*0, method, self.ns)
                self.assertEqual(zero.norm(), 0)
                if method in ("fixed","adaptive"):
                    torch.testing.assert_close(y.norm(),q.float().norm())
                    self.assertTrue(0 <= w <= .25)
                if method == "rms":
                    self.assertAlmostEqual(y.norm().item(), min(x.shape)**.5, places=5)
            self.assertTrue(torch.equal(transform(x,"fixed",self.ns,mix=0)[0],q))
            y,_ = transform(x,"fixed",self.ns,mix=1.)
            torch.testing.assert_close(y, x / x.norm() * q.float().norm())

    def test_split(self):
        labels = torch.arange(50000) % 10
        tr,v = split_indices(labels)
        self.assertEqual(len(tr),45000)
        self.assertEqual(torch.unique(torch.cat([tr,v])).numel(),50000)
        self.assertEqual(labels[v].bincount().tolist(),[500]*10)

    def test_training(self):
        loader = ref.CifarLoader.__new__(ref.CifarLoader)
        loader.images = torch.rand(12,3,32,32)
        loader.labels = torch.arange(12)%10
        loader.normalize = Normalize(ref.CIFAR_MEAN,ref.CIFAR_STD)
        loader.batch_size = 4
        loader.aug = dict(flip=True,translate=2)
        tr, val = subset(loader,slice(0,8),True), subset(loader,slice(8,None))
        net = ref.CifarNet().float().to(memory_format=torch.channels_last)
        for c in design("smoke",True):
            row = fit(net,tr,val,c,0,False,True,epochs=1)
            self.assertEqual(row["steps"],2)
            self.assertTrue(0 <= row["tta"] <= 1)
            if c["direction"]["method"] == "adaptive":
                self.assertEqual(len(row["layer_means"]),6)

    def test_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = None
            for phase in ("search","ablate","final"):
                jobs = design(phase,True,selected)
                folder = root/phase
                folder.mkdir()
                save(folder/"manifest.json",dict(jobs=jobs,seeds=[1,2],power=True,selected=selected))
                for c in jobs:
                    for seed in [1,2]:
                        f = folder/f"{key(c)}-{seed}.json"
                        save(f,dict(config=c,seed=seed,plain=.8,tta=.9-c["lr"],train_s=2.))
                if phase == "search":
                    selected = select(root)
                    self.assertEqual(selected["keller"]["lr"],.12)
            self.assertIn("78.000 ± 0.000",tables(root))
            f.unlink()
            with self.assertRaises(ValueError):
                tables(root)


if __name__ == "__main__":
    main()
