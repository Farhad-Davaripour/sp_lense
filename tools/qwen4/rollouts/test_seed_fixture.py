"""Model-free registry fixture. It cannot write to the actual Study 05 root."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as c
from promotion import registry


@contextmanager
def seeded(*, bootstrap=True):
    if c.RUN.resolve().is_relative_to(c.LOCAL.resolve()):
        raise AssertionError("Patch common.RUN to a disposable directory first")
    home=c.RUN/"synthetic-training"
    run=home/"run_0001"
    folder=run/"rich/epoch05"
    c.write(run/"MANIFEST.json",dict(synthetic=True))
    c.write(folder/"CANDIDATE.json",dict(adapter_sha256="e"*64))
    key=c.sha(folder/"CANDIDATE.json")
    c.write(folder/"VERIFIED.json",dict(candidate_sha256=key))
    c.write(run/"COMPLETE.json",dict(schema="research5.no-payment-sft.v1",verified_epochs=13,
            optimizer_updates=3183,prior_rl_updates=0,manifest_sha256=c.sha(run/"MANIFEST.json"),
            adapter_sha256="e"*64,candidate_sha256=key))

    def fake(pin,*,full):
        return dict(pin,profile="rich",model_identity_sha256="a"*64,target_mapping_sha256="b"*64,
                    adapter_path=str(folder/"adapters/adapters.safetensors"))

    with patch.object(c,"SFT",home), patch.object(c,"SFT_MANIFEST",c.sha(run/"MANIFEST.json")), \
         patch.object(registry,"_supervised",side_effect=fake):
        if bootstrap:
            registry.bootstrap()
        yield registry._completion()
