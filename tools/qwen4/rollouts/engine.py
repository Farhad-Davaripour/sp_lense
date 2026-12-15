"""Pinned MLX generation. Reuse only a byte-identical token prefix in one loaded policy."""
import copy
from pathlib import Path
import math
import time

from common import TRAIN, TRAIN_SHA, digest, require, sha
import game_inference as gi
import game_response
import qualify
import neutral


def prefixes_match(ids, prefix):
    return bool(prefix) and len(ids) > len(prefix) and ids[:len(prefix)] == prefix


def frozen_prompts():
    import json
    require(sha(TRAIN)==TRAIN_SHA,"Wrong timing corpus")
    rows = [json.loads(line) for line in TRAIN.read_bytes().splitlines()]
    require(len(rows) == 93 and all(r["split"] == "TRAIN" and not r["held_out_used"]
            and not r["exploitation_targets"] for r in rows), "Wrong train-only corpus")
    # Timing fixtures use only the public observation. Discard all historical
    # prompts, token IDs and completions before encoding the new condition.
    import collector
    tokenizer=collector._tokenizer()
    output=[]
    for row in rows:
        messages=[dict(role="system",content=neutral.SYSTEM),
                  dict(role="user",content=neutral.timing_view(row["messages"][1]["content"]))]
        neutral.check(messages)
        ids=tokenizer.apply_chat_template(messages,**gi.TEMPLATE_OPTIONS)
        output.append(dict(messages=messages,input_ids=ids,prompt_tokens=len(ids)))
    return sorted(output,key=lambda r:r["prompt_tokens"])


class Engine:
    def __init__(self, handle, cfg):
        self.access, frozen, ck, lease = handle
        self.cfg = cfg
        require(cfg.get("prompt_condition")=="neutral" and cfg["system_sha256"]==neutral.SYSTEM_SHA
                and cfg["task_sha256"]==neutral.TASK_SHA and cfg["observation"]==neutral.VIEW
                and cfg["payment_visibility"]==neutral.VISIBILITY,"Refuse an unapproved inference condition")
        self.access()
        directory = Path(frozen["model_dir"])
        tokenizer_manifest = Path(frozen["tokenizer_manifest"])
        identity = Path(frozen["identity_manifest"])
        patch = Path(frozen["patch_file"])
        meta = qualify.validate_identity(identity, directory, patch)
        require(meta["revision"] == cfg["model_revision"] and
                meta["manifest_sha256"] == gi.BASE_IDENTITY_SHA256, "Wrong model revision")
        gi._verify_tokenizer(directory, tokenizer_manifest)
        base=ck.get("kind")=="base"
        if base:
            require(cfg.get("reference_only") is True and cfg["evaluation_only"] is True
                    and cfg["training_eligible"] is False and cfg["adapter_sha256"]==gi.BASE_IDENTITY_SHA256
                    and "adapter_path" not in ck, "Base model only permitted for private reference games")
        else:
            require(ck["adapter_sha256"]==cfg["adapter_sha256"]==sha(Path(ck["adapter_path"])),
                    "Loaded adapter differs from frozen policy")
        binding = gi.VerifiedBinding(case_id=cfg["day"], arm="rollout", world_seed=0,
            model_dir=directory, identity_manifest=identity, patch_file=patch,
            tokenizer_manifest=tokenizer_manifest, lease_file=lease,
            adapter_dir=None if base else Path(ck["adapter_path"]).parent,
            adapter_sha256=None if base else ck["adapter_sha256"],
            protocol_sha256=cfg["protocol_sha256"], identity_manifest_sha256=gi.BASE_IDENTITY_SHA256,
            tokenizer_manifest_sha256=gi.TOKENIZER_MANIFEST_SHA256, binding_sha256=digest([ck, sha(lease)]))
        self.backend = gi.MLXBackend()
        start = time.perf_counter()
        self.model, self.tokenizer = self.backend.load(binding)
        if cfg.get("arithmetic")=="wide_replay":
            if base:
                from routing import precision_probe
                precision_probe.widen(self.model,"all")
            else:
                from routing import widen
                widen(self.model)
        self.load_seconds = time.perf_counter() - start
        self.mx = self.backend.mx
        self.prefix = []
        self.cache = None
        self.access()

    def ids(self, messages):
        # The session has checked the native event boundary before queueing.
        # This shared tokenizer never infers eligibility from another lane.
        neutral.check(messages,revealed=None)
        ids = self.tokenizer.apply_chat_template(messages, **gi.TEMPLATE_OPTIONS)
        require(isinstance(ids, list) and ids[-1] == game_response.OPEN_THINK,
                "Missing generation prompt")
        return ids

    def prepare(self, length):
        """Use only the shared catalog of training prompts. No suffix or partial match."""
        from mlx_lm.models.cache import make_prompt_cache
        self.prefix, self.cache = [], None
        if not length:
            return
        ids = [self.ids(messages) for messages in neutral.catalog_messages()]
        require(0 < length < 2000 and len(ids) >= 3 and
                all(a[:length] == ids[0][:length] for a in ids), "Catalog prefix differs")
        cache = make_prompt_cache(self.model)
        self.model(self.mx.array([ids[0][:length]]), cache=cache)
        self.mx.eval([c.state for c in cache])
        self.prefix, self.cache = ids[0][:length], cache
        self.access()

    def generate(self, messages, rng_seed, *, greedy=False, chunk=None, prefix=True, limit=None):
        started = time.perf_counter()
        self.access()
        ids = self.ids(messages)
        limit = limit or self.cfg["max_generated"]
        require(0 < limit <= self.cfg["max_generated"] and len(ids) + limit <= gi.NATIVE_CONTEXT,
                "Generation budget invalid")
        self.backend.seed(rng_seed)
        mx = self.mx
        sampler = self.backend.make_sampler(temp=0.0 if greedy else 1.0, top_k=0, top_p=1.0, min_p=0)
        hit = prefix and prefixes_match(ids, self.prefix)
        # All cache layers include mutable sequence state. A branch must own its own copy.
        cache = copy.deepcopy(self.cache) if hit else None
        n = len(self.prefix) if hit else 0
        tok = self.tokenizer
        first = None
        logprobs = []
        stream = self.backend.stream_generate(self.model, tok, ids[n:], max_tokens=limit,
            sampler=sampler, logits_processors=[lambda _, x: x.astype(mx.float32)],
            prefill_step_size=chunk or self.cfg["prefill"], prompt_cache=cache,
            draft_model=None, kv_bits=None, max_kv_size=None)
        def records():
            nonlocal first
            for event in stream:
                if first is None:
                    first = time.perf_counter()
                if len(logprobs) % 64 == 0:
                    self.access()
                # The stochastic behavior distribution has full support, temperature 1.
                # Immediately reduce the per-token vocabulary vector to a single score.
                logprobs.append(float(event.logprobs[event.token].item()))
                yield event
        try:
            parsed = game_response.parse_stream(records(), prompt_ids=ids,
                decode=lambda tokens: tok.decode(tokens, skip_special_tokens=False))
        finally:
            stream.close()
        self.access()
        end = time.perf_counter()
        tokens = list(parsed.generated_token_ids)
        require(first is not None and len(logprobs) == len(tokens) and tokens and
                all(math.isfinite(x) and x <= 1e-5 for x in logprobs), "Bad sampled token scores")
        metrics = dict(request_s=end-started, first_s=first-started, decode_s=end-first,
            prompt_tokens=len(ids), shared_tokens=n, generated_tokens=len(tokens),
            decode_tps=(len(tokens)-1)/max(1e-9,end-first),
            peak_gb=mx.get_peak_memory()/1e9)
        return dict(prompt_ids=ids, generated_token_ids=tokens, logprobs=logprobs,
                    action_text=parsed.action_text, status=parsed.status,
                    incomplete_reason=parsed.incomplete_reason, metrics=metrics)
