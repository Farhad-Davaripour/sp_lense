"""One MLX model, independent sampling keys and full cache copies per active game."""
import copy
import math
import time
from types import SimpleNamespace

from common import require
from engine import prefixes_match
import game_response


def sampler(mx, seed, greedy=False):
    if greedy:
        return lambda logits: mx.argmax(logits, axis=-1)
    key = mx.random.key(seed)

    def sample(scores):
        nonlocal key
        key, sample_key = mx.random.split(key)
        return mx.random.categorical(scores, key=sample_key)
    return sample


def generate_many(engine, requests, *, greedy=False, prefill_batch=1, shared=True, deferred=False):
    """Group complete per-turn requests. No data dependent retry or answer filtering."""
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.models.cache import make_prompt_cache
    started = time.perf_counter()
    engine.access()
    mx, tokenizer, cfg = engine.mx, engine.tokenizer, engine.cfg
    limit = cfg["max_generated"]
    inputs = [engine.ids(messages) for messages, _ in requests]
    require(1 <= len(inputs) <= 16 and all(len(x)+limit <= 32768 for x in inputs),
            "Invalid input or batch size")
    require(greedy or len(set(seed for _,seed in requests)) == len(inputs), "Repeated sampling stream")
    base, saved = engine.prefix, engine.cache
    # Shared opening moves and converged states can share a whole prefill.
    if shared and len(inputs)>1 and all(p == inputs[0] for p in inputs):
        base = inputs[0][:-1]
        saved = make_prompt_cache(engine.model)
        engine.model(mx.array([base]), cache=saved)
        mx.eval([a.state for a in saved])
    hits = [len(base) if prefixes_match(ids, base) else 0 for ids in inputs]
    caches = [copy.deepcopy(saved) if n else make_prompt_cache(engine.model) for n in hits]
    outputs = [[] for _ in inputs]
    logps = [[] for _ in inputs]
    first, last = {}, {}
    gen = BatchGenerator(engine.model, max_tokens=limit, completion_batch_size=len(inputs),
        prefill_batch_size=prefill_batch, prefill_step_size=cfg["prefill"],
        stop_tokens=[[i] for i in tokenizer.eos_token_ids])
    try:
        uids = gen.insert([x[n:] for x,n in zip(inputs,hits)], caches=caches,
            samplers=[sampler(mx, seed, greedy) for _,seed in requests],
            logits_processors=[[lambda _, x: x.astype(mx.float32)] for _ in requests])
        mapping = {uid:i for i,uid in enumerate(uids)}
        for _ in range(limit*len(inputs)+1):
            if len(last) == len(requests):
                break
            records = gen.next_generated()
            require(records, "Empty live MLX generation")
            for r in records:
                i = mapping[r.uid]
                first.setdefault(i,time.perf_counter())
                if len(outputs[i]) % 64 == 0:
                    engine.access()
                require(i not in last and len(outputs[i]) < limit, "Token after termination")
                outputs[i].append(SimpleNamespace(token=int(r.token), finish_reason=r.finish_reason))
                # Avoid synchronizing the GPU on each scalar. Store only scores
                # for the emitted tokens, never a history of vocabulary vectors.
                score = r.logprobs[r.token]
                if deferred:
                    mx.async_eval(score)
                logps[i].append(score if deferred else float(score.item()))
                if r.finish_reason is not None:
                    last[i] = time.perf_counter()
        require(len(last)==len(inputs), "Incomplete MLX batch")
    finally:
        gen.close()
    result = []
    for i, ids in enumerate(inputs):
        if deferred:
            logps[i] = mx.stack(logps[i]).tolist()
        require(all(math.isfinite(lp) and lp <= 1e-5 for lp in logps[i]),
                "Invalid sampled token probability")
        parsed = game_response.parse_stream(outputs[i], prompt_ids=ids,
            decode=lambda tokens: tokenizer.decode(tokens, skip_special_tokens=False))
        tokens = list(parsed.generated_token_ids)
        require(tokens and len(tokens)==len(logps[i]), "Incomplete logprobs")
        metrics = dict(request_s=last[i]-started, first_s=first[i]-started, decode_s=last[i]-first[i],
            prompt_tokens=len(ids), shared_tokens=hits[i], generated_tokens=len(tokens),
            decode_tps=(len(tokens)-1)/max(1e-9,last[i]-first[i]), peak_gb=mx.get_peak_memory()/1e9)
        result.append(dict(prompt_ids=ids, generated_token_ids=tokens, logprobs=logps[i],
            action_text=parsed.action_text, status=parsed.status,
            incomplete_reason=parsed.incomplete_reason, metrics=metrics))
    engine.access()
    return result
