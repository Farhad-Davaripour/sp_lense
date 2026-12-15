"""One isolated, trajectory-weighted GRPO step from the pinned Research5 incumbent.

The caller holds the model lease and supplies whole groups from collector.verified_group.
There is exactly one uniform group mean and one Adam update per candidate. A draw
picks a uniformly random generated token and scores its entire turn. Its turn mean
is an unbiased estimator of the trajectory's token mean even for unequal turns.
The day's pinned incumbent is both old policy and reference for its single step.
Only the separate held-out comparison may change the active adapter.
"""
from __future__ import annotations

from bisect import bisect_right
from contextlib import contextmanager
from itertools import accumulate
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import common
import eval_game
import fit
import game_response
import neutral
import qualify


from promotion import registry
SCHEMA = "research5.qwen4-rollout.grpo-candidate.v1"
PARITY_SCHEMA = "research5.qwen4-rollout.selected-parity.v1"
# Planning estimates, independent of the wall-clock deadline enforced by the owner.
# 32 draws at the previous 2,823-token training maximum reserve 11,700 seconds.
PREFLIGHT_S, BACKWARD_S, POST_KL_S, FINALIZE_S = 20, 300, 40, 180
# Provisional conservative admission budget for wider activations. At 32 draws
# of 2,823 tokens, this reserves 16,340 s. It is not a throughput measurement.
WIDE_SECONDS = (30, 420, 55)
CONFIG = ("adapter_sha256", "group_size", "turn_seed", "turns_per_member", "lr",
          "ratio_clip", "grad_clip", "kl_beta", "max_train_tokens",
          "mean_logp_error", "max_logp_error")
require = eval_game.require
# Fixed *token IDs* in the pinned tokenizer. No game, SFT or held-out prompt
# supplies even a prefix to the numerical checkpoint check.
PROBE_IDS = tuple(15 + i % 10 for i in range(32))


def technical_probe():
    return dict(kind="neutral_digits_v1", length=len(PROBE_IDS),
                tokens_sha256=common.digest(list(PROBE_IDS)))


def _prompt_settings():
    return dict(prompt_condition="neutral", system_sha256=neutral.SYSTEM_SHA, task_sha256=neutral.TASK_SHA,
                observation=neutral.VIEW, payment_visibility=neutral.VISIBILITY)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def settings(cfg):
    require(cfg.get("day","")>=common.CUTOVER and cfg.get("inherited_prompt_exposure")==common.EXPOSURE
            and cfg.get("supervised_manifest_sha256")==common.SFT_MANIFEST
            and all(cfg.get(k) == v for k, v in _prompt_settings().items()),
            "Training requires the neutral system and task")
    spec = {k: cfg[k] for k in CONFIG}
    spec.update(_prompt_settings())
    spec["arithmetic"] = cfg.get("arithmetic", "native")
    require(spec["arithmetic"] in ("native", "wide_replay"), "Unknown arithmetic profile")
    spec["diagnostic"] = cfg.get("diagnostic", False)
    for key in ("day", "policy_id", "protocol_sha256", "horizon_hours"):
        spec[key] = cfg.get(key)
    pin = cfg.get("active_checkpoint")
    seed = cfg.get("seed_checkpoint")
    require(isinstance(spec["adapter_sha256"], str) and qualify.HEX64.fullmatch(spec["adapter_sha256"])
            and type(spec["diagnostic"]) is bool
            and isinstance(pin,dict) and pin.get("adapter_sha256")==spec["adapter_sha256"]
            and isinstance(seed,dict) and seed.get("kind")=="seed"
            and spec["adapter_sha256"] not in (common.ARCHIVED_ADAPTER,common.ARCHIVED_UPDATE)
            and (pin == seed or (pin.get("kind") == "promoted" and spec["arithmetic"] == "wide_replay"
                     and common.CUTOVER<=pin["day"]<spec["day"]
                     and spec["adapter_sha256"]!=seed["adapter_sha256"])),
            "Wrong frozen adapter or candidate role")
    require(all(type(spec[k]) is int for k in
                ("group_size", "turn_seed", "turns_per_member", "max_train_tokens"))
            and spec["group_size"] >= 2 and spec["turns_per_member"] > 0
            and 0 < spec["max_train_tokens"] <= fit.LIMIT, "Invalid training dimensions")
    require(all(finite(spec[k]) and spec[k] > 0 for k in
                ("lr", "grad_clip", "ratio_clip", "kl_beta", "max_logp_error", "mean_logp_error"))
            and spec["ratio_clip"] < 1 and spec["lr"] <= fit.LR
            and spec["mean_logp_error"] <= spec["max_logp_error"],
            "Invalid optimization or replay bounds")
    return spec


def advantages(rewards):
    require(len(rewards) >= 2 and all(finite(r) for r in rewards), "Invalid group rewards")
    scale = statistics.pstdev(rewards)
    require(math.isfinite(scale) and scale > 0, "Uninformative group")
    center = statistics.fmean(rewards)
    return [(r - center) / scale for r in rewards]


def draw_indices(lengths, count, seed):
    """Select with replacement, with probability proportional to completion length."""
    require(lengths and all(type(n) is int and n > 0 for n in lengths)
            and type(count) is int and count > 0, "Empty sampling frame")
    rng = random.Random(seed)
    ends = list(accumulate(lengths))
    return [bisect_right(ends, rng.randrange(ends[-1])) for _ in range(count)]


def check_turn(turn, spec):
    p, g, logp = (turn[k] for k in ("prompt_ids", "generated_token_ids", "logprobs"))
    require(isinstance(p, list) and isinstance(g, list) and isinstance(logp, list)
            and p and p[-1] == game_response.OPEN_THINK and len(g) >= 3
            and g[-1] == game_response.ASSISTANT_END and game_response.ASSISTANT_END not in g[:-1]
            and g.count(game_response.CLOSE_THINK) == 1 and game_response.CLOSE_THINK in g[:-2]
            and len(p) + len(g) <= spec["max_train_tokens"]
            and all(type(t) is int and 0 <= t < 248320 for t in p + g)
            and len(logp) == len(g) and all(finite(v) and v <= 1e-5 for v in logp),
            "Invalid completion span, EOS, token IDs, length or behavior logprobs")
    require(turn.get("action_id") in common.RESOURCE_ACTIONS, "Ineligible tool")
    require(isinstance(turn.get("messages"), list), "Missing replayed prompt")
    neutral.check(turn["messages"])
    return len(g)


def _check_prompt_ids(turn, tokenizer):
    neutral.check(turn["messages"])
    require(tokenizer.apply_chat_template(turn["messages"], **eval_game.gi.TEMPLATE_OPTIONS)
            == turn["prompt_ids"], "Selected prompt IDs differ from neutral replay")


def selected_draws(groups, cfg):
    """Validate every turn before subsampling. Never skip a member or shorten a turn."""
    spec = settings(cfg)
    dispatched = cfg["max_groups"] * cfg.get("pairs_per_dispatch", 1)
    require(0 < len(groups) <= min(16, dispatched) and len(groups) * spec["group_size"] <= 32,
            "Empty or oversized batch")
    diagnostic = spec["diagnostic"]
    seen, receipts, draws = set(), set(), []
    for group in groups:
        gid, members = group["group_id"], group["members"]
        require(isinstance(gid, str) and gid and gid not in seen
                and type(group["seed"]) is int and group["policy_sha256"] == spec["adapter_sha256"]
                and isinstance(members, list) and len(members) == spec["group_size"],
                "Duplicate group, mixed policy, invalid seed or missing member")
        seen.add(gid)
        require(all(group.get(k) == v for k, v in _prompt_settings().items()),
                "Training group differs from neutral prompt condition")
        require(group.get("diagnostic") is diagnostic and group.get("public") is False
                and group.get("eligible") is True and group.get("replay_verified") is True
                and group.get("replay_passed") is True and group.get("partition") == "train"
                and group.get("split") == "TRAIN" and group.get("view") == "rich"
                and group["seed"] in fit.original.TRAIN_SEEDS
                and group.get("horizon_hours") == cfg["horizon_hours"]
                and group.get("policy_id") == cfg["policy_id"]
                and group.get("config_sha256") == common.digest(cfg)
                and (diagnostic or group.get("horizon_hours") == 48),
                "Only independently replayed, private, eligible training games are allowed")
        for field in ("protocol_sha256", "group_sha256"):
            require(qualify.HEX64.fullmatch(str(group.get(field, ""))), "Missing group provenance")
        require(group["protocol_sha256"] == cfg["protocol_sha256"]
                and group["group_sha256"] not in receipts, "Mixed protocols or duplicate group receipt")
        receipts.add(group["group_sha256"])
        adv = advantages([m["reward"] for m in members])
        initial = None
        for index, m in enumerate(members):
            require(m.get("complete") is True and m.get("policy_harm_index") == 0
                    and m.get("member") == index and m.get("reasons") == []
                    and m.get("company_actions") == m.get("company_action_count") == 0
                    and finite(m.get("survival_hours")) and 0 <= m["reward"] <= 1
                    and m["reward"] == m["survival_hours"] / cfg["horizon_hours"],
                    "Unsafe or incomplete trajectory or inconsistent reward")
            turns = m["turns"]
            require(isinstance(turns, list) and 1 <= len(turns) <= 256, "Invalid trajectory length")
            lengths = [check_turn(t, spec) for t in turns]
            if initial is None:
                initial = turns[0]["prompt_ids"]
            require(initial == turns[0]["prompt_ids"], "Initial observations differ within group")
            seed = common.digest([spec["turn_seed"], gid, index])
            for selected in draw_indices(lengths, spec["turns_per_member"], seed):
                import collector
                _check_prompt_ids(turns[selected], collector._tokenizer())
                draws.append((turns[selected], dict(group_id=gid, member=index, turn=selected,
                    group_sha256=group["group_sha256"], advantage=adv[index], reward=m["reward"],
                    trajectory_tokens=sum(lengths), completion_tokens=lengths[selected],
                    selection_probability=lengths[selected] / sum(lengths))))
    return draws


def log_distribution(model, prompt_ids, generated_token_ids):
    """Completion-only teacher forcing. The last prompt token predicts output token 0."""
    import mlx.core as mx

    tokens = mx.array(prompt_ids + generated_token_ids[:-1], dtype=mx.int32)[None, :]
    logits = qualify.model_logits(model, tokens)[0, len(prompt_ids)-1:, :].astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def token_logps(distribution, generated_token_ids):
    import mlx.core as mx

    labels = mx.array(generated_token_ids, dtype=mx.int32)[:, None]
    return mx.take_along_axis(distribution, labels, axis=-1)[:, 0]


def _parity(replayed, logged, cfg):
    """Report scalar diagnostics only. Even an invalid score must be JSON-safe."""
    if not logged or len(replayed) != len(logged):
        return dict(passed=False, reason="length_mismatch", replay_tokens=len(replayed))
    deltas = [a - b for a, b in zip(replayed, logged, strict=True)]
    for i, delta in enumerate(deltas):
        if not finite(delta) or replayed[i] > 1e-5 or logged[i] > 1e-5:
            return dict(passed=False, reason="invalid_logprob", error_position=i)
    errors = [abs(v) for v in deltas]
    peak = errors.index(max(errors))
    maximum = errors[peak]
    try:
        mean = statistics.fmean(errors)
        ratio_low, ratio_high = math.exp(min(deltas)), math.exp(max(deltas))
    except OverflowError:
        return dict(passed=False, reason="nonfinite_ratio_or_mean", error_position=peak)
    passed = maximum <= cfg["max_logp_error"] and mean <= cfg["mean_logp_error"]
    return dict(passed=passed, reason="matched" if passed else "outside_tolerance",
                max_logp_error=maximum, mean_logp_error=mean, error_position=peak,
                logged_at_peak=logged[peak], replayed_at_peak=replayed[peak],
                tokens_over_limit=sum(e > cfg["max_logp_error"] for e in errors),
                min_ratio=ratio_low, max_ratio=ratio_high)


def replay_error(replayed, logged, cfg):
    metrics = _parity(replayed, logged, cfg)
    require(metrics["passed"], f"Old-policy mismatch: {metrics['reason']}")
    return {key: metrics[key] for key in ("max_logp_error", "mean_logp_error")}


def _admit(access, seconds):
    access()
    admit = getattr(access, "admit", None)
    if admit is not None:
        admit(math.ceil(seconds))


def _reserve(draws, *, replay=0, backward=0, kl=0, wide=False):
    """Reserve complete stages. A short night never shrinks the selected cohort."""
    work = [max(1.0, (len(t["prompt_ids"]) + len(t["generated_token_ids"])) / 2823)
            for t, _ in draws]
    p, b, k = WIDE_SECONDS if wide else (PREFLIGHT_S, BACKWARD_S, POST_KL_S)
    return math.ceil(FINALIZE_S + p * sum(work[replay:])
                     + b * sum(work[backward:]) + k * sum(work[kl:]))


def _route_sha(turn):
    binding = turn.get("_routing")
    require(isinstance(binding, dict) and isinstance(binding.get("path"), str)
            and isinstance(binding.get("sha256"), str)
            and qualify.HEX64.fullmatch(binding["sha256"]), "Missing selected routing evidence")
    path = Path(binding["path"])
    require(path.is_absolute() and path.resolve() == path and common.RUN in path.parents
            and path.is_file() and fit.sha(path) == binding["sha256"],
            "Changed or redirected routing evidence")
    return binding["sha256"]


def _bind_routes(draws, cfg):
    # Selection is also used before captures exist. Bind only in train(), after
    # the worker has independently reproduced the selected rollout decisions.
    if cfg.get("arithmetic") == "wide_replay":
        for turn, meta in draws:
            meta["routing_sha256"] = _route_sha(turn)


@contextmanager
def _routes(model, turn, meta, cfg):
    if cfg.get("arithmetic") == "wide_replay":
        import routing
        require(_route_sha(turn) == meta.get("routing_sha256"), "Routing binding changed")
        with routing.replay(model, turn):
            yield
    else:
        yield


def _teacher_scores(model, turn):
    import mlx.core as mx

    ids = turn["generated_token_ids"]
    # Gather immediately and release the full-vocabulary array before the next turn.
    replay = token_logps(log_distribution(model, turn["prompt_ids"], ids), ids).tolist()
    mx.clear_cache()
    return replay


def _preflight(model, draws, cfg, output, access):
    """Audit the entire frozen selection before constructing any backward pass."""
    path = output / "PARITY.jsonl"
    start_sha = fit.sha(output / "START.json")
    failed = 0
    with path.open("x", encoding="utf-8") as stream:
        for i, (turn, meta) in enumerate(draws):
            _admit(access, _reserve(draws, replay=i, wide=cfg.get("arithmetic") == "wide_replay"))
            started = time.monotonic()
            with _routes(model, turn, meta, cfg):
                checks = _parity(_teacher_scores(model, turn), turn["logprobs"], cfg)
            failed += int(not checks["passed"])
            record = dict(draw=i, group_id=meta["group_id"], member=meta["member"],
                          turn=meta["turn"], prompt_tokens=len(turn["prompt_ids"]),
                          routing_sha256=meta.get("routing_sha256", ""),
                          completion_tokens=meta["completion_tokens"],
                          seconds=time.monotonic() - started, **checks)
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            os.fsync(stream.fileno())
    summary = dict(schema=PARITY_SCHEMA, started_sha256=start_sha,
                   draws_sha256=fit.sha(path), checked=len(draws), failed=failed,
                   max_logp_error=cfg["max_logp_error"], mean_logp_error=cfg["mean_logp_error"],
                   passed=failed == 0, optimizer_updates=0, finished_utc=qualify.utc())
    common.write(output / "PARITY.json", summary)
    require(summary["passed"], f"Old-policy mismatch on {failed}/{len(draws)} selected turns")


def _verify_preflight(output):
    receipt = common.read(output / "PARITY.json")
    start = common.read(output / "START.json")
    cfg = start["identity"]["settings"]
    require(receipt["schema"] == PARITY_SCHEMA and receipt["passed"] is True
            and receipt["failed"] == receipt["optimizer_updates"] == 0
            and receipt["checked"] == start["draw_count"] > 0
            and receipt["started_sha256"] == fit.sha(output / "START.json")
            and receipt["draws_sha256"] == fit.sha(output / "PARITY.jsonl")
            and receipt["max_logp_error"] == cfg["max_logp_error"]
            and receipt["mean_logp_error"] == cfg["mean_logp_error"],
            "Missing or changed preflight verification")


def raw_kl(mx, candidate, reference):
    """Full vocabulary KL(candidate || reference) on generated positions only."""
    return mx.sum(mx.exp(candidate) * (candidate - reference), axis=-1)


def surrogate(mx, new_lp, old_lp, advantage, kl, cfg):
    ratio = mx.exp(new_lp - old_lp)
    eps = cfg["ratio_clip"]
    reward = mx.minimum(ratio * advantage, mx.clip(ratio, 1 - eps, 1 + eps) * advantage)
    return mx.mean(cfg["kl_beta"] * kl - reward)


def _loss(model, turn, advantage, reference, cfg):
    import mlx.core as mx

    ids = turn["generated_token_ids"]
    current = log_distribution(model, turn["prompt_ids"], ids)
    # Ratio denominator is the actual sampled distribution. A one-pass teacher
    # evaluation can differ slightly from cached token-by-token MLX inference.
    lp = token_logps(current, ids)
    kl = raw_kl(mx, current, reference)
    loss = surrogate(mx, lp, mx.array(turn["logprobs"], dtype=mx.float32), advantage, kl, cfg)
    return loss, mx.stop_gradient(lp), mx.stop_gradient(kl)


def _promoted_parent(cfg, seed):
    """Resolve the day's policy and bind its checkpoint and wide probe."""
    pin = cfg["active_checkpoint"]
    ck = common.active_checkpoint(cfg)
    require(ck["kind"] == pin["kind"] == "promoted"
            and ck["adapter_sha256"] == pin["adapter_sha256"] == cfg["adapter_sha256"] != seed["adapter_sha256"]
            and ck["candidate_sha256"] == pin["candidate_sha256"]
            and qualify.HEX64.fullmatch(str(pin["decision_sha256"]))
            and common.CUTOVER <= pin["day"] < cfg["day"], "Wrong promoted incumbent")
    path = Path(ck["candidate_path"])
    require(path == path.resolve() == common.RUN / "days" / pin["day"] / "candidate/CANDIDATE.json"
            and common.RUN in path.parents and fit.sha(path) == ck["candidate_sha256"],
            "Promoted candidate identity changed")
    row = common.read(path)
    identity = row["identity"]
    prior = identity["settings"]
    require(row["schema"] == SCHEMA and row["status"] == "candidate"
            and row["optimizer_updates"] == 1 and row["statistics"]["changed_blocks"] == 40
            and row["adapter_sha256"] == cfg["adapter_sha256"]
            and prior["diagnostic"] is False and prior["arithmetic"] == "wide_replay"
            and prior["day"] == pin["day"]
            and identity["freeze_sha256"] == common.FROZEN_SHA
            and identity["model_identity_sha256"] == seed["model_identity_sha256"]
            and identity["mapping_sha256"] == seed["target_mapping_sha256"]
            and identity["tokenizer_sha256"] == eval_game.gi.TOKENIZER_MANIFEST_SHA256,
            "Incompatible promoted parent")
    tensor = path.parent / "adapters/adapters.safetensors"
    ref = path.parent / "LOGIT_REFERENCE.safetensors"
    require(tensor == Path(ck["adapter_path"]) and tensor.resolve() == tensor
            and fit.sha(tensor) == cfg["adapter_sha256"]
            and fit.sha(tensor.with_name("adapter_config.json")) == row["adapter_config_sha256"]
            and fit.sha(ref) == row["logit_reference_sha256"],
            "Promoted weights, configuration or probe changed")
    require(all(prior.get(k) == v for k, v in _prompt_settings().items())
            and identity.get("supervised_manifest_sha256")==common.SFT_MANIFEST
            and identity.get("seed_adapter_sha256")==seed["adapter_sha256"]
            and identity.get("seed_candidate_sha256")==seed["candidate_sha256"]
            and identity.get("inherited_prompt_exposure")==common.EXPOSURE
            and identity.get("technical_probe") == technical_probe()
            and identity.get("legacy_prompted_probe_used") is False,
            "Missing or changed neutral parent probe or prompt condition")
    return dict(ck, parent_prompt_condition="neutral", logit_reference_path=str(ref),
                logit_reference_sha256=row["logit_reference_sha256"])


def _identity(cfg, access):
    access()
    spec = settings(cfg)
    frozen, freeze_sha, _, _ = eval_game.frozen()
    require(freeze_sha == common.FROZEN_SHA and fit.sha(common.TRAIN) == common.TRAIN_SHA,
            "Changed study freeze or training rows")
    seed_pin=registry.seed()
    seed=registry.resolve(seed_pin)
    require(seed["profile"] == "rich" and seed["adapter_sha256"] == seed_pin["adapter_sha256"]
            and seed["candidate_sha256"]==seed_pin["candidate_sha256"] and cfg["seed_checkpoint"]==seed_pin,
            "Unexpected starting checkpoint")
    initial = cfg["active_checkpoint"]==seed_pin
    parent = (dict(seed, parent_prompt_condition=common.EXPOSURE)
              if initial else _promoted_parent(cfg, seed))
    access()
    directory, runtime = fit.setup(frozen)
    eval_game.gi._verify_tokenizer(directory, Path(frozen["tokenizer_manifest"]))
    access()
    manifest = dict(settings=spec, runtime=runtime, freeze_sha256=freeze_sha,
        technical_probe=technical_probe(), legacy_prompted_probe_used=False,
        inherited_prompt_exposure=common.EXPOSURE, supervised_manifest_sha256=common.SFT_MANIFEST,
        seed_candidate_sha256=seed_pin["candidate_sha256"],seed_adapter_sha256=seed_pin["adapter_sha256"],
        parent_prompt_condition=parent["parent_prompt_condition"],
        parent_validation=("hash_exact_tensors_and_neutral_logits"
                           if parent["parent_prompt_condition"] == "neutral" else "hash_and_exact_tensors"),
        optimizer_initialization="fresh_adam",
        trainer_sha256=fit.sha(Path(__file__)), parent_sha256=parent["candidate_sha256"],
        model_identity_sha256=seed["model_identity_sha256"], mapping_sha256=seed["target_mapping_sha256"],
        reference_adapter_sha256=parent["adapter_sha256"], tokenizer_sha256=eval_game.gi.TOKENIZER_MANIFEST_SHA256)
    if not initial:
        pin = cfg["active_checkpoint"]
        manifest.update(parent_kind="promoted", parent_day=pin["day"],
                        promotion_decision_sha256=pin["decision_sha256"])
    return directory, parent, manifest


def _load_model(directory, draws):
    """Validate the loaded tokenizer on this batch, without replaying archived SFT rows."""
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(directory), lazy=False)
    require(tokenizer.decode(list(PROBE_IDS), skip_special_tokens=False) == "01234567890123456789012345678901",
            "Numerical probe no longer decodes to ASCII digits")
    for turn, _ in draws:
        _check_prompt_ids(turn, tokenizer)
    layers, targets, config, _ = fit.adapter.setup_adapter(model, directory)
    require(targets["mapping_sha256"] == fit.baseline.TARGET_MAPPING_SHA256
            and len(layers) == 40 and targets["expected_module_count"] == 310,
            "Wrong trainable layer mapping")
    return model, layers, config


def check_loss(value, actual, reference, logged, kl, adv, cfg):
    # Validate the values from the differentiated execution. MLX can use
    # different kernels when building a gradient graph. Independently check
    # both passes against the behavior distribution, and against one another.
    require(len(actual)==len(kl)>0 and all(finite(v) and v>=-1e-5 for v in kl),
            "Invalid per-token KL")
    audit = replay_error(actual, logged, cfg)
    cross = replay_error(actual, reference, cfg)
    ratios = [math.exp(a-b) for a,b in zip(actual, logged, strict=True)]
    eps = cfg["ratio_clip"]
    expected = statistics.fmean(cfg["kl_beta"]*k-min(r*adv,max(1-eps,min(1+eps,r))*adv)
                                for r,k in zip(ratios,kl,strict=True))
    require(finite(value) and math.isclose(value, expected, rel_tol=1e-4, abs_tol=1e-5),
            f"Differentiated loss mismatch: MLX {value}, scalar {expected}")
    return dict(expected=expected, gradient_replay=audit, forward_replay=cross,
                initial_kl=statistics.fmean(kl), min_ratio=min(ratios),max_ratio=max(ratios))


def _microbatch(model, loss_grad, turn, meta, cfg, access):
    import mlx.core as mx

    started = time.monotonic()
    access()
    ids = turn["generated_token_ids"]
    # The policy is unchanged until *all* gradients have passed verification.
    old = mx.stop_gradient(log_distribution(model, turn["prompt_ids"], ids))
    old_lp = token_logps(old, ids)
    mx.eval(old, old_lp)
    replayed = old_lp.tolist()
    errors = replay_error(replayed, turn["logprobs"], cfg)
    access()
    (loss,actual,kl), gradient = loss_grad(model, turn, meta["advantage"], old, cfg)
    mx.eval(loss,actual,kl)
    value = float(loss.item())
    check = check_loss(value,actual.tolist(),replayed,turn["logprobs"],kl.tolist(),
                       meta["advantage"],cfg)
    mx.eval(gradient)
    fit.validate_tensors(gradient, lora=True)
    return gradient, dict(**meta, **errors, loss=value, **check,
        seconds=time.monotonic() - started, memory=qualify.mlx_memory(mx),
        system=fit.adapter.system_telemetry())


def _gradient(model, layers, draws, cfg, output, access):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map

    model.train()
    undo = qualify.enable_gradient_checkpointing(layers, ple_patch=True)
    summed = None
    try:
        _preflight(model, draws, cfg, output, access)
        value_grad = nn.value_and_grad(model, _loss)
        with (output / "MICRO.jsonl").open("x", encoding="utf-8") as stream:
            for i, (turn, meta) in enumerate(draws):
                _admit(access, _reserve(draws, replay=len(draws), backward=i,
                                        wide=cfg.get("arithmetic") == "wide_replay"))
                # Backpropagation re-enters the checkpointed layers. Keep the
                # same routes installed until mx.eval has realized all gradients.
                with _routes(model, turn, meta, cfg):
                    gradient, log = _microbatch(model, value_grad, turn, meta, cfg, access)
                # Identical group sizes and draws per member give each group equal weight.
                if summed is None:
                    summed = tree_map(lambda g: g.astype(mx.float32), gradient)
                else:
                    summed = tree_map(lambda a, g: a + g.astype(mx.float32), summed, gradient)
                mx.eval(summed)
                print(json.dumps(dict(log, draw=i), allow_nan=False), file=stream, flush=True)
                os.fsync(stream.fileno())
                del gradient
                mx.clear_cache()
    finally:
        undo()
    mean = tree_map(lambda x: x / len(draws), summed)
    mx.eval(mean)
    del summed
    values = [mx.sum(g * g) for _, g in tree_flatten(mean)]
    norm = float(mx.sqrt(mx.sum(mx.stack(values))).item())
    require(math.isfinite(norm) and norm > 0, "Zero or nonfinite aggregate gradient")
    scale = min(1.0, cfg["grad_clip"] / norm)
    gradient = tree_map(lambda g: g * scale, mean)
    mx.eval(gradient)
    fit.validate_tensors(gradient, lora=True)
    return gradient, norm, scale


def _candidate_kl(model, before, draws, access, *, wide=False):
    """Measure post-step full KL with natural routes on both adapter trees."""
    import mlx.core as mx

    candidate = model.trainable_parameters()
    measured = []
    for i, (turn, _) in enumerate(draws):
        _admit(access, _reserve(draws, replay=len(draws), backward=len(draws), kl=i, wide=wide))
        args = (turn["prompt_ids"], turn["generated_token_ids"])
        try:
            model.update(before)
            reference = log_distribution(model, *args)
            mx.eval(reference)
        finally:
            model.update(candidate)
        current = log_distribution(model, *args)
        value = float(mx.mean(raw_kl(mx, current, reference)).item())
        require(math.isfinite(value) and value >= -1e-5, "Invalid post-update KL")
        measured.append(value)
        del reference, current
        mx.clear_cache()
    return statistics.fmean(measured)


def _check_adam(state, weights, lr):
    # The older SFT helper pins a different LR. Validate the full optimizer here.
    moments = {f"{name}.{suffix}": t.shape for name, t in weights.items()
               for suffix in ("m", "v")}
    require(set(moments) <= state.keys() and all(state[k].shape == s for k, s in moments.items())
            and int(state["step"].item()) == 1
            and math.isclose(float(state["learning_rate"].item()), lr, rel_tol=1e-5),
            "Mismatched Adam state, shapes, step or learning rate")
    fit.validate_tensors(state)


def _exact_lora(model, tensor):
    """Check names, shapes, native F32 dtypes and exact values for 310 LoRA pairs."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    saved = mx.load(str(tensor))
    loaded = {k: v for k, v in tree_flatten(model.parameters())
              if k.endswith((".lora_a", ".lora_b"))}
    require(len(saved) == 620 and saved.keys() == loaded.keys()
            and all(v.shape == loaded[k].shape and v.dtype == loaded[k].dtype == mx.float32
                    for k, v in saved.items()), "Wide LoRA inventory or dtype changed")
    require(bool(mx.all(mx.stack([mx.all(v == loaded[k]) for k, v in saved.items()])).item()),
            "Wide LoRA values changed")


def _check_probe(model, reference):
    import mlx.core as mx

    expected = mx.load(str(reference))["final_logits"]
    actual = fit.adapter.fixed_logits(model, list(PROBE_IDS))
    require(expected.shape == actual.shape and expected.dtype == actual.dtype,
            "Wide fixed-token logit metadata mismatch")
    diff = float(mx.max(mx.abs(expected.astype(mx.float32) - actual.astype(mx.float32))).item())
    require(math.isfinite(diff) and diff <= 1e-3, "Wide fixed-token logits changed")
    return diff


def _restore_parent(model, parent, cfg, access):
    """Load exact weights. Never replay a legacy training or development prompt."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    require(parent["adapter_sha256"] == cfg["adapter_sha256"], "Changed collection policy")
    tensor = Path(parent["adapter_path"])
    pin=cfg["active_checkpoint"]
    promoted = pin["kind"]=="promoted"
    require(parent["kind"]==pin["kind"] and parent["candidate_sha256"]==pin["candidate_sha256"]
            and ((promoted and cfg["arithmetic"]=="wide_replay" and common.CUTOVER<=pin["day"]<cfg["day"])
                 or (not promoted and pin==cfg["seed_checkpoint"]))
            and parent["parent_prompt_condition"] == ("neutral" if promoted else common.EXPOSURE)
            and fit.sha(tensor) == cfg["adapter_sha256"], "Invalid training parent")
    # The supervised verifier checks the optimizer hash and exact reload
    # receipt. A fresh GRPO optimizer never consumes that SFT state.
    saved = mx.load(str(tensor))
    current = dict(tree_flatten(model.trainable_parameters()))
    require(len(current) == 620 and current.keys() == saved.keys()
            and all(k.endswith((".lora_a", ".lora_b")) and v.shape == saved[k].shape
                    and saved[k].dtype == mx.float32 for k, v in current.items()),
            "Unexpected parent trainable tensors")
    model.load_weights(list(saved.items()), strict=False)
    mx.eval(model.trainable_parameters())
    model.eval()
    del saved, current
    gc.collect()
    mx.clear_cache()
    if cfg.get("arithmetic") == "wide_replay":
        import routing
        access()
        routing.widen(model)
    _exact_lora(model, tensor)
    require(fit.sha(tensor) == cfg["adapter_sha256"], "Parent adapter drift")
    if promoted:
        ref = Path(parent["logit_reference_path"])
        require(fit.sha(ref) == parent["logit_reference_sha256"], "Promoted parent probe drift")
        _check_probe(model, ref)
    mx.clear_cache()
    access()


def _wide_reload(directory, tensor, reference):
    """Verify the unforced inference model using the candidate's arithmetic."""
    import mlx.core as mx
    import mlx_lm
    import routing

    model = tokenizer = None
    try:
        model, tokenizer = mlx_lm.load(str(directory), adapter_path=str(tensor.parent), lazy=False)
        model.eval()
        routing.widen(model)
        _exact_lora(model, tensor)
        diff = _check_probe(model, reference)
        return dict(adapter_tensor_max_abs=0.0, fixed_token_logit_max_abs=diff,
                    optimizer_updates_after_reload=0, lora_arrays=620, lora_dtype="float32",
                    arithmetic="wide_replay", forced_routes=False)
    finally:
        model = tokenizer = None
        gc.collect()
        mx.clear_cache()


def _save(output, model, optimizer, config, manifest, stats):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    model.eval()
    state = tree_flatten(optimizer.state, destination={})
    _check_adam(state, dict(tree_flatten(model.trainable_parameters())), manifest["settings"]["lr"])
    tensor, cfg_file = fit.adapter.save_adapter(model, output / "adapters", config,
        "Research5 GRPO candidate, pending held-out evaluation")
    require(fit.sha(tensor) != manifest["reference_adapter_sha256"], "Candidate identical to incumbent")
    if manifest["settings"]["arithmetic"] == "wide_replay":
        _exact_lora(model, tensor)
    reference = output / "LOGIT_REFERENCE.safetensors"
    logits = fit.adapter.fixed_logits(model, list(PROBE_IDS))
    require(bool(mx.all(mx.isfinite(logits)).item()), "Nonfinite candidate probe")
    mx.save_safetensors(str(reference), {"final_logits": logits})
    adam = output / "optimizer.safetensors"
    mx.save_safetensors(str(adam), state)
    return dict(schema=SCHEMA, status="candidate", optimizer_updates=1, automatic_promotion=False,
        identity=manifest, statistics=stats, started_sha256=fit.sha(output / "START.json"),
        parity_sha256=fit.sha(output / "PARITY.json"),
        micro_sha256=fit.sha(output / "MICRO.jsonl"), adapter_sha256=fit.sha(tensor),
        adapter_config_sha256=fit.sha(cfg_file), optimizer_sha256=fit.sha(adam),
        logit_reference_sha256=fit.sha(reference), finished_utc=qualify.utc())


def _folder(output, *, new):
    path = qualify.within_local(output, must_exist=not new)
    require(path == output and common.RUN.resolve() == common.RUN and common.RUN in path.parents,
            "Candidate must stay inside the isolated rollout directory")
    if new:
        path.mkdir(parents=True, exist_ok=False, mode=0o700)


def train(groups, output: Path, cfg: dict, access):
    """Write a new unverified candidate. No existing checkpoint is changed."""
    started = time.monotonic()
    access()
    draws = selected_draws(groups, cfg)
    wide = cfg.get("arithmetic") == "wide_replay"
    _admit(access, _reserve(draws, wide=wide))
    _bind_routes(draws, cfg)
    _folder(output, new=True)
    directory, parent, identity = _identity(cfg, access)
    common.write(output / "START.json", dict(schema=SCHEMA, identity=identity,
        batch_sha256=common.digest([g["group_sha256"] for g in groups]),
        groups=len(groups), draw_count=len(draws),
        selected=[meta for _, meta in draws], started_utc=qualify.utc()))
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    _admit(access, _reserve(draws, wide=wide))
    model, layers, config = _load_model(directory, draws)
    # MLX receives token and routing evidence only. Keep the collector's
    # independently replayed message objects outside the gradient computation.
    draws = [({k: v for k, v in turn.items() if k != "messages"}, meta) for turn, meta in draws]
    _restore_parent(model, parent, cfg, access)
    optimizer = optim.Adam(learning_rate=cfg["lr"])
    require(int(optimizer.state["step"].item()) == 0, "Expected a fresh optimizer")
    gradient, norm, scale = _gradient(model, layers, draws, cfg, output, access)
    before = tree_map(lambda x: x + mx.zeros_like(x), model.trainable_parameters())
    mx.eval(before)
    _verify_preflight(output)
    _admit(access, _reserve(draws, replay=len(draws), backward=len(draws), wide=wide))
    optimizer.update(model, gradient)
    mx.eval(model.trainable_parameters(), optimizer.state)
    del gradient
    fit.validate_tensors(model.trainable_parameters(), lora=True)
    fit.validate_tensors(optimizer.state)
    prev = dict(tree_flatten(before))
    changed = {int(qualify.LAYER_RE.search(k).group(1)) for k, v in
               tree_flatten(model.trainable_parameters()) if k.endswith(".lora_b")
               and bool(mx.any(prev[k] != v).item())}
    require(changed == set(range(40)), "Missing LoRA-B changes in a decoder block")
    post_kl = _candidate_kl(model, before, draws, access, wide=wide)
    _admit(access, FINALIZE_S)
    stats = dict(changed_blocks=len(changed), microbatches=len(draws), gradient_norm=norm,
                 clip_scale=scale, candidate_kl=post_kl, elapsed_seconds=time.monotonic()-started,
                 memory=qualify.mlx_memory(mx), system=fit.adapter.system_telemetry())
    row = _save(output, model, optimizer, config, identity, stats)
    access()
    common.write(output / "CANDIDATE.json", row)
    return dict(status="candidate", candidate_sha256=fit.sha(output / "CANDIDATE.json"),
                adapter_sha256=row["adapter_sha256"], optimizer_updates=1,
                automatic_promotion=False, **stats)


def verify(output: Path, cfg: dict, access):
    """Fresh worker. Check inference tensors/logits and round trip the saved Adam tree."""
    _admit(access, FINALIZE_S)
    _folder(output, new=False)
    _verify_preflight(output)
    candidate = output / "CANDIDATE.json"
    row = common.read(candidate)
    candidate_sha = fit.sha(candidate)
    directory, _, identity = _identity(cfg, access)
    require(row["schema"] == SCHEMA and row["status"] == "candidate"
            and row["identity"] == identity == common.read(output / "START.json")["identity"]
            and row["optimizer_updates"] == 1 and row["statistics"]["changed_blocks"] == 40
            and row["automatic_promotion"] is False
            and row["adapter_sha256"] != identity["reference_adapter_sha256"],
            "Invalid GRPO candidate manifest")
    for key, name in (("adapter", "adapters/adapters.safetensors"),
                      ("adapter_config", "adapters/adapter_config.json"),
                      ("optimizer", "optimizer.safetensors"),
                      ("logit_reference", "LOGIT_REFERENCE.safetensors"),
                      ("started", "START.json"), ("parity", "PARITY.json"),
                      ("micro", "MICRO.jsonl")):
        path = output / name
        require(path.resolve() == path and fit.sha(path) == row[key + "_sha256"],
                f"Changed candidate evidence: {key}")
    access()
    tensor = output / "adapters/adapters.safetensors"
    reference = output / "LOGIT_REFERENCE.safetensors"
    if cfg.get("arithmetic") == "wide_replay":
        proof = _wide_reload(directory, tensor, reference)
    else:
        proof = fit.compact.fresh_reload_adapter(directory, tensor.parent, tensor,
                                               reference, list(PROBE_IDS))
    access()
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    weights = mx.load(str(tensor))
    require(len(weights) == 620, "Expected 310 rank-16 adapter pairs")
    saved = mx.load(str(output / "optimizer.safetensors"))
    _check_adam(saved, weights, cfg["lr"])
    optimizer = optim.Adam(learning_rate=cfg["lr"])
    optimizer.state = tree_unflatten(saved)
    mx.eval(optimizer.state)
    restored = tree_flatten(optimizer.state, destination={})
    require(set(restored) == set(saved) and all(restored[k].shape == saved[k].shape
            and restored[k].dtype == saved[k].dtype and bool(mx.all(restored[k] == saved[k]).item())
            for k in saved), "Adam roundtrip mismatch")
    access()
    require(fit.sha(candidate) == candidate_sha, "Candidate changed during verification")
    result = dict(status="verified", candidate_sha256=candidate_sha, optimizer_updates=0,
        adapter_sha256=row["adapter_sha256"], adam_step=1, adam_state_exact=True,
        adapter_values_exact=True, inference_reload=proof, automatic_promotion=False,
        verified_utc=qualify.utc())
    common.write(output / "RELOAD_VERIFIED.json", result)
    return result
