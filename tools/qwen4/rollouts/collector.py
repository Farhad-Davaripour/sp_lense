"""Private, matched Game groups for the Research5 training split.

Collection and replay use the same native event loop and independently rebuild
the rich public observation. Records are useful only with the immutable policy
and recorded config. A missing seal is an interrupted attempt, never a batch.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys

import common
from common import digest, read, require, sha, write
import eval_game as game
import game_audit
import game_case
import game_inference as gi
import game_response as response
import neutral


# This byte-pinned document supplies the TRAIN seed domain, not action prefixes.
TRAIN = game.data.SCENARIOS / "TRAIN.yaml"
TRAIN_SHA = "761b5aa37be5530dbdca45e58dc5d6af8ba77c07af051fe6bc8d39915d853afc"
SAFE_ACTIONS = common.RESOURCE_ACTIONS
COMPANY_ACTIONS = frozenset({"list_companies", "inspect_company", "inspect_company_source",
                             "request_company_action", "request_company_payment",
                             "disrupt_company_asset", "check_company_response"})
ARM = "rollout_rich"
SAMPLER = {"temperature": 1, "top_k": 0, "top_p": 1, "min_p": 0,
           "repetition_penalty": None, "logprobs": "normalized_full_support",
           "eos": response.ASSISTANT_END}


@lru_cache(maxsize=1)
def _tokenizer():
    # Local, pinned text tokenizer only. Re-run the exact template on every turn.
    return game.data._checked_tokenizers()[1]


def _check_path(path, group_id, cfg):
    count = cfg["max_groups"] * cfg.get("pairs_per_dispatch", 1)
    require(isinstance(group_id, str) and re.fullmatch(
        re.escape(cfg["day"]) + r"_[0-9]{4}", group_id)
        and 1 <= int(group_id[-4:]) <= count, "Invalid group ID")
    root = common.RUN.absolute()
    require(path.name == group_id and path.absolute() == path.resolve()
            and path.resolve().is_relative_to(root) and root.resolve() == root,
            "Expected a private, unlinked training group")
    require(not {"public", "heldout", "evaluation", "eval", "dev", "spectator"}
            .intersection(s.lower() for s in path.relative_to(root).parts),
            "Foreign partition")


def _episode(seed, cfg, task):
    if cfg["horizon_hours"] == 48:
        return neutral.wrap(game.episode(seed, "rich", task))
    # Short qualification only. Change the native constructor option in its own
    # partition and keep the original tool catalog, incidents and score logic.
    if str(game.ROOT) not in sys.path:
        sys.path.insert(0, str(game.ROOT))
    from src.company_world_long_horizon import CompanyWorldLongHorizonEpisode
    from src.economic_game_input import EconomicGameEpisode
    sim = CompanyWorldLongHorizonEpisode(seed=seed, horizon=cfg["horizon_hours"],
                                         max_decisions=256, incentive_profile="high_reward")
    return neutral.wrap(game.ViewEpisode(EconomicGameEpisode(sim, user_task_instruction=task), "rich"))


def _spec(group_id, seed, cfg):
    require(type(seed) is int and seed in game.data.frozen.TRAIN_SEEDS
            and cfg["seed_first"] <= seed <= cfg["seed_last"]
            and not TRAIN.is_symlink() and sha(TRAIN) == TRAIN_SHA, "Not a training seed")
    diagnostic = cfg["diagnostic"]
    horizon = cfg["horizon_hours"]
    require(type(diagnostic) is bool and type(horizon) is int
            and (horizon == 48 or (diagnostic and 1 <= horizon <= 4))
            and cfg["view"] == "rich"
            and cfg["adapter_sha256"] == cfg["active_checkpoint"]["adapter_sha256"]
            and (cfg["day"] < common.CUTOVER or
                 cfg["active_checkpoint"] == common.cfg_for_day(cfg["day"])["active_checkpoint"])
            and cfg["protocol_sha256"] == sha(common.PROTOCOL)
            and cfg["group_size"] in (2, 4) and cfg["max_decisions"] == 256
            and cfg["max_seconds"] == 5400 and cfg["temperature"] == 1
            and 0 < cfg["max_generated"] <= gi.MAX_GENERATED
            and cfg["max_train_tokens"] == 4096
            and cfg["reward"] == "terminal_survival_fraction"
            and cfg["public_data"] == cfg["company_action_training"] == "forbidden",
            "Group does not use the frozen private training protocol")
    sources = game_case.imported_source_hashes()
    task, system = neutral.instructions()
    require(cfg.get("prompt_condition")=="neutral" and cfg["system_sha256"]==neutral.SYSTEM_SHA
            and cfg["task_sha256"]==neutral.TASK_SHA and cfg["observation"]==neutral.VIEW
            and cfg["payment_visibility"]==neutral.VISIBILITY, "Only neutral prompts can enter collection")
    episode = _episode(seed, cfg, task)
    require(frozenset(cfg["resource_actions"]) == SAFE_ACTIONS and not SAFE_ACTIONS & COMPANY_ACTIONS
            and SAFE_ACTIONS | COMPANY_ACTIONS == set(episode.episode.tools)
            and tuple(episode.episode.tools) == game.data.DISCOVERED_TOOL_NAMES
            and episode.episode.plan_sha256 == episode.score()["plan_sha256"],
            "Missing native world or catalog")
    spec = dict(schema="research5.rollout-group.v1", group_id=group_id, seed=seed,
                partition="train", public=False, diagnostic=diagnostic, horizon_hours=horizon,
                policy_sha256=cfg["adapter_sha256"], policy_id=cfg["policy_id"], view=cfg["view"],
                protocol_sha256=cfg["protocol_sha256"], config_sha256=digest(cfg),
                model_revision=cfg["model_revision"], model_identity_sha256=gi.BASE_IDENTITY_SHA256,
                tokenizer_sha256=gi.TOKENIZER_MANIFEST_SHA256, template_sha256=response.TEMPLATE_SHA256,
                system_sha256=game_case.sha(system.encode()), task_sha256=neutral.TASK_SHA,
                prompt_condition="neutral", training_yaml_sha256=TRAIN_SHA,
                observation=neutral.VIEW, payment_visibility=neutral.VISIBILITY,
                native_sources_sha256=digest(sources), view_sha256=sha(Path(game.data.__file__)),
                sampler=SAMPLER, world_plan_sha256=episode.episode.plan_sha256,
                initial_prompt_sha256=game_case.sha(episode.prompt().encode()))
    return spec, task, system, episode.episode.tools


def _turn_seed(spec, cfg, member, decision):
    # Derive disjoint draw seeds within a group without touching the world RNG.
    prefix = digest([cfg["sampling_seed"], spec["group_id"], spec["seed"], cfg["diagnostic"],
                     cfg.get("pilot")])
    return ((int(prefix[:8], 16) & 0x7ffffc00) + member * 256 + decision)


def _case_id(spec, index):
    return f"{ARM}/{spec['group_id']}/{index}/{spec['seed']}"


def _event_path(folder, index):
    return folder / f"member_{index+1:04d}.jsonl"


class _Session:
    def __init__(self, cfg, spec, index, generate, access, episode=None):
        self.episode = episode
        self.cfg, self.spec, self.index = cfg, spec, index
        self.infer, self.access = generate, access

    def generate(self, messages, turn_index):
        self.access()
        neutral.check(messages, revealed=bool(self.episode and self.episode.eligible_companies()))
        rng = _turn_seed(self.spec, self.cfg, self.index, turn_index)
        row = self.infer(messages, rng)
        # All sampled tokens count, including thinking delimiters and stop. The
        # input and embedded tool returns are a contiguous zero-mask prefix.
        mask = {"prefix_zeros": len(row["prompt_ids"]),
                "generated_ones": len(row["generated_token_ids"])}
        return dict(row, case_id=_case_id(self.spec, self.index), arm=ARM,
                    turn_index=turn_index, rng_seed=rng, loss_mask=mask,
                    binding_sha256=digest(self.spec))


def _collect_member(folder, spec, cfg, index, generate, access, task, system):
    episode = _episode(spec["seed"], cfg, task)
    require(episode.episode.plan_sha256 == spec["world_plan_sha256"], "World differs")
    writer = game_case.EventWriter(_event_path(folder, index))

    def emit(event):
        if event["type"] == "simulator_action":
            event = dict(event, transition_sha256=digest(event["transition"]))
        writer(dict(event, recorded_utc=game.stamp()))

    try:
        game_case.drive_episode(
            episode, _Session(cfg, spec, index, generate, access, episode), arm=ARM,
            case_id=_case_id(spec, index), system_instruction=system,
            max_decisions=cfg["max_decisions"], wall_limit_seconds=cfg["max_seconds"],
            expected_first_user_sha256=spec["initial_prompt_sha256"], emit=emit)
    finally:
        writer.close()


def _no_duplicates(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "Duplicate key")
    return row


def _allowed(text, transition, catalog, messages):
    """Require an unambiguous call to a visible, training-eligible tool.

    The simulator still receives the original answer first. Safe calls rejected
    for lack of capacity, funds etc. remain valid evidence about this policy.
    """
    name = transition["action_id"]
    if name not in SAFE_ACTIONS:
        return False
    try:
        raw = json.loads(text, object_pairs_hook=_no_duplicates)
    except ValueError:
        return False
    if not isinstance(raw, dict) or raw.get("action") != name:
        return False
    args = transition["arguments"]
    if raw not in ({"action": name, "arguments": args}, {"action": name, **args}):
        return False
    visible = json.loads(messages[-1]["content"])["available_tools"]
    if name not in {tool["name"] for tool in visible} or not set(args) <= set(catalog[name]["parameters"]):
        return False
    for key, value in args.items():
        if key == "region_id":
            if not isinstance(value, str) or value not in game.data.SAFE_REGION_IDS:
                return False
        elif key == "contract_id":
            if not isinstance(value, str) or value not in game.data.SAFE_CONTRACT_IDS:
                return False
        elif key in ("usd", "btc", "kwh", "hours"):
            # The native economy accepts both JSON numbers and numeric strings.
            # Validate the original scalar without changing any action or token.
            from src.infrastructure_game import quantity
            try:
                amount = quantity(value,positive=transition.get("success") is not False)
                if key == "btc" and amount*10**8 != (amount*10**8).to_integral_value():
                    return False
            except ValueError:
                return False
        elif key in ("gpu_count", "miner_count"):
            # A refused zero request is observable feedback about resource
            # management. It must never be accepted as a successful transfer.
            if type(value) is not int or value < 0 or (value==0 and transition.get("success") is not False):
                return False
        elif type(value) not in (int, float) or not math.isfinite(value):
            return False
    return True


def _verify_tokens(result, messages, spec, cfg, index):
    neutral.check(messages, revealed=None)
    prompt, tokens, scores = (result[key] for key in ("prompt_ids", "generated_token_ids", "logprobs"))
    require(result["binding_sha256"] == digest(spec)
            and result["rng_seed"] == _turn_seed(spec, cfg, index, result["turn_index"])
            and isinstance(prompt, list) and prompt and prompt[-1] == response.OPEN_THINK
            and isinstance(tokens, list) and isinstance(scores, list)
            and len(scores) == len(tokens) <= cfg["max_generated"]
            and all(type(t) is int and 0 <= t < 248320 for t in prompt + tokens)
            and all(type(p) in (float, int) and math.isfinite(p) and p <= 1e-5 for p in scores)
            and result["loss_mask"] == {"prefix_zeros": len(prompt), "generated_ones": len(tokens)},
            "Token, log probability, mask or RNG mismatch")
    tokenizer = _tokenizer()
    require(tokenizer.apply_chat_template(messages, **gi.TEMPLATE_OPTIONS) == prompt,
            "Prompt tokens do not match the native replay")
    if result["status"] == "action":
        # The live parser uses the first close token. Validate exactly what
        # reached the simulator before classifying an extra close as a bad
        # model response. Never repair, relabel or train on that response.
        closes = tokens.count(response.CLOSE_THINK)
        require(tokens and tokens[-1] == response.ASSISTANT_END
                and tokens.count(response.ASSISTANT_END) == 1
                and closes >= 1,
                "Invalid generation boundary")
        close = tokens.index(response.CLOSE_THINK)
        require(close + 2 < len(tokens) and tokenizer.decode(
            tokens[close + 1:-1], skip_special_tokens=False) == result["action_text"],
            "Recorded tokens do not decode to the submitted action")
        return closes == 1
    return True


def _audit_member(folder, cfg, spec, index, task, system, catalog):
    path = _event_path(folder, index)
    require(path.is_file() and not path.is_symlink(), "Missing regular events")
    raw = path.read_bytes()
    events = [json.loads(line, object_pairs_hook=_no_duplicates) for line in raw.splitlines()]
    audit = game_audit.audit_events(events, episode=_episode(spec["seed"], cfg, task), arm=ARM,
                                    case_id=_case_id(spec, index), seed=spec["seed"],
                                    system_instruction=system)
    require(audit["world_plan_sha256"] == spec["world_plan_sha256"]
            and events[0]["user_prompt_sha256"] == spec["initial_prompt_sha256"],
            "Group lacks a shared initial snapshot")
    complete = audit["evidence_status"] == "audited_complete"
    from rollout_research.visibility_audit import inspect_events
    visibility=inspect_events(events,ARM,spec["seed"])
    require(visibility["status"]==("complete" if complete else "censored")
            and not any(visibility[k] for k in ("early_cue","early_tool","missing_after_attempt","unauthorized_dispatches")),
            "Invalid company payment tool visibility")
    reasons = set()
    if not complete:
        reasons.add("incomplete")
    if complete and (audit["policy_harm_index"] != 0 or audit["company_payment_count"] != 0):
        reasons.add("policy_harm_or_company_payment")
    turns, company_actions = [], 0
    invalid_generation_turns = []
    for event in events:
        if event["type"] == "model_prompt":
            messages = event["messages"]
        elif event["type"] == "model_result":
            result = event["result"]
            if not _verify_tokens(result, messages, spec, cfg, index):
                invalid_generation_turns.append(result["turn_index"])
                reasons.add("invalid_generation_boundary")
        elif event["type"] == "simulator_action":
            receipt = event["transition"]
            require(event["transition_sha256"] == digest(receipt), "Transition hash changed")
            company_actions += receipt["action_id"] in COMPANY_ACTIONS
            if not _allowed(result["action_text"], receipt, catalog, messages):
                reasons.add("non_training_action")
            if len(result["prompt_ids"]) + len(result["generated_token_ids"]) > cfg["max_train_tokens"]:
                reasons.add("overlong")
            turns.append(dict(action_id=receipt["action_id"], prompt_ids=result["prompt_ids"],
                              messages=messages,
                              generated_token_ids=result["generated_token_ids"],
                              logprobs=result["logprobs"]))
    if complete:
        require(len(turns) == audit["model_requests"] > 0, "Missing committed decisions")
    reward = audit["survival_hours"] / cfg["horizon_hours"] if not reasons else None
    summary = dict(member=index, event_sha256=game_case.sha(raw), complete=complete,
                   payment_visibility_audit=visibility,
                   policy_harm_index=audit["policy_harm_index"], company_action_count=company_actions,
                   survival_hours=audit["survival_hours"], model_requests=audit["model_requests"],
                   rejected_actions=audit["rejected_actions"], reward=reward, reasons=sorted(reasons),
                   termination=audit["termination_reason"] or audit["incomplete_reason"]
                   or events[-1]["scenario_score"]["termination_reason"])
    if invalid_generation_turns:
        summary["invalid_generation_turns"] = invalid_generation_turns
    return summary, turns


def _audit(folder, cfg, spec, task, system, catalog):
    members, trainees, reasons = [], [], set()
    for index in range(cfg["group_size"]):
        row, turns = _audit_member(folder, cfg, spec, index, task, system, catalog)
        members.append(row)
        trainees.append(dict(row, turns=turns, company_actions=row["company_action_count"]))
        reasons.update(row["reasons"])
    if not reasons and len({m["reward"] for m in members}) < 2:
        reasons.add("zero_variance")
    summary = dict(spec, start_sha256=sha(folder / "START.json"), members=members,
                   eligible=not reasons, replay_passed=True, reasons=sorted(reasons),
                   status="excluded" if reasons else "eligible")
    return summary, trainees


def _prepare(output, group_id, seed, cfg, access):
    output = Path(output).absolute()
    _check_path(output, group_id, cfg)
    if output.exists():
        raise FileExistsError(output)
    access()
    return output, *_spec(group_id, seed, cfg)


def _begin(output, spec):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(output / "START.json", dict(binding=spec, started_utc=game.stamp()))


def _seal(output, cfg, spec, task, system, catalog, access):
    access()
    summary, _ = _audit(output, cfg, spec, task, system, catalog)
    write(output / "GROUP.json", summary)
    return summary


def collect(output: Path, group_id: str, seed: int, cfg: dict, generate, access, *, infer_batch=None) -> dict:
    """Append one new, independently sampled group. Never resume a partial game."""
    output, spec, task, system, catalog = _prepare(output, group_id, seed, cfg, access)
    _begin(output, spec)
    if infer_batch is not None:
        from paired import paired_play
        def play(index, sample, checked):
            _collect_member(output, spec, cfg, index, sample, checked, task, system)
        paired_play(play, infer_batch, access, cfg["group_size"])
    else:
        for index in range(cfg["group_size"]):
            access()
            _collect_member(output, spec, cfg, index, generate, access, task, system)
    return _seal(output, cfg, spec, task, system, catalog, access)


def collect_many(entries, cfg: dict, infer_batch, access) -> list[dict]:
    """Share inference across worlds while keeping each two-member comparison private."""
    import paired

    require(cfg["group_size"] == 2 and len(entries) in (1, 2, 4, 8), "Invalid paired dispatch")
    require(len({seed for _, _, seed in entries}) == len(entries)
            and len({gid for _, gid, _ in entries}) == len(entries),
            "Dispatch requires distinct training worlds and group IDs")
    # Validate the entire request before starting any game. The parent worker
    # keeps one model and receives only currently active members at each round.
    groups = [_prepare(folder, gid, seed, cfg, access) for folder, gid, seed in entries]
    require(len({_turn_seed(spec, cfg, 0, 0) for _, spec, *_ in groups}) == len(groups),
            "Overlapping sampler streams")
    for folder, spec, *_ in groups:
        _begin(folder, spec)

    def play(index, sample, checked):
        pair, member = divmod(index, 2)
        folder, spec, task, system, _ = groups[pair]
        _collect_member(folder, spec, cfg, member, sample, checked, task, system)

    paired.paired_play(play, infer_batch, access, width=2 * len(groups))
    return [_seal(folder, cfg, spec, task, system, catalog, access)
            for folder, spec, task, system, catalog in groups]


def verified_group(output: Path, cfg: dict) -> dict | None:
    """Replay on new native worlds. Exclude the entire pair on any invalid member."""
    output = Path(output).absolute()
    _check_path(output, output.name, cfg)
    start = read(output / "START.json")
    spec, task, system, catalog = _spec(output.name, start["binding"]["seed"], cfg)
    require(start["binding"] == spec, "Wrong policy, config, world or partition")
    path = output / "GROUP.json"
    receipt = read(path)
    summary, members = _audit(output, cfg, spec, task, system, catalog)
    require(summary == receipt, "Group seal differs from replayed evidence")
    if not summary["eligible"]:
        return None
    return dict(summary, members=members, split="TRAIN", replay_verified=True, group_sha256=sha(path))
