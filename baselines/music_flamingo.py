"""Native Music Flamingo prompts and inference, pinned to the paper model."""

from __future__ import annotations
import json, hashlib, re, math, time
from typing import Any, Sequence
import numpy as np

SCHEMA_VERSION = "final-music-flamingo-v1"
PARSER_VERSION = "decimal-rating-v1"
CHECKPOINT_REPOSITORY = "nvidia/music-flamingo-hf"
CHECKPOINT_REVISION = "35a2c9071753ee075b0f7fc2fd81151c21389530"
ARCHITECTURE_CLASS = "AudioFlamingo3ForConditionalGeneration"
TRANSFORMERS_VERSION = "5.15.1"
TRANSFORMERS_REVISION = "d56c55bf564ddb176759eb6ec199442682564916"
SOURCE_REVISION = "a406bdc717eea4fee11f9b49391efd98eec0640b"
SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 600
CANDIDATES = (
    "numeric_definition",
    "numeric_anchors3",
    "probability_anchors2",
    "probability_anchors5",
)
NUMERIC_CANDIDATES = CANDIDATES[:2]
PROBABILITY_CANDIDATES = CANDIDATES[2:]
OPTION_VALUES = {
    "probability_anchors2": {"A": 0.0, "B": 1.0},
    "probability_anchors5": {"A": 0.0, "B": 0.25, "C": 0.5, "D": 0.75, "E": 1.0},
}


class FinalMusicFlamingoError(RuntimeError):
    """A scientific or artifact contract failed."""


_NUMBER = r"(?:0(?:\.\d+)?|\.\d+|1(?:\.0+)?)"
_FIELD = re.compile(
    rf"(?im)^\s*(?:\*\*|__)?(?:final\s+rating|rating)\s*:(?:\*\*|__)?\s*(`?({_NUMBER})`?)\s*[.!]?\s*$"
)
_BARE = re.compile(rf"^\s*`?({_NUMBER})`?\s*[.!]?\s*$")
_ANY_FIELD = re.compile(r"(?i)(?:final\s+rating|rating)\s*:")
_INTERVAL = re.compile(
    r"(?i)\b(?:between|from)\s+[0-9.]+\s+(?:and|to)\s+[0-9.]+|[0-9.]+\s*[-–]\s*[0-9.]+"
)
_REFUSAL = re.compile(
    r"(?i)\b(?:cannot|can't|unable|refus|insufficient|not possible)\b"
)


def fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def parse_decimal_rating(response: str, *, truncated: bool = False) -> dict[str, Any]:
    """Parse only documented decimal forms without guessing from prose."""

    raw = response.strip()
    base = {
        "parser_version": PARSER_VERSION,
        "raw_response": response,
        "extraction_span": None,
        "raw_number": None,
        "value": None,
    }
    if truncated and re.search(r"(?i)(?:rating\s*:\s*)?(?:0|1)?\.$", raw):
        return {**base, "status": "truncated"}
    if _REFUSAL.search(raw):
        return {**base, "status": "refusal"}
    if _INTERVAL.search(raw):
        return {**base, "status": "ambiguous"}
    matches = list(_FIELD.finditer(raw))
    if matches:
        numbers = [match.group(2) for match in matches]
        values = [float(value) for value in numbers]
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in values):
            return {**base, "status": "out_of_range"}
        if len(set(values)) != 1:
            return {**base, "status": "ambiguous"}
        match = matches[-1]
        return {
            **base,
            "status": "ok_recovered" if len(matches) > 1 else "ok_explicit",
            "extraction_span": [match.start(2), match.end(2)],
            "raw_number": numbers[-1],
            "value": values[-1],
        }
    bare = _BARE.fullmatch(raw)
    if bare:
        value = float(bare.group(1))
        return {
            **base,
            "status": "ok_bare",
            "extraction_span": [bare.start(1), bare.end(1)],
            "raw_number": bare.group(1),
            "value": value,
        }
    if _ANY_FIELD.search(raw):
        possible = re.findall(r"(?i)(?:final\s+rating|rating)\s*:\s*([^\s]+)", raw)
        if any(
            token.lower() in {"nan", "inf", "+inf", "-inf", "infinity"}
            for token in possible
        ):
            return {**base, "status": "out_of_range"}
        if any(
            re.match(r"[-+]?\d+(?:\.\d+)?", token.rstrip(".!`")) for token in possible
        ):
            return {**base, "status": "out_of_range"}
    return {**base, "status": "ambiguous"}


def probability_prediction(
    logits: Sequence[float], values: Sequence[float]
) -> dict[str, Any]:
    if len(logits) != len(values) or len(logits) not in {2, 5}:
        raise FinalMusicFlamingoError(
            "probability logits and values require two or five entries"
        )
    scores = np.asarray(logits, dtype=np.float64)
    references = np.asarray(values, dtype=np.float64)
    if not np.isfinite(scores).all() or not np.isfinite(references).all():
        raise FinalMusicFlamingoError("probability inputs must be finite")
    shifted = scores - scores.max()
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum()
    prediction = float(probabilities @ references)
    if not math.isfinite(prediction) or prediction < 0 or prediction > 1:
        raise FinalMusicFlamingoError("probability prediction is outside [0,1]")
    return {"probabilities": probabilities.tolist(), "prediction": prediction}


def _anchors(row: dict[str, Any]) -> dict[float, str]:
    anchors = {float(item["value"]): str(item["V1"]) for item in row["five_point"]}
    if sorted(anchors) != [0.0, 0.25, 0.5, 0.75, 1.0]:
        raise FinalMusicFlamingoError("V1 five-point anchors differ")
    endpoints = {float(item["value"]): str(item["V1"]) for item in row["two_point"]}
    if endpoints != {0.0: anchors[0.0], 1.0: anchors[1.0]}:
        raise FinalMusicFlamingoError(
            "two-point endpoints differ from five-point endpoints"
        )
    return anchors


def render_prompt(
    candidate_id: str, row: dict[str, Any], *, reverse: bool = False
) -> dict[str, Any]:
    if candidate_id not in CANDIDATES:
        raise FinalMusicFlamingoError(f"unknown candidate: {candidate_id}")
    name = str(row["attribute"])
    definition = str(row["definition"])
    anchors = _anchors(row)
    if candidate_id == "numeric_definition":
        text = (
            "Listen to the audio and rate the following musical attribute.\n"
            f"Attribute: {name}\nDefinition: {definition}\n"
            "Please give a rating between 0 and 1, inclusive. Decimal values are allowed.\n"
            "Return your final rating as Rating: <value>."
        )
        option_map = None
    elif candidate_id == "numeric_anchors3":
        text = (
            "Listen to the audio and rate the following musical attribute.\n"
            f"Attribute: {name}\nDefinition: {definition}\nUse these reference points:\n"
            f"0: {anchors[0.0]}\n0.5: {anchors[0.5]}\n1: {anchors[1.0]}\n"
            "You may give any value between these reference points.\n"
            "Please give a rating between 0 and 1, inclusive. Decimal values are allowed.\n"
            "Return your final rating as Rating: <value>."
        )
        option_map = None
    else:
        canonical = OPTION_VALUES[candidate_id]
        ordered_values = list(canonical.values())
        if reverse:
            ordered_values.reverse()
        letters = list(canonical)
        option_map = {
            letter: value for letter, value in zip(letters, ordered_values, strict=True)
        }
        options = "\n".join(
            f"{letter}: {anchors[value]}" for letter, value in option_map.items()
        )
        text = (
            "Listen to the audio and rate the following musical attribute.\n"
            f"Attribute: {name}\nDefinition: {definition}\n"
            f"Choose the description that best matches the audio:\n{options}\n"
            "Please answer with only the option letter."
        )
    result = {
        "candidate_id": candidate_id,
        "attribute_id": name,
        "text": text,
        "option_map": option_map,
    }
    result["prompt_sha256"] = fingerprint(result)
    return result


def synchronize(torch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _conversation(prompt: str, waveform: np.ndarray[Any, Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": waveform},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def _encoded(
    processor: Any, conversation: list[dict[str, Any]], device: Any, dtype: Any
) -> Any:
    encoded = processor.apply_chat_template(
        [conversation],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        processor_kwargs={
            "audio_kwargs": {
                "sampling_rate": SAMPLE_RATE,
                "return_attention_mask": True,
                "padding": "max_length",
            },
            "common_kwargs": {"return_tensors": "pt", "padding_side": "left"},
        },
    ).to(device)
    for key, value in encoded.items():
        if hasattr(value, "is_floating_point") and value.is_floating_point():
            encoded[key] = value.to(dtype=dtype)
    return encoded


def _contextual_option_ids(
    processor: Any, encoded_ids: Any, option_letters: list[str]
) -> list[int]:
    tokenizer = processor.tokenizer
    prefix = encoded_ids[0].tolist()
    decoded_prefix = tokenizer.decode(prefix, skip_special_tokens=False)
    ids: list[int] = []
    for letter in option_letters:
        combined = tokenizer(
            decoded_prefix + letter, add_special_tokens=False
        ).input_ids
        if len(combined) != len(prefix) + 1 or combined[:-1] != prefix:
            direct = tokenizer(letter, add_special_tokens=False).input_ids
            if len(direct) != 1:
                raise FinalMusicFlamingoError(
                    f"option {letter} is not one token in answer context"
                )
            ids.append(int(direct[0]))
        else:
            ids.append(int(combined[-1]))
    if len(set(ids)) != len(ids):
        raise FinalMusicFlamingoError("option letters do not have distinct token IDs")
    return ids


def _decimal_token_trie(tokenizer: Any, precision: int = 4) -> dict[int, Any]:
    if precision < 1:
        raise FinalMusicFlamingoError("decimal grammar precision must be positive")
    values = {"Rating: 0", "Rating: 1"}
    for digits in range(1, precision + 1):
        values.update(f"Rating: 0.{number:0{digits}d}" for number in range(10**digits))
        values.add("Rating: 1." + "0" * digits)
    eos = int(tokenizer.eos_token_id)
    root: dict[int, Any] = {}
    for text in sorted(values):
        tokens = tokenizer(text, add_special_tokens=False).input_ids + [eos]
        node = root
        for token in tokens:
            node = node.setdefault(int(token), {})
    return root


def _constrained_decimal_generate(
    model: Any,
    cached: dict[str, Any],
    trie: dict[int, Any],
    torch: Any,
    max_tokens: int = 32,
    past_key_values: Any | None = None,
) -> tuple[Any, bool, dict[str, float]]:
    synchronize(torch)
    prefill_started = time.perf_counter()
    prefill = dict(cached)
    if "inputs_embeds" in prefill:
        prefill.pop("input_ids", None)
    output = model(
        **prefill,
        past_key_values=past_key_values,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    synchronize(torch)
    prefill_seconds = time.perf_counter() - prefill_started
    answer_started = time.perf_counter()
    cache = output.past_key_values
    logits = output.logits[0, -1].float()
    node = trie
    generated: list[int] = []
    prompt_length = int(cached["attention_mask"].shape[1])
    eos = int(model.generation_config.eos_token_id)
    for step in range(max_tokens):
        allowed = sorted(node)
        if not allowed:
            raise FinalMusicFlamingoError("decimal grammar reached a dead state")
        allowed_tensor = torch.tensor(allowed, device=logits.device, dtype=torch.long)
        next_token = int(allowed_tensor[torch.argmax(logits[allowed_tensor])].item())
        generated.append(next_token)
        node = node[next_token]
        if next_token == eos:
            synchronize(torch)
            return (
                torch.tensor([generated[:-1]], dtype=torch.long),
                False,
                {
                    "prefill_seconds": prefill_seconds,
                    "answer_seconds": time.perf_counter() - answer_started,
                },
            )
        token_tensor = torch.tensor(
            [[next_token]], device=model.device, dtype=torch.long
        )
        attention_mask = torch.ones(
            (1, prompt_length + step + 1), device=model.device, dtype=torch.long
        )
        output = model(
            input_ids=token_tensor,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        cache = output.past_key_values
        logits = output.logits[0, -1].float()
    synchronize(torch)
    return (
        torch.tensor([generated], dtype=torch.long),
        True,
        {
            "prefill_seconds": prefill_seconds,
            "answer_seconds": time.perf_counter() - answer_started,
        },
    )


def load_model(snapshot, device="cuda:0"):
    import torch, transformers
    from transformers import AutoProcessor

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise FinalMusicFlamingoError(f"requires Transformers {TRANSFORMERS_VERSION}")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    if (
        processor.max_audio_len != MAX_AUDIO_SECONDS
        or int(processor.feature_extractor.sampling_rate) != SAMPLE_RATE
    ):
        raise FinalMusicFlamingoError("processor audio contract differs")
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    cls = getattr(transformers, ARCHITECTURE_CLASS)
    model = cls.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map={"": device},
        attn_implementation="sdpa",
    )
    model.eval()
    return model, processor


def predict(
    model, processor, waveform, row, candidate="probability_anchors5", trie=None
):
    import torch

    prompt = render_prompt(candidate, row)
    waveform = np.asarray(waveform)[: SAMPLE_RATE * MAX_AUDIO_SECONDS]
    if not len(waveform):
        raise FinalMusicFlamingoError("empty audio")
    encoded = _encoded(
        processor, _conversation(prompt["text"], waveform), model.device, model.dtype
    )
    with torch.inference_mode():
        if prompt["option_map"] is not None:
            token_ids = _contextual_option_ids(
                processor, encoded["input_ids"], list(prompt["option_map"])
            )
            result = model(
                **encoded, use_cache=False, logits_to_keep=1, return_dict=True
            )
            logits = result.logits[0, -1, token_ids].double().cpu().numpy()
            return probability_prediction(logits, list(prompt["option_map"].values()))[
                "prediction"
            ]
        if trie is None:
            trie = _decimal_token_trie(processor.tokenizer)
        continuation, truncated, _ = _constrained_decimal_generate(
            model, encoded, trie, torch
        )
        answer = processor.batch_decode(continuation, skip_special_tokens=True)[0]
        parsed = parse_decimal_rating(answer, truncated=truncated)
        if parsed["value"] is None:
            raise FinalMusicFlamingoError(
                f"numeric prediction failed: {parsed['status']}"
            )
        return parsed["value"]
