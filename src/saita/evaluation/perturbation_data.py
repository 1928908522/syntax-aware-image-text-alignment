"""Generate and assemble syntax-controlled negative captions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence
from urllib import request

from tqdm import tqdm

from saita.evaluation.feature_extraction import EvaluationSample, load_evaluation_samples

PERTURBATION_TYPES = ("build1", "build2", "build3", "build4", "neutral")

PROMPTS = {
    "build1": (
        "Replace one key entity or adjective with a semantically conflicting "
        "word. Preserve the original syntax and word order."
    ),
    "build2": (
        "Add negation at the predicate or modal, or replace a logical verb, "
        "so the meaning conflicts while the syntax remains nearly unchanged."
    ),
    "build3": (
        "Replace one multi-word phrase with a semantically conflicting phrase. "
        "Preserve subject-predicate-object and modifier relations."
    ),
    "build4": (
        "Replace words according to the sentence's syntactic template so the "
        "meaning conflicts, while preserving syntax and word order."
    ),
    "neutral": (
        "Create a shorter, more abstract caption that remains broadly relevant "
        "but removes discriminative details such as color, count, precise "
        "action, spatial relation, age, and fine-grained attributes. Do not add "
        "facts or contradict the original caption."
    ),
}

SYSTEM_PROMPT = (
    "You create English captions for image-text retrieval research. Follow the "
    "requested transformation exactly. Return only one English sentence, with "
    "no explanation, label, quotation marks, or markdown."
)


class TextGenerator(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class OllamaGenerator:
    """Minimal Ollama client with no LangChain dependency."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.3,
        timeout: float = 300.0,
    ) -> None:
        self.model = model
        self.url = base_url.rstrip("/") + "/api/chat"
        self.temperature = temperature
        self.timeout = timeout

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {"temperature": self.temperature},
            }
        ).encode("utf-8")
        http_request = request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(http_request, timeout=self.timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        try:
            text = result["message"]["content"].strip()
        except (KeyError, TypeError) as error:
            raise RuntimeError(f"Unexpected Ollama response: {result}") from error
        text = text.strip('"').strip()
        if not text:
            raise RuntimeError("The language model returned an empty caption")
        return text


def _load_completed_keys(path: Path) -> set[tuple[str, int, str]]:
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                completed.add(
                    (
                        str(record["image_id"]),
                        int(record["caption_index"]),
                        str(record["perturbation"]),
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid generation record at {path}:{line_number}"
                ) from error
    return completed


def generate_perturbations(
    samples: Sequence[EvaluationSample],
    output_path: Path,
    perturbation: str,
    generator: TextGenerator,
    resume: bool = True,
) -> None:
    """Generate one negative per positive caption and save resumable JSONL."""
    if perturbation not in PERTURBATION_TYPES:
        raise ValueError(f"Unknown perturbation type: {perturbation}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_completed_keys(output_path) if resume else set()
    mode = "a" if resume else "w"
    total = sum(len(sample.captions) for sample in samples)
    with output_path.open(mode, encoding="utf-8") as file:
        progress = tqdm(total=total, desc=f"Generating {perturbation}")
        for sample in samples:
            for caption_index, caption in enumerate(sample.captions):
                key = (sample.image_id, caption_index, perturbation)
                if key not in completed:
                    instruction = PROMPTS[perturbation]
                    generated = generator.generate(
                        SYSTEM_PROMPT,
                        f"Instruction: {instruction}\nOriginal caption: {caption}",
                    )
                    record = {
                        "image_id": sample.image_id,
                        "caption_index": caption_index,
                        "perturbation": perturbation,
                        "caption": caption,
                        "generated": generated,
                    }
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file.flush()
                progress.update()
        progress.close()


def _read_jsonl_generations(path: Path) -> dict[tuple[str, int], str]:
    generations: dict[tuple[str, int], str] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = (str(record["image_id"]), int(record["caption_index"]))
                generated = str(record["generated"]).strip()
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid JSONL record at line {line_number}") from error
            if key in generations:
                raise ValueError(f"Duplicate generation for {key}")
            generations[key] = generated
    return generations


def _read_legacy_generations(
    path: Path, samples: Sequence[EvaluationSample]
) -> dict[tuple[str, int], str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    generated = [lines[index - 1] for index, line in enumerate(lines) if line == "-"]
    expected = sum(len(sample.captions) for sample in samples)
    if len(generated) != expected:
        raise ValueError(
            f"Legacy generation file has {len(generated)} outputs; expected {expected}"
        )
    result: dict[tuple[str, int], str] = {}
    position = 0
    for sample in samples:
        for caption_index in range(len(sample.captions)):
            result[(sample.image_id, caption_index)] = generated[position]
            position += 1
    return result


def assemble_perturbed_annotations(
    annotations_path: Path,
    generations_path: Path,
    output_path: Path,
    limit: int | None = None,
) -> dict[str, dict[str, object]]:
    """Combine original captions and generated negatives into evaluation JSON."""
    samples = load_evaluation_samples(annotations_path, limit=limit)
    first_content = next(
        (line.strip() for line in generations_path.read_text(encoding="utf-8").splitlines() if line.strip()),
        "",
    )
    if first_content.startswith("{"):
        generations = _read_jsonl_generations(generations_path)
    else:
        generations = _read_legacy_generations(generations_path, samples)

    assembled: dict[str, dict[str, object]] = {}
    for sample in samples:
        negatives = []
        for caption_index in range(len(sample.captions)):
            key = (sample.image_id, caption_index)
            if key not in generations:
                raise ValueError(f"Missing generated caption for {key}")
            negatives.append(generations[key])
        assembled[sample.image_id] = {
            "id": sample.image_id,
            "caption": list(sample.captions),
            "caption_false": negatives,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(assembled, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary_path.replace(output_path)
    return assembled
