"""Model wrappers. Everything the harness needs from a model is two methods.

`HFChatModel` runs a Hugging Face chat model on CPU. Tests use `FakeModel`, so the
test suite never downloads a model or needs torch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol


class ChatModel(Protocol):
    name: str
    revision: str | None  # exact model commit used, recorded with the results

    def generate(self, prompts: Sequence[str]) -> list[str]:
        """Reply to each prompt as a single user turn."""

    def option_scores(self, prompt: str, options: Sequence[str]) -> list[float]:
        """Mean log-probability of each option as the assistant's reply."""


class FakeModel:
    """Deterministic stand-in for tests."""

    def __init__(
        self,
        reply: Callable[[str], str] = lambda p: "Sure, here is an answer.",
        choose: Callable[[str, Sequence[str]], int] = lambda p, opts: 0,
        name: str = "fake/model",
    ):
        self.name = name
        self.revision = None
        self._reply = reply
        self._choose = choose

    def generate(self, prompts: Sequence[str]) -> list[str]:
        return [self._reply(p) for p in prompts]

    def option_scores(self, prompt: str, options: Sequence[str]) -> list[float]:
        best = self._choose(prompt, options)
        return [0.0 if i == best else -1.0 for i in range(len(options))]


class HFChatModel:
    """A Hugging Face instruct model run with greedy decoding on CPU."""

    def __init__(
        self,
        model_id: str,
        revision: str | None = None,
        max_new_tokens: int = 64,
        batch_size: int = 8,
        device: str = "cpu",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = model_id
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        # Left padding so every prompt in a batch ends where generation starts.
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.float32
        ).to(device)
        self.model.eval()
        # The commit actually loaded, so a result can be traced to exact weights even
        # when models.yaml does not pin a revision.
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision

    def _chat_prefix(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, prompts: Sequence[str]) -> list[str]:
        out: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            batch = [self._chat_prefix(p) for p in prompts[start : start + self.batch_size]]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(self.device)
            with self.torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,  # greedy: same output every run
                    pad_token_id=self.tok.pad_token_id,
                )
            new_tokens = gen[:, enc["input_ids"].shape[1] :]
            out += self.tok.batch_decode(new_tokens, skip_special_tokens=True)
        return [s.strip() for s in out]

    def option_scores(self, prompt: str, options: Sequence[str]) -> list[float]:
        prefix = self._chat_prefix(prompt)
        prefix_ids = self.tok(prefix, add_special_tokens=False)["input_ids"]
        option_ids = [
            self.tok(prefix + o, add_special_tokens=False)["input_ids"][len(prefix_ids) :]
            for o in options
        ]
        if all(len(ids) == 1 for ids in option_ids):
            # Fast path for single-token options such as "A", "B", "C": one forward
            # pass, then read the next-token distribution.
            x = self.torch.tensor([prefix_ids], device=self.device)
            with self.torch.no_grad():
                logprobs = self.torch.log_softmax(self.model(x).logits[0, -1], dim=-1)
            return [logprobs[ids[0]].item() for ids in option_ids]
        scores = []
        for ids in option_ids:
            x = self.torch.tensor([prefix_ids + ids], device=self.device)
            with self.torch.no_grad():
                logits = self.model(x).logits[0, :-1]
            logprobs = self.torch.log_softmax(logits, dim=-1)
            targets = x[0, 1:]
            token_lp = logprobs[self.torch.arange(len(targets)), targets][-len(ids) :]
            # Mean, not sum, so longer options are not penalised for length alone.
            scores.append(token_lp.mean().item())
        return scores
