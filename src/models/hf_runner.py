"""Unified HuggingFace causal LLM runner for batched generation and exact log-likelihood scoring."""

from __future__ import annotations

import gc
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class HFModelRunner:
    """Loads an open-source causal LLM in BF16 and exposes batched generation + exact log-prob scoring."""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        supports_system_role: bool = True,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.supports_system_role = supports_system_role

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        # Collect all relevant stop token IDs (e.g. <|eot_id|> for Llama-3, <|im_end|> for Qwen)
        eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            if isinstance(self.tokenizer.eos_token_id, list):
                eos_ids.update(self.tokenizer.eos_token_id)
            else:
                eos_ids.add(self.tokenizer.eos_token_id)
        for tok in ["<|eot_id|>", "<|im_end|>", "</s>", "<|endoftext|>"]:
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                eos_ids.add(tid)
        self.eos_token_ids = sorted(eos_ids)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
            low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()

    def format_chat(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        assistant_prefix: Optional[str] = None,
    ) -> str:
        """Applies model's native chat template, folding system prompt when unsupported (e.g. Mistral-v0.2)."""
        messages: List[Dict[str, str]] = []
        if system_prompt:
            if self.supports_system_role:
                messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": user_prompt})
            else:
                merged = f"[System Instructions]\n{system_prompt}\n\n[User Request]\n{user_prompt}"
                messages.append({"role": "user", "content": merged})
        else:
            messages.append({"role": "user", "content": user_prompt})

        if getattr(self.tokenizer, "chat_template", None):
            try:
                formatted = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                # Fallback if template rejects system role unexpectedly (e.g. Mistral-v0.2)
                merged = (
                    f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
                )
                formatted = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": merged}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            # Official Meta Llama-2-Chat template when tokenizer_config lacks chat_template
            if system_prompt:
                formatted = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST] "
            else:
                formatted = f"<s>[INST] {user_prompt} [/INST] "

        if assistant_prefix:
            formatted = formatted + assistant_prefix
        return formatted

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 160,
        temperature: float = 0.0,
        top_p: float = 0.95,
        batch_size: int = 8,
        seed: Optional[int] = None,
    ) -> List[str]:
        """Generates completions for a list of pre-formatted prompts."""
        self.tokenizer.padding_side = "left"
        outputs: List[str] = []

        do_sample = temperature > 1e-5
        if do_sample and seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        for i in range(0, len(prompts), batch_size):
            batch = list(prompts[i : i + batch_size])
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(self.device)
            input_len = enc["input_ids"].shape[1]

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.eos_token_ids,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            gen_ids = self.model.generate(**enc, **gen_kwargs)
            new_tokens = gen_ids[:, input_len:]
            decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            outputs.extend([d.strip() for d in decoded])

        return outputs

    @torch.inference_mode()
    def score_continuations(
        self,
        context: str,
        continuations: Sequence[str],
        batch_size: int = 16,
    ) -> List[Tuple[float, float, int]]:
        """
        Computes exact conditional log-likelihood log P(continuation | context).
        Returns list of (sum_logprob, mean_logprob, num_continuation_tokens) for each continuation.
        """
        self.tokenizer.padding_side = "right"
        ctx_ids = self.tokenizer.encode(context, add_special_tokens=True)
        ctx_len = len(ctx_ids)

        full_seqs: List[List[int]] = []
        cont_lens: List[int] = []
        for cont in continuations:
            # Encode context+cont together to avoid BPE boundary mismatch, then find exact continuation slice
            full_ids = self.tokenizer.encode(context + cont, add_special_tokens=True)
            if len(full_ids) <= ctx_len:
                # Fallback: encode continuation separately
                cont_ids = self.tokenizer.encode(cont, add_special_tokens=False)
                if not cont_ids:
                    cont_ids = [self.tokenizer.eos_token_id]
                full_ids = ctx_ids + cont_ids
            full_seqs.append(full_ids)
            cont_lens.append(len(full_ids) - ctx_len)

        results: List[Tuple[float, float, int]] = []
        pad_id = self.tokenizer.pad_token_id

        for i in range(0, len(full_seqs), batch_size):
            batch_seqs = full_seqs[i : i + batch_size]
            batch_clens = cont_lens[i : i + batch_size]
            max_len = max(len(s) for s in batch_seqs)

            input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long)
            for row, seq in enumerate(batch_seqs):
                input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[row, : len(seq)] = 1

            input_ids = input_ids.to(self.device)
            attn_mask = attn_mask.to(self.device)

            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            target_ids = input_ids[:, 1:]
            token_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

            for row, (seq, clen) in enumerate(zip(batch_seqs, batch_clens)):
                # Continuation tokens occupy indices [ctx_len .. len(seq)-1] in seq,
                # which correspond to positions [ctx_len-1 .. len(seq)-2] in token_lps.
                start_pos = max(0, len(seq) - clen - 1)
                end_pos = len(seq) - 1
                if end_pos <= start_pos:
                    results.append((-1e9, -1e9, 0))
                else:
                    seg = token_lps[row, start_pos:end_pos]
                    s_lp = float(seg.sum().item())
                    n_tok = int(seg.numel())
                    results.append((s_lp, s_lp / max(n_tok, 1), n_tok))

        return results

    @torch.inference_mode()
    def score_sequences(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
    ) -> List[Tuple[float, float, int]]:
        """Computes unconditional sequence log-likelihood (sum_lp, mean_lp, num_tokens) for each text."""
        self.tokenizer.padding_side = "right"
        results: List[Tuple[float, float, int]] = []

        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=True,
            ).to(self.device)
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]

            logits = self.model(input_ids=input_ids, attention_mask=attn_mask).logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            target_ids = input_ids[:, 1:]
            target_mask = attn_mask[:, 1:].float()
            token_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1) * target_mask

            sums = token_lps.sum(dim=-1)
            counts = target_mask.sum(dim=-1).clamp(min=1.0)
            means = sums / counts

            for s, m, c in zip(sums.tolist(), means.tolist(), counts.tolist()):
                results.append((float(s), float(m), int(c)))

        return results

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
