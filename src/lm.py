"""Thin wrapper around a Hugging Face chat model for batched generation with exact token log-probs.

Log-probabilities of generated tokens are recomputed with a teacher-forced forward pass over
prompt+completion using the *raw* model distribution (temperature 1, no top-k/top-p), so they are
independent of any decoding-time logits processors and only the needed positions are kept in memory.
"""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def pick_dtype(name: str):
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    # auto: bf16 on Ampere+ GPUs; float32 otherwise (T4 has no bf16, and fp16 can overflow in Qwen models)
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float32


class LM:
    def __init__(self, model_id: str, dtype: str = "auto", device: str = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = pick_dtype(dtype)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = self._load_model(model_id)
        self.model.eval()

        eos = set()
        gc = getattr(self.model, "generation_config", None)
        if gc is not None and gc.eos_token_id is not None:
            eos.update(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
        if self.tok.eos_token_id is not None:
            eos.add(self.tok.eos_token_id)
        for t in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|eot_id|>"):
            tid = self.tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid != self.tok.unk_token_id and tid is not None and tid >= 0:
                eos.add(tid)
        self.eos_ids = sorted(eos)
        # Replace the model's default generation config (which may carry top-k/top-p/penalties)
        # with a neutral one so sampling is from the raw distribution.
        self.model.generation_config = GenerationConfig(
            eos_token_id=self.eos_ids, pad_token_id=self.tok.pad_token_id,
            bos_token_id=getattr(self.tok, "bos_token_id", None),
        )

    def _load_model(self, model_id):
        kw = dict(dtype=self.dtype)
        try:
            model, info = AutoModelForCausalLM.from_pretrained(model_id, output_loading_info=True, **kw)
            if len(info.get("missing_keys", [])) > 0:
                raise RuntimeError(f"{len(info['missing_keys'])} missing keys with AutoModelForCausalLM")
        except Exception as e:  # e.g. multimodal checkpoints whose weights live under a different prefix
            print(f"[lm] AutoModelForCausalLM failed ({e}); trying AutoModelForImageTextToText")
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
        return model.to(self.device)

    # ------------------------------------------------------------------ prompts
    def render(self, messages) -> str:
        kw = dict(tokenize=False, add_generation_prompt=True)
        try:
            return self.tok.apply_chat_template(messages, enable_thinking=False, **kw)
        except TypeError:
            return self.tok.apply_chat_template(messages, **kw)

    def _encode(self, prompts):
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    @staticmethod
    def _positions(mask):
        pos = mask.long().cumsum(-1) - 1
        return pos.clamp(min=0)

    # ------------------------------------------------------------------ core ops
    @torch.inference_mode()
    def _forward_last(self, ids, mask, keep: int):
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=self._positions(mask),
                         logits_to_keep=keep, use_cache=False)
        return out.logits[:, -keep:, :].float()

    def _answer_cut(self, gen_ids):
        """Return the generated tokens up to (not including) the first EOS or the first newline
        that follows some non-whitespace content."""
        toks = []
        for t in gen_ids:
            if t in self.eos_ids or t == self.tok.pad_token_id:
                break
            text = self.tok.decode(toks + [t], skip_special_tokens=True)
            if "\n" in text.lstrip():
                break
            toks.append(t)
        return toks

    @torch.inference_mode()
    def generate(self, prompts, n=1, do_sample=False, max_new_tokens=24, batch_size=16, fwd_batch_size=16,
                 with_logprobs=True):
        """Generate `n` completions per prompt. Returns (results, stats) where results[i] is a list of n dicts
        {"text", "token_logprobs", "n_tokens"}."""
        cfg = GenerationConfig(
            max_new_tokens=max_new_tokens, do_sample=do_sample, num_return_sequences=n,
            temperature=1.0 if do_sample else None, top_k=0 if do_sample else None,
            top_p=1.0 if do_sample else None, eos_token_id=self.eos_ids, pad_token_id=self.tok.pad_token_id,
        )
        results, n_gen_tokens, t0 = [], 0, time.time()
        for b in range(0, len(prompts), batch_size):
            batch = prompts[b:b + batch_size]
            ids, mask = self._encode(batch)
            out = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg)
            P = ids.shape[1]
            gen = out[:, P:]
            cut = [self._answer_cut(row.tolist()) for row in gen]
            n_gen_tokens += sum(len(c) for c in cut)
            lps = [[] for _ in cut]
            if with_logprobs:
                rep_ids = ids.repeat_interleave(n, dim=0)
                rep_mask = mask.repeat_interleave(n, dim=0)
                for s in range(0, gen.shape[0], fwd_batch_size):
                    g = gen[s:s + fwd_batch_size]
                    G = max(1, max(len(c) for c in cut[s:s + fwd_batch_size]))
                    g = g[:, :G]
                    full = torch.cat([rep_ids[s:s + fwd_batch_size], g], dim=1)
                    fmask = torch.cat([rep_mask[s:s + fwd_batch_size], torch.ones_like(g)], dim=1)
                    logits = self._forward_last(full, fmask, keep=G + 1)[:, :G, :]
                    logp = torch.log_softmax(logits, dim=-1).gather(-1, g.unsqueeze(-1)).squeeze(-1)
                    for j in range(g.shape[0]):
                        k = len(cut[s + j])
                        lps[s + j] = logp[j, :k].tolist()
            for i in range(len(batch)):
                group = []
                for j in range(n):
                    r = i * n + j
                    group.append({"text": self.tok.decode(cut[r], skip_special_tokens=True),
                                  "token_logprobs": lps[r], "n_tokens": len(cut[r])})
                results.append(group)
        stats = {"seconds": time.time() - t0, "generated_tokens": n_gen_tokens,
                 "prompt_tokens": sum(len(self.tok(p, add_special_tokens=False)["input_ids"]) for p in prompts)}
        return results, stats

    @torch.inference_mode()
    def next_token_probs(self, prompts, groups, batch_size=16):
        """For each prompt, probability mass of the next token falling in each group of token ids.
        groups: dict name -> list of token ids. Returns (list of dict name -> prob, stats)."""
        res, t0 = [], time.time()
        for b in range(0, len(prompts), batch_size):
            ids, mask = self._encode(prompts[b:b + batch_size])
            probs = torch.softmax(self._forward_last(ids, mask, keep=1)[:, -1, :], dim=-1)
            for row in probs:
                res.append({k: float(row[v].sum()) for k, v in groups.items()})
        stats = {"seconds": time.time() - t0, "generated_tokens": 0,
                 "prompt_tokens": sum(len(self.tok(p, add_special_tokens=False)["input_ids"]) for p in prompts)}
        return res, stats

    def first_token_ids(self, words):
        """Token ids that start each given word (deduplicated)."""
        ids = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if t:
                ids.add(t[0])
        return sorted(ids)
