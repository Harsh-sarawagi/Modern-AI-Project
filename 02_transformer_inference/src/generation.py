"""Extracted unchanged from original notebook cells 4, 11 (zero-based).
See docs/known_issues.md before interpreting results.
"""
import torch

model = None
tok = None

def load_model():
    """Explicitly initialize the original CPU float32 model and left-padded tokenizer.

    Loading is deferred to avoid a network download at module import. No decoding
    logic is changed. The original notebook remains the experiment reference.
    """
    global model, tok
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).eval()
    return model, tok


@torch.no_grad()
def decode_batch(prompts, temperature=None, use_cache=True, max_new=128, show_shapes=False):
    # 1. chat template + left-padded batch
    texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True)
             for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True)
    mask = enc.attention_mask                       # (B, L)
    cur_ids = enc.input_ids                         # (B, L)
    cur_pos = (mask.cumsum(-1) - 1).clamp(min=0)    # position ids for left padding

    B = cur_ids.shape[0]
    finished = torch.zeros(B, dtype=torch.bool)
    gen = [[] for _ in range(B)]
    past = None

    for step in range(max_new):
        if show_shapes and step < 4:
            print(f"forward pass {step + 1}: input_ids {tuple(cur_ids.shape)}, "
                  f"attention_mask {tuple(mask.shape)}")

        out = model(input_ids=cur_ids, attention_mask=mask,
                    position_ids=cur_pos, past_key_values=past, use_cache=use_cache)
        logits = out.logits[:, -1, :]               # (B, vocab), last position only

        if temperature:                             # temperature sampling
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1).squeeze(-1)
        else:                                       # greedy
            nxt = logits.argmax(-1)

        nxt = torch.where(finished, torch.tensor(tok.pad_token_id), nxt)
        for i in range(B):
            if not finished[i]:
                gen[i].append(nxt[i].item())
        finished |= (nxt == tok.eos_token_id)
        if finished.all():
            break

        mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype)], dim=1)
        new_pos = cur_pos[:, -1:] + 1
        if use_cache:
            past = out.past_key_values
            cur_ids, cur_pos = nxt[:, None], new_pos            # only the new token
        else:
            cur_ids = torch.cat([cur_ids, nxt[:, None]], dim=1) # whole sequence again
            cur_pos = torch.cat([cur_pos, new_pos], dim=1)

    return [tok.decode(g, skip_special_tokens=True) for g in gen]

@torch.no_grad()
def first_logits(ps):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}],
             tokenize=False, add_generation_prompt=True) for p in ps]
    enc = tok(texts, return_tensors="pt", padding=True)
    pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos)
    return out.logits[:, -1, :]

