"""GPT-2 backbone, tied primary head and optional independent future heads."""
import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel


def horizon_loss(logits, labels, horizon):
    # h_t -> x_(t+h), exactly one shift; EOS is a valid target, PAD never is.
    if horizon >= labels.shape[1]:
        return logits.sum() * 0
    target = labels[:, horizon:]
    valid = target.ne(-100)
    if not valid.any():
        return logits.sum() * 0
    return F.cross_entropy(logits[:, :-horizon].contiguous().view(-1, logits.size(-1)),
                           target.contiguous().view(-1), ignore_index=-100)


class MusicModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = GPT2Config(vocab_size=cfg['vocab_size'], n_positions=cfg['context'],
            n_ctx=cfg['context'], n_embd=cfg['hidden'], n_layer=cfg['layers'], n_head=cfg['heads'],
            pad_token_id=cfg.get('pad_id',0), bos_token_id=cfg.get('bos_id',1), eos_token_id=cfg.get('eos_id',2),
            resid_pdrop=cfg.get('dropout',0.1), embd_pdrop=cfg.get('dropout',0.1), attn_pdrop=cfg.get('dropout',0.1))
        c._attn_implementation = cfg.get('attention','sdpa')
        self.primary = GPT2LMHeadModel(c)
        self.weights = cfg.get('mtp_weights', [])
        self.aux = nn.ModuleList(nn.Linear(c.n_embd,c.vocab_size,bias=False) for _ in self.weights)
        for head in self.aux:
            nn.init.normal_(head.weight, std=c.initializer_range)

    def forward(self, input_ids, attention_mask=None, labels=None):
        output = self.primary.transformer(input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = output.last_hidden_state
        logits = self.primary.lm_head(hidden)
        losses = {}
        if labels is not None:
            losses['t1'] = horizon_loss(logits,labels,1)
            for i, head in enumerate(self.aux):
                losses[f't{i+2}'] = horizon_loss(head(hidden),labels,i+2)
        loss = losses.get('t1')
        if loss is not None:
            loss = loss + sum(w * losses[f't{i+2}'] for i,w in enumerate(self.weights))
        return dict(logits=logits, loss=loss, losses=losses)

    def export(self, directory):
        # Only the standard, tied-head HF model is exported for deployment.
        self.primary.save_pretrained(directory)
