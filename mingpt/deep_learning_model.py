import torch
import torch.nn.functional as F
from tqdm import tqdm

from mingpt.loss import diagram_loss
from mingpt.model import GPT


class PreAttentionModel(GPT):
    """
    Model that contains a linear perceptron to process continuous conditioning
    that will ultimately be combined with the token embeddings.
    It's pretty much equivalent to Musemorphose's Pre-attention
    """

    def __init__(
        self,
        config,
        conditioning_size: int,
        cond_embedding_size: int,
        diagram_embed_size: int = 0,
    ):
        """Initialize GPT with a learned embedding for continuous conditioning."""
        super().__init__(
            config, cond_embd=cond_embedding_size, diag_embd=diagram_embed_size
        )
        self.cond_perceptron = torch.nn.Linear(
            in_features=conditioning_size,
            out_features=cond_embedding_size,
            bias=True,
        )

    def forward(self, idx, targets=None, conditioning=None):
        """Compute logits and optional loss for conditioned token sequences."""
        if conditioning is None:
            super().forward(idx, targets=targets)
        device = idx.device
        b, t = idx.size()
        assert t <= self.block_size, (
            f"Cannot forward sequence of length {t}, block size is only {self.block_size}."
        )

        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)

        # Prepare tokens embeddings
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        batch_size, num_tokens, _ = tok_emb.size()
        # Compute conditioning embedding
        cond_emb = self.cond_perceptron(conditioning)
        cond_emb = cond_emb[:, None, :].expand(batch_size, num_tokens, -1)
        # Concat embeddings
        emb = torch.cat([tok_emb + pos_emb, cond_emb], dim=-1)

        # Now forward the model
        x = self.transformer.drop(emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        # compute loss if targets is not None
        loss = None
        if targets is not None:
            logits[targets == self.padding_value] = -1
            targets[targets == self.padding_value] = -1
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        conditioning=None,
        meta=None,
        diagrams_per_onset=None,
        until_token: int | None = None,
        temperature=1,
        do_sample=False,
        top_k=None,
    ):
        """Autoregressively generate tokens using conditioning and sampling options."""
        if idx.ndim == 1:
            idx = idx[None, :]
        if conditioning.ndim == 1:
            conditioning = conditioning[None, :]
        for _ in tqdm(range(max_new_tokens)):
            idx_cond = (
                idx if idx.size(1) <= self.block_size else idx[:, -self.block_size :]
            )

            logits, _ = self(idx_cond, conditioning=conditioning)

            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("Inf")
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # either sample from the distribution or take the most likely element
            if do_sample:
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                _, idx_next = torch.topk(probs, k=1, dim=-1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
            if until_token is not None and idx_next == until_token:
                return idx
        return idx


class PreAttentionDiagramModel(PreAttentionModel):
    """Preattention model that also embeds per-onset chord diagrams."""
    def __init__(
        self,
        config,
        conditioning_size: int,
        cond_embedding_size: int,
        diagram_cond_size: int,
        diagram_embed_size: int,
        additional_loss: bool = False,
        add_loss_weight: float = 0.01,
    ):
        """Initialize a preattention model with chord-diagram embeddings."""
        super().__init__(
            config, conditioning_size, cond_embedding_size, diagram_embed_size
        )
        self.diag_perceptron = torch.nn.Linear(
            in_features=diagram_cond_size,
            out_features=diagram_embed_size,
            bias=True,
        )
        self.additional_loss = additional_loss
        self.add_loss_weight = add_loss_weight

    def forward(self, idx, targets=None, conditioning=None, diagrams=None):
        """Compute logits and optional language-model and diagram losses."""
        device = idx.device
        b, t = idx.size()
        assert t <= self.block_size, (
            f"Cannot forward sequence of length {t}, block size is only {self.block_size}."
        )

        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)

        # Prepare tokens embeddings
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        batch_size, num_tokens, _ = tok_emb.size()
        # Compute conditioning embedding
        cond_emb = self.cond_perceptron(conditioning)
        cond_emb = cond_emb[:, None, :].expand(batch_size, num_tokens, -1)
        # Compute Diagram embeddings
        if diagrams is not None:
            diagrams = torch.flatten(diagrams, start_dim=1)
            diag_emb = self.diag_perceptron(diagrams)
            diag_emb = diag_emb[:, None, :].expand(batch_size, num_tokens, -1)
        else:
            # just fill with zeros
            diag_emb = torch.zeros(
                (batch_size, num_tokens, self.diag_perceptron.out_features),
                device=tok_emb.device,
            )
        # Concat embeddings
        emb = torch.cat([tok_emb + pos_emb, cond_emb, diag_emb], dim=-1)

        # Now forward the model
        x = self.transformer.drop(emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        # compute loss if targets is not None
        loss = None
        if targets is not None:
            if self.additional_loss:
                diag_loss = diagram_loss(logits, diagrams, targets, self.padding_value)
            logits[targets == self.padding_value] = -1
            targets[targets == self.padding_value] = -1
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
            if self.additional_loss:
                loss = loss + (self.add_loss_weight * diag_loss)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        conditioning=None,
        meta=None,
        diagrams_per_onset=None,
        until_token: int | None = None,
        temperature=1,
        do_sample=False,
        top_k=None,
        top_p=None,
        zero_unwanted_probs: bool = False,
        number2token: dict[int, str] | None = None,
    ):
        """Generate tokens while optionally masking strings outside active diagrams."""
        if zero_unwanted_probs and number2token is None:
            raise ValueError(
                "number2token dict must be provided if probabilities need to be zeroed out."
            )
        if idx.ndim == 1:
            idx = idx[None, :]
        batch, num_tokens = idx.shape
        if conditioning.ndim == 1:
            conditioning = conditioning[None, :]
        if meta is not None:
            if meta.ndim == 2:
                # meta should be [batch, num eighth notes, num_strings]
                meta = meta[None, :, :]
        else:
            # will be created in the forward pass
            meta = None
        bar_counter = 0
        current_onset = 4 * bar_counter
        blocked_strings = []
        diag_onsets = list(diagrams_per_onset.keys())
        # divide by ticks
        diag_onsets = [o / 12 for o in diag_onsets]
        diagrams = list(diagrams_per_onset.values())
        current_diag = None
        for i, o in enumerate(diag_onsets):
            if o <= current_onset:
                current_diag = diagrams[i]
        if current_diag is not None:
            for i, c in enumerate(current_diag.split(".")):
                if c == "x":
                    blocked_strings.append(6 - i)
        for _ in tqdm(range(max_new_tokens)):
            idx_cond = (
                idx if idx.size(1) <= self.block_size else idx[:, -self.block_size :]
            )

            logits, _ = self(idx_cond, conditioning=conditioning, diagrams=meta)

            logits = logits[:, -1, :] / temperature
            # optionally zero probabilities (or -∞ logits) of unwanted strings
            if zero_unwanted_probs:
                for s in blocked_strings:
                    logits[:, s] = -float("Inf")
            # optionally crop the logits to only the top k options
            if top_k is not None and top_p is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("Inf")
            # apply nucleus sampling if top_p is provided
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(
                    logits, descending=True, dim=-1
                )
                cumulative_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1), dim=-1
                )
                # Remove tokens with cumulative probability above top_p
                sorted_mask = cumulative_probs > top_p
                # Shift mask right to keep at least one token
                sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                sorted_mask[..., 0] = 0
                # Set logits of masked tokens to -inf
                sorted_logits[sorted_mask] = -float("Inf")
                # Scatter back to original indexing
                logits = logits.scatter(1, sorted_indices, sorted_logits)
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # either sample from the distribution or take the most likely element
            if do_sample:
                idx_next = torch.multinomial(probs, num_samples=1)
            else:
                _, idx_next = torch.topk(probs, k=1, dim=-1)
            if zero_unwanted_probs:
                # check if current onset is updated:
                token = number2token[idx_next.item()]
                if token == "<bar>":
                    bar_counter += 1
                if "onset" in token:
                    current_onset = int(token.split(":")[1]) / 12 + bar_counter * 4
                    blocked_strings = []
                    for i, o in enumerate(diag_onsets):
                        if o <= current_onset:
                            current_diag = diagrams[i]
                    if current_diag is not None:
                        for i, c in enumerate(current_diag.split(".")):
                            if c == "x":
                                blocked_strings.append(6 - i)
            # Append the sampled token and continue the autoregressive loop.
            idx = torch.cat((idx, idx_next), dim=1)
            if until_token is not None and idx_next == until_token:
                return idx
        return idx
