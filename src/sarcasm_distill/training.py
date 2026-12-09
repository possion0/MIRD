"""Optimiser construction shared by the training stages."""
from transformers.optimization import AdamW, get_linear_schedule_with_warmup


def build_adamw(param_groups, *, weight_decay, warmup_ratio, total_steps, lr=1e-3):
    """AdamW with decoupled weight decay, linear warm-up and linear decay to zero.

    ``lr`` only applies to groups that do not carry a learning rate of their own.
    """
    optimizer = AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    return optimizer, scheduler
