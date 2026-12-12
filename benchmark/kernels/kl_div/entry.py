"""Entry point under test. Same signature and outputs as reference.reference()."""


def kernel(input, target, reduction="batchmean", log_target=False, eps=1e-10):
    from liger_kernel.transformers.functional import liger_kl_div

    return liger_kl_div(
        input=input,
        target=target,
        reduction=reduction,
        log_target=log_target,
        eps=eps,
    )
