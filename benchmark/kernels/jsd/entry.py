"""Entry point under test. Same signature and outputs as reference.reference()."""


def kernel(input, target, shift_labels=None, beta=0.5, ignore_index=-100):
    from liger_kernel.transformers.functional import liger_jsd

    return liger_jsd(
        input=input,
        target=target,
        shift_labels=shift_labels,
        beta=beta,
        ignore_index=ignore_index,
    )
