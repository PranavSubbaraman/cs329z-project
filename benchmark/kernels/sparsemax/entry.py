"""Entry point under test. Same signature and outputs as reference.reference()."""


def kernel(input, dim=-1):
    from liger_kernel.transformers.functional import liger_sparsemax

    return liger_sparsemax(input, dim=dim)
