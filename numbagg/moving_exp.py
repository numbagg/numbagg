import numpy as np

from .decorators import float_loops, ndmoveexp
from .utils import FloatArray, FloatArrayT


@ndmoveexp.wrap(
    float_loops(lambda T, R: (T[:], R[:], R, R[:])),
)
def move_exp_nancount(
    a: FloatArrayT, alpha: FloatArray, min_weight: float, out: FloatArrayT
) -> None:
    N: int = len(a)

    count = weight = 0.0

    for i in range(N):
        a_i = a[i]
        alpha_i = alpha[i]
        decay = 1.0 - alpha_i

        count *= decay
        weight *= decay

        if not np.isnan(a_i):
            count += 1
            weight += alpha_i

        if weight >= min_weight:
            out[i] = count
        else:
            out[i] = np.nan


@ndmoveexp.wrap(float_loops(lambda T, R: (T[:], R[:], R, R[:])))
def move_exp_nanmean(
    a: FloatArrayT, alpha: FloatArray, min_weight: float, out: FloatArrayT
) -> None:
    """
    Exponentially weighted moving mean
    """
    N: int = len(a)

    numer = denom = weight = 0.0

    for i in range(N):
        a_i = a[i]
        alpha_i = alpha[i]
        decay = 1.0 - alpha_i

        numer *= decay
        denom *= decay
        weight *= decay

        if not np.isnan(a_i):
            numer += a_i
            denom += 1.0
            weight += alpha_i

        if weight >= min_weight:
            out[i] = numer / denom
        else:
            out[i] = np.nan


@ndmoveexp.wrap(float_loops(lambda T, R: (T[:], R[:], R, R[:])))
def move_exp_nansum(
    a: FloatArrayT, alpha: FloatArray, min_weight: float, out: FloatArrayT
) -> None:
    N: int = len(a)

    numer = weight = 0.0
    zero_count = True

    for i in range(N):
        a_i = a[i]
        alpha_i = alpha[i]
        decay = 1.0 - alpha_i

        numer *= decay
        weight *= decay

        if not np.isnan(a_i):
            zero_count = False
            numer += a_i
            weight += alpha_i

        if weight >= min_weight and not zero_count:
            out[i] = numer
        else:
            out[i] = np.nan


@ndmoveexp.wrap(float_loops(lambda T, R: (T[:], R[:], R, R[:])))
def move_exp_nanvar(
    a: FloatArrayT, alpha: FloatArray, min_weight: float, out: FloatArrayT
) -> None:
    N: int = len(a)

    # mean: decayed mean of the sequence values.
    # sum_sq_dev: decayed sum of the squared deviations from `mean`.
    # sum_weight: decayed count of non-missing values observed so far in the sequence.
    # sum_weight_2: decayed sum of the (already-decayed) weights of non-missing values.
    #
    # We update the deviations directly (Welford's algorithm, with weights) rather than
    # subtracting the squared mean from the mean of the squares, since those are nearly
    # equal when the values are large relative to their spread.
    mean = sum_sq_dev = sum_weight = sum_weight_2 = weight = 0.0

    for i in range(N):
        a_i = out.dtype.type(a[i])
        alpha_i = alpha[i]
        decay = 1.0 - alpha_i

        # decay the values
        sum_sq_dev *= decay
        sum_weight *= decay
        # We decay this twice because we want the weight^2, so need to decay again
        # (We could explain this better; contributions welcome...)
        sum_weight_2 *= decay**2
        weight *= decay

        if not np.isnan(a_i):
            prior_weight = sum_weight
            sum_weight += 1.0
            sum_weight_2 += 1.0
            weight_reciprocal = 1.0 / sum_weight
            delta = a_i - mean
            mean += delta * weight_reciprocal
            sum_sq_dev += delta * (delta * (prior_weight * weight_reciprocal))
            weight += alpha_i

        var_biased = sum_sq_dev / sum_weight

        # - Ultimately we want `sum(weights_norm**2)`, where `weights_norm` is
        #   `weights / sum(weights)`:
        #
        #   sum(weights_norm**2)
        #   = sum(weights**2 / sum(weights)**2)
        #   = sum(weights**2) / sum(weights)**2
        #   = sum_weight_2 / sum_weight**2
        bias = 1 - sum_weight_2 / (sum_weight**2)

        # An infinite value has no defined deviation from the mean, so gives NaN.
        if weight >= min_weight and bias > 0 and np.isfinite(var_biased):
            out[i] = var_biased / bias
        else:
            out[i] = np.nan


@ndmoveexp.wrap(float_loops(lambda T, R: (T[:], R[:], R, R[:])))
def move_exp_nanstd(
    a: FloatArrayT, alpha: FloatArray, min_weight: float, out: FloatArrayT
) -> None:
    """
    Calculates the exponentially decayed standard deviation.

    Note that technically the unbiased weighted standard deviation is not exactly the
    same as the square root of the unbiased weighted variance, since the bias is
    concave. But it's close, and it's what pandas does.

    (If anyone knows the math well and wants to take a pass at improving it,
    contributions are welcome.)
    """
    # This is very similar to `move_exp_nanvar`, but square-roots in the final step. It
    # could be implemented as a wrapper around `move_exp_nanvar`, but it causes a couple
    # of small complications around warnings for `np.sqrt` on invalid values, and passing
    # the `axis` parameter, such that it was easier to just copy-pasta.

    N: int = len(a)

    # mean: decayed mean of the sequence values.
    # sum_sq_dev: decayed sum of the squared deviations from `mean`.
    # sum_weight: decayed count of non-missing values observed so far in the sequence.
    # sum_weight_2: decayed sum of the (already-decayed) weights of non-missing values.
    #
    # We update the deviations directly (Welford's algorithm, with weights) rather than
    # subtracting the squared mean from the mean of the squares, since those are nearly
    # equal when the values are large relative to their spread.
    mean = sum_sq_dev = sum_weight = sum_weight_2 = weight = 0.0

    for i in range(N):
        a_i = out.dtype.type(a[i])
        alpha_i = alpha[i]
        decay = 1.0 - alpha_i

        # decay the values
        sum_sq_dev *= decay
        sum_weight *= decay
        # We decay this twice because we want the weight^2, so need to decay again
        # (We could explain this better; contributions welcome...)
        sum_weight_2 *= decay**2
        weight *= decay

        if not np.isnan(a_i):
            prior_weight = sum_weight
            sum_weight += 1.0
            sum_weight_2 += 1.0
            weight_reciprocal = 1.0 / sum_weight
            delta = a_i - mean
            mean += delta * weight_reciprocal
            sum_sq_dev += delta * (delta * (prior_weight * weight_reciprocal))
            weight += alpha_i

        var_biased = sum_sq_dev / sum_weight

        # - Ultimately we want `sum(weights_norm**2)`, where `weights_norm` is
        #   `weights / sum(weights)`:
        #
        #   sum(weights_norm**2)
        #   = sum(weights**2 / sum(weights)**2)
        #   = sum(weights**2) / sum(weights)**2
        #   = sum_weight_2 / sum_weight**2
        bias = 1 - sum_weight_2 / (sum_weight**2)

        # An infinite value has no defined deviation from the mean, so gives NaN.
        if weight >= min_weight and bias > 0 and np.isfinite(var_biased):
            out[i] = np.sqrt(var_biased / bias)
        else:
            out[i] = np.nan


@ndmoveexp.wrap(float_loops(lambda T, R: (T[:], T[:], R[:], R, R[:])))
def move_exp_nancov(
    a1: FloatArrayT,
    a2: FloatArrayT,
    alpha: FloatArray,
    min_weight: float,
    out: FloatArrayT,
) -> None:
    N: int = len(a1)

    # mean1: decayed mean of the sequence values for a1.
    # mean2: decayed mean of the sequence values for a2.
    # sum_dev1_dev2: decayed sum of the product of the deviations from the means.
    # sum_weight: decayed count of non-missing values observed so far in the sequence.
    # sum_weight_2: decayed sum of the (already-decayed) weights of non-missing values.
    mean1 = mean2 = sum_dev1_dev2 = sum_weight = sum_weight_2 = weight = 0.0

    for i in range(N):
        a1_i = out.dtype.type(a1[i])
        a2_i = out.dtype.type(a2[i])
        alpha_i = alpha[i]
        decay = 1.0 - alpha_i

        # decay the values
        sum_dev1_dev2 *= decay
        sum_weight *= decay
        sum_weight_2 *= decay**2
        weight *= decay

        if not (np.isnan(a1_i) or np.isnan(a2_i)):
            prior_weight = sum_weight
            sum_weight += 1
            sum_weight_2 += 1
            weight += alpha_i
            # (explained in `move_exp_nanvar`)
            delta1 = a1_i - mean1
            delta2 = a2_i - mean2
            weight_reciprocal = 1.0 / sum_weight
            mean1 += delta1 * weight_reciprocal
            mean2 += delta2 * weight_reciprocal
            sum_dev1_dev2 += delta1 * (delta2 * (prior_weight * weight_reciprocal))

        cov_biased = sum_dev1_dev2 / sum_weight

        # Adjust for the bias. (explained in `move_exp_nanvar`)
        bias = 1 - sum_weight_2 / (sum_weight**2)

        if weight >= min_weight and bias > 0 and np.isfinite(cov_biased):
            out[i] = cov_biased / bias
        else:
            out[i] = np.nan


@ndmoveexp.wrap(float_loops(lambda T, R: (T[:], T[:], R[:], R, R[:])))
def move_exp_nancorr(
    a1: FloatArrayT,
    a2: FloatArrayT,
    alpha: FloatArray,
    min_weight: float,
    out: FloatArrayT,
) -> None:
    N: int = len(a1)

    mean1 = mean2 = sum_weight = sum_weight_2 = weight = 0.0
    sum_dev1_dev2 = sum_sq_dev1 = sum_sq_dev2 = 0.0

    for i in range(N):
        a1_i = out.dtype.type(a1[i])
        a2_i = out.dtype.type(a2[i])
        alpha_i = alpha[i]
        decay = 1.0 - alpha_i

        sum_dev1_dev2 *= decay
        sum_sq_dev1 *= decay
        sum_sq_dev2 *= decay
        sum_weight *= decay
        sum_weight_2 *= decay**2
        weight *= decay

        if not (np.isnan(a1_i) or np.isnan(a2_i)):
            prior_weight = sum_weight
            sum_weight += 1
            sum_weight_2 += 1
            weight += alpha_i
            # (explained in `move_exp_nanvar`)
            delta1 = a1_i - mean1
            delta2 = a2_i - mean2
            weight_reciprocal = 1.0 / sum_weight
            mean1 += delta1 * weight_reciprocal
            mean2 += delta2 * weight_reciprocal
            scale = prior_weight * weight_reciprocal
            sum_dev1_dev2 += delta1 * (delta2 * scale)
            sum_sq_dev1 += delta1 * (delta1 * scale)
            sum_sq_dev2 += delta2 * (delta2 * scale)

        # The bias cancels out, so we don't need to adjust for it

        # TODO: we don't need to compute this for the output, but if we don't, then we
        # get an error around numerical precision that causes us to produce values when
        # we shouldn't. Would be good to be able to remove it. (This is well-tested, so
        # if we can remove it while passing tests, then we can.)
        bias = 1 - sum_weight_2 / (sum_weight**2)

        if weight >= min_weight and bias > 0:
            denominator = np.sqrt(sum_sq_dev1 * sum_sq_dev2)
            # An overflow to infinity would otherwise give a correlation of zero.
            if 0 < denominator < np.inf:
                out[i] = sum_dev1_dev2 / denominator
            else:
                out[i] = np.nan
        else:
            out[i] = np.nan
