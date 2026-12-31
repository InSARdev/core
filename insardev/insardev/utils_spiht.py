# ----------------------------------------------------------------------------
# insardev
#
# This file is part of the InSARdev project: https://github.com/AlexeyPechnikov/InSARdev
#
# Copyright (c) 2026, Alexey Pechnikov
#
# See the LICENSE file in the insardev directory for license terms.
# Professional use requires an active per-seat subscription at: https://pechnikov.dev/membership
# ----------------------------------------------------------------------------
"""A series of dates in an exact number of bytes: SPIHT, the embedded wavelet coder (Said, Pearlman, IEEE Trans. Circuits Syst. Video Technol. 6(3), 1996; on one-dimensional series: Lu, Kim, Pearlman, IEEE Trans. Biomed. Eng. 47(7), 2000)."""
import numpy as np
import numba as _numba

# the first byte is the top bit plane plus this; 0 is a series of zeros, 128 (an impossible plane, 2^28) the first byte of a grid's nodata (BatchCore._nodata_of)
_PLANE = 100
_NODATA = 128


def spiht_size(n):
    """
    The bytes a series of n dates is coded in: a byte a date and 8 bytes. A long series spends on its movements what its flat dates leave, a short one has few of them and the 8 bytes are for it.

    Parameters
    ----------
    n : int
        Number of dates.

    Returns
    -------
    int
        Number of bytes, the same for every series.

    Examples
    --------
    >>> spiht_size(91), spiht_size(211)
    (99, 219)
    """
    return n + 8


@_numba.njit(nogil=True, cache=True)
def _haar(x):
    """The orthonormal Haar transform of x, continued by its last value to a power of two: the mean first, then the differences from the coarsest to the finest; the children of difference i are 2i and 2i + 1."""
    m = 2
    while m < len(x):
        m *= 2
    c, h = np.empty(m), np.empty(m)
    c[:len(x)] = x
    c[len(x):] = x[-1]
    r = np.sqrt(0.5)
    while m > 1:
        m //= 2
        for k in range(m):
            h[k], h[m + k] = (c[2 * k] + c[2 * k + 1]) * r, (c[2 * k] - c[2 * k + 1]) * r
        c[:2 * m] = h[:2 * m]
    return c


@_numba.njit(nogil=True, cache=True)
def _haar_inverse(c, x):
    """The first len(x) values of the series of the transform c (_haar()), into x; c is overwritten."""
    m, h, r = 1, np.empty(len(c)), np.sqrt(0.5)
    while m < len(c):
        for k in range(m):
            h[2 * k], h[2 * k + 1] = (c[k] + c[m + k]) * r, (c[k] - c[m + k]) * r
        c[:2 * m] = h[:2 * m]
        m *= 2
    x[:] = c[:len(x)]


@_numba.njit(nogil=True, cache=True)
def _bit(code, pos, value, write):
    """Bit pos of the code: `value`, written, or the one that is there."""
    if write:
        code[pos >> 3] |= np.uint8((128 >> (pos & 7)) * value)          # no branch: half of the bits are 1, in no order a processor could foresee
        return value
    return (code[pos >> 3] & (128 >> (pos & 7))) != 0


@_numba.njit(nogil=True, cache=True)
def _spiht(code, c, write):
    """The one walk of the coder and the decoder: `write` puts the transform c into the bytes `code`, else c is filled from them.

    Bit planes from the top one down. In each the differences not yet found (`single`) and the trees of differences below one (`tree`, `kind` 0 all of them, 1 without the children) are tested against 2^plane, a tree with one bit; the mean c[0] is one of the single ones, outside the trees;
    a found one brings its sign, and the ones found in the planes before one bit more of their size. The walk ends where the bytes do.
    """
    N, bits, pos = len(c), 8 * len(code), 8
    below, deeper = np.zeros(N), np.zeros(N)                    # the largest difference under i, and the largest without its children
    if write:
        code[:] = 0
        top = 0.0
        for i in range(N):
            top = max(top, abs(c[i]))
        if top < 1e-6:
            return
        plane = int(np.floor(np.log2(top)))
        code[0] = plane + _PLANE
        for i in range(N // 2 - 1, 0, -1):
            deeper[i] = max(below[2 * i], below[2 * i + 1])
            below[i] = max(abs(c[2 * i]), abs(c[2 * i + 1]), deeper[i])
    else:
        c[:] = 0.0
        if code[0] == 0 or code[0] == _NODATA:
            return
        plane = int(code[0]) - _PLANE
    size, sign = np.zeros(N), np.ones(N)
    single, found = np.zeros(N, np.int64), np.zeros(N, np.int64)
    tree, kind = np.zeros(2 * N, np.int64), np.zeros(2 * N, np.int64)
    single[0], single[1], tree[0] = 0, 1, 1
    n_single, n_found, n_tree, full = 2, 0, 1, False
    while not full and plane > -40:
        T, before, kept = 2.0 ** plane, n_found, 0
        for q in range(n_single):
            i = single[q]
            if pos + 2 > bits:
                full = True
                break
            hit = _bit(code, pos, abs(c[i]) >= T, write)
            pos += 1
            if hit:
                sign[i] = -1.0 if _bit(code, pos, c[i] < 0, write) else 1.0
                pos += 1
                size[i] = 1.5 * T
                found[n_found] = i
                n_found += 1
            else:
                single[kept] = i
                kept += 1
        if full:
            break
        n_single, q, kept = kept, 0, 0
        while q < n_tree:                                       # the trees split here go to the end of the list, in this plane still
            i, part = tree[q], kind[q]
            q += 1
            if pos + 5 > bits:
                full = True
                break
            hit = _bit(code, pos, (deeper[i] if part else below[i]) >= T, write)
            pos += 1
            if not hit:
                tree[kept], kind[kept] = i, part
                kept += 1
            elif part:
                for j in (2 * i, 2 * i + 1):
                    tree[n_tree], kind[n_tree] = j, 0
                    n_tree += 1
            else:
                for j in (2 * i, 2 * i + 1):
                    hit = _bit(code, pos, abs(c[j]) >= T, write)
                    pos += 1
                    if hit:
                        sign[j] = -1.0 if _bit(code, pos, c[j] < 0, write) else 1.0
                        pos += 1
                        size[j] = 1.5 * T
                        found[n_found] = j
                        n_found += 1
                    else:
                        single[n_single] = j
                        n_single += 1
                if 4 * i < N:
                    tree[n_tree], kind[n_tree] = i, 1
                    n_tree += 1
        if full:
            break
        n_tree = kept
        for q in range(before):
            if pos + 1 > bits:
                full = True
                break
            i = found[q]
            size[i] += 0.5 * T if _bit(code, pos, abs(c[i]) >= size[i], write) else -0.5 * T
            pos += 1
        plane -= 1
    if not write:
        c[:] = size * sign


@_numba.njit(nogil=True, cache=True)
def spiht_write(x, code):
    """
    A series into its bytes.

    Parameters
    ----------
    x : np.ndarray
        Float64 (n,), finite.
    code : np.ndarray
        Uint8 (size,), overwritten: any size of 2 bytes and more, spiht_size(n) for a model's `fit`. All 0 for a series of zeros.

    Examples
    --------
    >>> x, y, code = np.array([0.0] * 50 + [9.0] * 41), np.zeros(91), np.zeros(spiht_size(91), np.uint8)
    >>> spiht_write(x, code); spiht_read(code, y); bool(np.abs(y - x).max() < 1e-3)
    True
    """
    _spiht(code, _haar(x), True)


@_numba.njit(nogil=True, cache=True)
def spiht_read(code, x):
    """
    The series of its bytes.

    Parameters
    ----------
    code : np.ndarray
        Uint8 (size,), as spiht_write() left it; 0 for a series of zeros, and a grid's nodata reads as one.
    x : np.ndarray
        Float64 (n,), the number of dates that was written; overwritten.

    Examples
    --------
    >>> x = np.ones(3); spiht_read(np.zeros(2, np.uint8), x); x.tolist()
    [0.0, 0.0, 0.0]
    """
    m = 2
    while m < len(x):
        m *= 2
    c = np.empty(m)
    _spiht(code, c, False)
    _haar_inverse(c, x)


@_numba.njit(nogil=True, cache=True)
def _spiht_read_all(codes, out):
    x = np.empty(len(out))
    for k in range(len(codes)):
        spiht_read(codes[k], x)
        out[:, k] = x


def spiht_series(codes, n):
    """
    The series of many codes.

    Parameters
    ----------
    codes : np.ndarray
        Uint8 (pixels, size).
    n : int
        Number of dates.

    Returns
    -------
    np.ndarray
        Float64 (n, pixels).

    Examples
    --------
    >>> spiht_series(np.zeros((2, 99), np.uint8), 91).shape
    (91, 2)
    >>> spiht_series(np.frombuffer(bytes(99), np.uint8)[None], 91).shape
    (91, 1)
    """
    out = np.empty((n, len(codes)))
    _spiht_read_all(np.array(codes, np.uint8, order='C'), out)          # a copy: the bytes of a model may be read-only
    return out
