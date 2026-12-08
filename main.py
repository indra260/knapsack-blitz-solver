"""Exact 0/1 knapsack batch solver, tuned for least CPU time.

Reads the single batch file in /input and writes one answer per case to
the matching file in /output.  Each case is dispatched to the cheapest
exact method for its shape:

* every usable item fits  -> plain sums (C-level loops only)
* small capacity          -> DP over capacities, transitions done with
                             C-level map/max/add instead of Python loops
* small total value       -> DP over values, same trick; when there are
                             few distinct values a monotone-queue bounded
                             transition per value class replaces the
                             per-item passes
* few items, huge numbers -> meet in the middle with Pareto pruning

Only the standard library is used and there is no randomness, so repeated
runs write identical bytes.
"""

from os import listdir


_SWAR_CACHE = {}


def _swar_constants(width, field):
    """Broadcast constants for packing width+1 fields of `field` bits."""
    key = (width, field)
    consts = _SWAR_CACHE.get(key)
    if consts is None:
        full = (1 << ((width + 1) * field)) - 1
        field_mask = (1 << field) - 1
        repunit = full // field_mask
        guard = repunit << (field - 1)
        consts = (full, repunit, guard, field_mask)
        if len(_SWAR_CACHE) < 512:
            _SWAR_CACHE[key] = consts
    return consts


def _dp_capacity_swar(pairs, cap, total_value):
    """DP over capacities packed into one big integer.

    Field c holds the best value within capacity c.  Adding an item is
    a broadcast add, a shift by w fields, and a fieldwise maximum, all
    executed as C big-integer operations instead of a Python loop over
    capacities.  Fields are one bit wider than the total value needs,
    so the top bit of each field is a guard: no addition carries into
    the next field, and A - B + guard sets the guard bit exactly in
    the fields where A >= B, which expands to a selection mask.
    """
    field = total_value.bit_length() + 1
    full, repunit, guard, field_mask = _swar_constants(cap, field)
    shift_down = field - 1
    dp = 0
    for w, v in pairs:
        cand = ((dp + v * repunit) << (w * field)) & full
        diff = dp - cand + guard
        marks = diff & guard
        mask = (marks >> shift_down) * field_mask
        dp = cand ^ ((dp ^ cand) & mask)
    return (dp >> (cap * field)) & field_mask


def _dp_capacity(pairs, cap, total_value=0):
    """Max value with total weight <= cap; pairs are usable (w, v)."""
    # Grouping pays only when items vastly outnumber capacities: for a
    # weight w at most cap // w items can ever be taken, so keep just
    # that many of the most valuable ones.
    if len(pairs) > cap + cap:
        groups = {}
        for w, v in pairs:
            bucket = groups.get(w)
            if bucket is None:
                groups[w] = [v]
            else:
                bucket.append(v)
        pairs = []
        add = pairs.append
        for w, bucket in groups.items():
            keep = cap // w
            if len(bucket) > keep:
                bucket.sort(reverse=True)
                del bucket[keep:]
            for v in bucket:
                add((w, v))
    if cap >= 16 and total_value:
        return _dp_capacity_swar(pairs, cap, total_value)
    dp = [0] * (cap + 1)
    for w, v in pairs:
        # dp[w:] = max(dp[w:], dp[:cap+1-w] + v), all in C loops.
        dp[w:] = map(max, dp[w:], map(v.__add__, dp[:cap + 1 - w]))
    return dp[cap]


def _dp_value_swar(pairs, cap, total_value):
    """DP over values packed into one big integer, 64-bit fields.

    Field x stores C - (minimum weight achieving value x) with
    C = 2**62; unreachable values store C - (cap + 1).  Taking an item
    subtracts its weight from every field and shifts by v fields, and
    the fieldwise maximum keeps the lighter weight.  Capacities are at
    most 10**18, so no field ever borrows from its neighbour.  The
    answer is read off the highest guard bit among fields whose weight
    is within capacity.
    """
    full, repunit, guard, field_mask = _swar_constants(total_value, 64)
    base = 1 << 62
    dp = (base - cap - 1) * repunit + cap + 1
    for w, v in pairs:
        cand = ((dp - w * repunit) << (v << 6)) & full
        diff = dp - cand + guard
        marks = diff & guard
        mask = (marks >> 63) * field_mask
        dp = cand ^ ((dp ^ cand) & mask)
    marks = (dp - (base - cap) * repunit + guard) & guard
    return (marks.bit_length() - 64) // 64


def _dp_value(pairs, cap, total_value):
    """Max value whose minimum weight is <= cap."""
    # Few distinct values among many items: one bounded transition per
    # value class (taking t items of value v uses the t lightest), done
    # with a monotone queue over each residue class modulo v.
    if len(pairs) * total_value > 60000:
        groups = {}
        for w, v in pairs:
            bucket = groups.get(v)
            if bucket is None:
                groups[v] = [w]
            else:
                bucket.append(w)
        if len(groups) * 3 < len(pairs):
            return _dp_value_classes(groups, cap, total_value)
    if total_value >= 64 and cap <= 10**18:
        return _dp_value_swar(pairs, cap, total_value)
    inf = cap + 1
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    for w, v in pairs:
        dp[v:] = map(min, dp[v:], map(w.__add__, dp[:total_value + 1 - v]))
    # Largest value reachable within capacity.
    for value in range(total_value, -1, -1):
        if dp[value] <= cap:
            return value
    return 0


def _dp_value_classes(groups, cap, total_value):
    """DP over values with one bounded transition per value class.

    Taking t items of value v costs the sum of the t lightest weights in
    the class.  The transition for a class is a min-plus convolution with
    that prefix-sum sequence; because the prefix sums are convex (the
    weights are sorted), the argmin is monotone and a divide-and-conquer
    optimisation evaluates it in O(V log V) probes instead of O(count*V).
    """
    inf = cap + 1
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    for v, bucket in groups.items():
        bucket.sort()
        pref = [0]
        run = 0
        for w in bucket:
            run += w
            pref.append(run)
        count = len(bucket)
        old = dp
        dp = old[:]
        # For each residue r modulo v, positions r + k*v.  Divide and
        # conquer on k: writing the transition with the source index j
        # (take k-j items) makes the argmin j monotone in k, because
        # pref is convex; the number taken is not monotone, so j is
        # the variable to bound.
        for r in range(v):
            if r > total_value:
                break
            src = old[r::v]
            kmax = len(src) - 1
            res = src[:]
            stack = [(0, kmax, 0, kmax)]
            while stack:
                klo, khi, jlo, jhi = stack.pop()
                if klo > khi:
                    continue
                kmid = (klo + khi) >> 1
                j_start = jlo if jlo > kmid - count else kmid - count
                if j_start < 0:
                    j_start = 0
                j_end = jhi if jhi < kmid else kmid
                best_j = j_start
                best = src[j_start] + pref[kmid - j_start]
                for j in range(j_start + 1, j_end + 1):
                    cand = src[j] + pref[kmid - j]
                    if cand < best:
                        best = cand
                        best_j = j
                if best < res[kmid]:
                    res[kmid] = best
                stack.append((klo, kmid - 1, jlo, best_j))
                stack.append((kmid + 1, khi, best_j, jhi))
            dp[r::v] = res
    for value in range(total_value, -1, -1):
        if dp[value] <= cap:
            return value
    return 0


def _meet_in_middle(pairs, cap):
    """Exact solver for few items with huge weights and values."""
    half = len(pairs) // 2

    def frontier(items):
        weights = [0]
        values = [0]
        for w, v in items:
            weights += [x + w for x in weights]
            values += [x + v for x in values]
        points = sorted(zip(weights, values))
        fw = []
        fv = []
        best = -1
        for w, v in points:
            if w > cap:
                break
            if v > best:
                best = v
                fw.append(w)
                fv.append(v)
        return fw, fv

    from bisect import bisect_right

    fw, fv = frontier(pairs[half:])
    weights = [0]
    values = [0]
    for w, v in pairs[:half]:
        weights += [x + w for x in weights]
        values += [x + v for x in values]
    answer = 0
    for w, v in zip(weights, values):
        if w <= cap:
            cand = v + fv[bisect_right(fw, cap - w) - 1]
            if cand > answer:
                answer = cand
    return answer


def _branch_bound(pairs, cap, node_cap):
    """Branch and bound by value density; None if the node cap is hit.

    With dispersed densities the fractional-knapsack bound is strong
    and this finishes in a few dozen nodes; with near-equal densities
    it can explode, so the caller falls back to meet in the middle.
    The bound is computed in float but pruning keeps a margin far
    above the rounding error at these magnitudes (values <= 3e10),
    so no optimal branch is ever cut.
    """
    from bisect import bisect_right

    items = sorted(pairs, key=lambda p: p[1] / p[0], reverse=True)
    n = len(items)
    pref_w = [0]
    pref_v = [0]
    for w, v in items:
        pref_w.append(pref_w[-1] + w)
        pref_v.append(pref_v[-1] + v)
    room = cap
    best = 0
    for w, v in items:
        if w <= room:
            room -= w
            best += v
    nodes = 0
    stack = [(0, 0, 0)]
    while stack:
        i, used, val = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if val > best:
            best = val
        if i == n:
            continue
        room = cap - used
        k = bisect_right(pref_w, pref_w[i] + room, i, n + 1) - 1
        bound = val + (pref_v[k] - pref_v[i])
        if k < n:
            w_k, v_k = items[k]
            bound += v_k * (room - (pref_w[k] - pref_w[i])) / w_k
        if bound < best + 0.9999:
            continue
        w, v = items[i]
        stack.append((i + 1, used, val))
        if used + w <= cap:
            stack.append((i + 1, used + w, val + v))
    return best


def _few_items(pairs, cap):
    ratios = [v / w for w, v in pairs]
    if max(ratios) > 2 * min(ratios):
        answer = _branch_bound(pairs, cap, 6000)
        if answer is not None:
            return answer
    return _meet_in_middle(pairs, cap)


def _grouped_small_cap(weights, values, cap):
    """Many items, tiny capacity: keep only the best cap//w per weight."""
    buckets = [[] for _ in range(cap + 1)]
    for w, v in zip(weights, values):
        if w <= cap and v > 0:
            buckets[w].append(v)
    pairs = []
    add = pairs.append
    total_value = 0
    for w in range(1, cap + 1):
        bucket = buckets[w]
        if not bucket:
            continue
        keep = cap // w
        if len(bucket) > keep:
            bucket.sort(reverse=True)
            del bucket[keep:]
        for v in bucket:
            add((w, v))
            total_value += v
    if not pairs:
        return 0
    if cap >= 16:
        return _dp_capacity_swar(pairs, cap, total_value)
    return _dp_capacity(pairs, cap, total_value)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    cases = nums[0]
    pos = 1
    out = []
    append = out.append
    for _ in range(cases):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        if n == 0:
            append(0)
            continue
        end = pos + n + n
        weights = nums[pos:end:2]
        values = nums[pos + 1:end:2]
        pos = end
        # Weights are positive, so if everything fits together each item
        # fits on its own too; values are non-negative.
        if sum(weights) <= cap:
            append(sum(values))
            continue
        if cap <= 128 and n > cap + cap:
            append(_grouped_small_cap(weights, values, cap))
            continue
        if 16 <= cap <= 1024 and n <= 128:
            pairs = [(w, v) for w, v in zip(weights, values)
                     if w <= cap and v > 0]
            if pairs:
                append(_dp_capacity_swar(
                    pairs, cap, sum(v for w, v in pairs)))
            else:
                append(0)
            continue
        pairs = [(w, v) for w, v in zip(weights, values)
                 if w <= cap and v > 0]
        if not pairs:
            append(0)
            continue
        usable_w, usable_v = zip(*pairs)
        if sum(usable_w) <= cap:
            append(sum(usable_v))
            continue
        count = len(pairs)
        total_value = sum(usable_v)
        cap_cost = count * cap
        val_cost = count * total_value
        if count <= 30 and cap_cost > 40000 and val_cost > 40000:
            append(_few_items(pairs, cap))
        elif cap_cost <= val_cost:
            append(_dp_capacity(pairs, cap, total_value))
        else:
            append(_dp_value(pairs, cap, total_value))
    return "\n".join(map(str, out)) + "\n"


def main():
    name = listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        data = handle.read()
    with open("/output/" + name[:-2] + "out", "w") as handle:
        handle.write(solve(data))


if __name__ == "__main__":
    main()
