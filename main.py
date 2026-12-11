"""Exact 0/1 knapsack batch solver, tuned for least CPU time.

Reads the single batch file in /input and writes one answer per case to
the matching file in /output.  Each case is dispatched to the cheapest
exact method for its shape:

* every usable item fits  -> plain sums (C-level loops only)
* small capacity          -> DP over capacities packed into one big
                             integer (SWAR fields with a guard bit), so
                             each item transition is a broadcast add, a
                             shift and a fieldwise maximum in C
                             big-integer code instead of a Python loop
                             over capacities; many items at a tiny
                             capacity are first grouped by weight,
                             keeping only the best few per weight
* small total value       -> the same packing over values in 64-bit
                             complement fields, or one bounded
                             transition per value class evaluated with
                             a divide-and-conquer optimisation when
                             there are few distinct values
* few items, huge numbers -> branch and bound by value density with a
                             fractional bound whenever densities are
                             dispersed at all, falling back to meet in
                             the middle with Pareto pruning when they
                             are near-equal or the node budget runs out

Two bounds keep the packed DPs narrow: the fractional-knapsack bound
caps the value any DP field can hold (so capacity fields need fewer
bits than the total value suggests) and caps the value axis itself
(so value fields beyond any reachable optimum are never built).

Only the standard library is used and there is no randomness, so
repeated runs write identical bytes.
"""

from os import listdir

try:
    from _bisect import bisect_right
except ImportError:  # pragma: no cover - CPython always ships _bisect
    from bisect import bisect_right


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
        consts = (repunit, guard, field_mask)
        if len(_SWAR_CACHE) < 512:
            _SWAR_CACHE[key] = consts
    return consts


def _frac_bound(pairs, cap):
    """Fractional-knapsack upper bound on the optimum value."""
    items = sorted(pairs, key=lambda p: p[1] / p[0], reverse=True)
    room = cap
    bound = 0.0
    for w, v in items:
        if w <= room:
            room -= w
            bound += v
        else:
            bound += v * room / w
            break
    return bound


def _dp_capacity_swar(pairs, cap, total_value, use_bound=False):
    """DP over capacities packed into one big integer.

    Field i holds the best value within capacity cap - i (reversed, so
    taking an item is a right shift and fields that fall off the low
    end need no masking).  Adding an item is a broadcast add, a shift
    by w fields, and a fieldwise maximum, all executed as C
    big-integer operations instead of a Python loop over capacities.
    Fields are one bit wider than any value they can hold, so the top
    bit of each field is a guard: no addition carries into the next
    field, and A - B + guard sets the guard bit exactly in the fields
    where A >= B; subtracting the guard bits shifted down expands
    them to a selection mask covering every bit a value can use.

    With use_bound, the field width follows the fractional bound
    plus the largest single value (the most a broadcast add can
    produce) instead of the total value, which is often far wider
    than any feasible answer.
    """
    field = total_value.bit_length() + 1
    if use_bound and len(pairs) >= 32:
        limit = int(_frac_bound(pairs, cap)) + 2 + max(v for w, v in pairs)
        bound_field = limit.bit_length() + 1
        if bound_field < field:
            field = bound_field
    repunit, guard, field_mask = _swar_constants(cap, field)
    shift_down = field - 1
    dp = 0
    for w, v in pairs:
        cand = (dp + v * repunit) >> (w * field)
        marks = (dp - cand + guard) & guard
        dp = cand ^ ((dp ^ cand) & (marks - (marks >> shift_down)))
    return dp & field_mask


def _keep_best(bucket, keep):
    """The `keep` largest values of bucket, cheapest way for its size."""
    if len(bucket) <= keep:
        return bucket
    if keep == 1:
        return [max(bucket)]
    if keep * 6 < len(bucket):
        out = []
        for _ in range(keep):
            top = max(bucket)
            out.append(top)
            bucket.remove(top)
        return out
    bucket.sort(reverse=True)
    del bucket[keep:]
    return bucket


def _dp_capacity(pairs, cap, total_value=0):
    """Best value within cap, for usable (weight, value) pairs."""
    # When items vastly outnumber capacities, grouping by weight
    # pays: at most cap // w items of weight w can ever be taken,
    # so only that many of the most valuable ones survive.
    if len(pairs) > 2 * cap:
        by_weight = {}
        for w, v in pairs:
            by_weight.setdefault(w, []).append(v)
        pairs = []
        total_value = 0
        for w, bucket in by_weight.items():
            for v in _keep_best(bucket, cap // w):
                pairs.append((w, v))
                total_value += v
    if cap >= 16 and total_value:
        return _dp_capacity_swar(pairs, cap, total_value, use_bound=True)
    table = [0] * (cap + 1)
    for w, v in pairs:
        # Elementwise max of the table with itself shifted by w and
        # raised by v; map keeps both passes in C.
        table[w:] = map(max, table[w:], map(v.__add__, table[:cap + 1 - w]))
    return table[cap]


def _dp_value_swar(pairs, cap, total_value):
    """DP over values packed into one big integer, 64-bit fields.

    Field i stores C - (minimum weight achieving value total - i)
    with C = 2**62; unreachable values store C - (cap + 1).  Taking
    an item subtracts its weight from every field and shifts right
    by v fields, and the fieldwise maximum keeps the lighter weight.
    Capacities are at most 10**18, so no field ever borrows from its
    neighbour.  The answer is the highest value (lowest field index)
    whose guard bit marks a weight within capacity.
    """
    repunit, guard, field_mask = _swar_constants(total_value, 64)
    base = 1 << 62
    dp = (base - cap - 1) * repunit + ((cap + 1) << (total_value << 6))
    for w, v in pairs:
        cand = (dp - w * repunit) >> (v << 6)
        marks = (dp - cand + guard) & guard
        dp = cand ^ ((dp ^ cand) & (marks - (marks >> 63)))
    marks = (dp - (base - cap) * repunit + guard) & guard
    index = ((marks & -marks).bit_length() - 64) // 64
    return total_value - index


def _dp_value(pairs, cap, total_value):
    """Max value whose minimum weight is <= cap."""
    # No feasible subset beats the fractional bound, so value states
    # above it never need building; that often halves the axis.
    if len(pairs) >= 32:
        bound = int(_frac_bound(pairs, cap)) + 1
        if bound < total_value:
            total_value = bound
    # Few distinct values among many items: one bounded transition per
    # value class (taking t items of value v uses the t lightest),
    # done with a divide-and-conquer optimisation over residues.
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
    lightest = [cap + 1] * (total_value + 1)
    lightest[0] = 0
    for w, v in pairs:
        lightest[v:] = map(min, lightest[v:],
                           map(w.__add__, lightest[:total_value + 1 - v]))
    # Scan down from the top for the richest reachable value.
    for value in range(total_value, -1, -1):
        if lightest[value] <= cap:
            return value
    return 0


def _dp_value_classes(groups, cap, total_value):
    """Bounded transition per value class, divide and conquer.

    Within one class every item is worth the same, so taking t of
    them is cheapest with the t lightest weights; their prefix sums
    are convex, which makes the best split point monotone in the
    target.  Splitting each residue chain at its midpoint and
    bounding the search by the neighbours' optima therefore costs
    O(V log V) probes per class rather than O(count * V).
    """
    unreachable = cap + 1
    best_weight = [unreachable] * (total_value + 1)
    best_weight[0] = 0
    for step, weights in groups.items():
        weights.sort()
        prefix = [0]
        running = 0
        for weight in weights:
            running += weight
            prefix.append(running)
        available = len(weights)
        previous = best_weight
        best_weight = previous[:]
        # Positions r, r+step, r+2*step, ... form one chain.  On a
        # chain, reaching slot k from slot j means taking k-j items
        # of this class; convexity makes the optimal j monotone in
        # k, so j (not the count taken) is what the recursion bounds.
        for residue in range(step):
            if residue > total_value:
                break
            chain = previous[residue::step]
            last = len(chain) - 1
            updated = chain[:]
            work = [(0, last, 0, last)]
            while work:
                k_lo, k_hi, j_lo, j_hi = work.pop()
                if k_lo > k_hi:
                    continue
                k_mid = (k_lo + k_hi) >> 1
                first = j_lo if j_lo > k_mid - available \
                    else k_mid - available
                if first < 0:
                    first = 0
                final = j_hi if j_hi < k_mid else k_mid
                chosen = first
                cheapest = chain[first] + prefix[k_mid - first]
                for j in range(first + 1, final + 1):
                    option = chain[j] + prefix[k_mid - j]
                    if option < cheapest:
                        cheapest = option
                        chosen = j
                if cheapest < updated[k_mid]:
                    updated[k_mid] = cheapest
                work.append((k_lo, k_mid - 1, j_lo, chosen))
                work.append((k_mid + 1, k_hi, chosen, j_hi))
            best_weight[residue::step] = updated
    for value in range(total_value, -1, -1):
        if best_weight[value] <= cap:
            return value
    return 0


def _meet_in_middle(pairs, cap):
    """Exact solver for few items with huge weights and values.

    Each half's subsets are packed into single integers
    (weight << 36 | value; a half holds at most 15 items worth at
    most 10**9 each, so the value part never carries into the
    weight), sorted, and pruned to their Pareto frontier.  The
    answer pairs every frontier point of one half with the best
    fitting point of the other by binary search.
    """
    half = len(pairs) // 2

    def frontier(items):
        packed = [0]
        for w, v in items:
            delta = (w << 36) | v
            packed += [x + delta for x in packed]
        packed.sort()
        fw = []
        fv = []
        add_w = fw.append
        add_v = fv.append
        best = -1
        for x in packed:
            w = x >> 36
            if w > cap:
                break
            v = x & 0xFFFFFFFFF
            if v > best:
                best = v
                add_w(w)
                add_v(v)
        return fw, fv

    fw, fv = frontier(pairs[half:])
    gw, gv = frontier(pairs[:half])
    if len(gw) > len(fw):
        fw, fv, gw, gv = gw, gv, fw, fv
    answer = 0
    for w, v in zip(gw, gv):
        cand = v + fv[bisect_right(fw, cap - w) - 1]
        if cand > answer:
            answer = cand
    return answer


def _branch_bound(pairs, cap, node_cap):
    """Branch and bound by value density; None if the node cap is hit.

    With dispersed densities the fractional-knapsack bound is strong
    and this finishes in a few dozen nodes; even the near-equal
    densities of a value-proportional case usually finish in tens of
    thousands, far cheaper than meet in the middle.  Exactly equal
    densities can explode, so the caller only tries this when some
    dispersion exists and caps the nodes at the meet-in-the-middle
    subset count, bounding the wasted work when it falls back.
    The bound is computed in float but pruning keeps a margin far
    above the rounding error at these magnitudes (values <= 3e10),
    so no optimal branch is ever cut.
    """
    items = sorted(pairs, key=lambda p: p[1] / p[0], reverse=True)
    n = len(items)
    ws = [w for w, v in items]
    vs = [v for w, v in items]
    pref_w = [0]
    pref_v = [0]
    for w, v in items:
        pref_w.append(pref_w[-1] + w)
        pref_v.append(pref_v[-1] + v)
    room = cap
    best = 0
    for i in range(n):
        if ws[i] <= room:
            room -= ws[i]
            best += vs[i]
    nodes = 0
    stack = [(0, 0, 0)]
    push = stack.append
    pop = stack.pop
    while stack:
        i, used, val = pop()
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
            bound += vs[k] * (room - (pref_w[k] - pref_w[i])) / ws[k]
        if bound < best + 0.9999:
            continue
        push((i + 1, used, val))
        if used + ws[i] <= cap:
            push((i + 1, used + ws[i], val + vs[i]))
    return best


def _few_items(pairs, cap):
    ratios = [v / w for w, v in pairs]
    if max(ratios) > 1.001 * min(ratios):
        answer = _branch_bound(pairs, cap, 1 << (len(pairs) // 2))
        if answer is not None:
            return answer
    return _meet_in_middle(pairs, cap)


def _grouped_small_cap(weights, values, cap):
    """Many items, tiny capacity: prune per weight, then packed DP."""
    per_weight = [[] for _ in range(cap + 1)]
    for w, v in zip(weights, values):
        if w <= cap and v > 0:
            per_weight[w].append(v)
    survivors = []
    total_value = 0
    for w in range(1, cap + 1):
        if per_weight[w]:
            for v in _keep_best(per_weight[w], cap // w):
                survivors.append((w, v))
                total_value += v
    if not survivors:
        return 0
    if cap >= 16:
        return _dp_capacity_swar(survivors, cap, total_value)
    return _dp_capacity(survivors, cap, total_value)


def solve(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return ""
    answers = []
    emit = answers.append
    at = 1
    for _ in range(numbers[0]):
        n = numbers[at]
        cap = numbers[at + 1]
        at += 2
        stop = at + 2 * n
        if n == 0 or cap == 0:
            emit(0)
            at = stop
            continue
        # No weight exceeds 10**12, so once the capacity reaches
        # n times that, everything fits sight unseen and only the
        # value column needs summing.
        if cap >= n * 10**12:
            emit(sum(numbers[at + 1:stop:2]))
            at = stop
            continue
        ws = numbers[at:stop:2]
        vs = numbers[at + 1:stop:2]
        at = stop
        # Positive weights: if the whole set fits, so does each
        # item alone, and non-negative values make taking all best.
        if sum(ws) <= cap:
            emit(sum(vs))
            continue
        if cap <= 128 and n > 2 * cap:
            emit(_grouped_small_cap(ws, vs, cap))
            continue
        usable = [(w, v) for w, v in zip(ws, vs) if w <= cap and v > 0]
        if 16 <= cap <= 1024 and n <= 128:
            emit(_dp_capacity_swar(usable, cap, sum(vs),
                                   use_bound=True) if usable else 0)
            continue
        if not usable:
            emit(0)
            continue
        usable_ws, usable_vs = zip(*usable)
        if sum(usable_ws) <= cap:
            emit(sum(usable_vs))
            continue
        count = len(usable)
        total_value = sum(usable_vs)
        if count <= 30 and count * cap > 40000 \
                and count * total_value > 40000:
            emit(_few_items(usable, cap))
        elif cap <= total_value:
            emit(_dp_capacity(usable, cap, total_value))
        else:
            emit(_dp_value(usable, cap, total_value))
    return "\n".join(map(str, answers)) + "\n"


def main():
    filename = listdir("/input")[0]
    with open("/input/" + filename, "rb") as source:
        payload = source.read()
    with open("/output/" + filename[:-2] + "out", "w") as sink:
        sink.write(solve(payload))


if __name__ == "__main__":
    main()
