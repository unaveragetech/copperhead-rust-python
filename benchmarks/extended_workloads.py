"""Extended benchmark workloads: one scalar size argument each, so the
same algorithm can run in CPython, Copperhead plain/forward, and
hand-written Rust (benchmarks/handwritten/handwritten.rs) with no
argument-marshalling differences.  Categories: branchy, string, dict,
nested loops, recursion, sorting/searching, matrix, parsing, plus
optimizer-friendly list/series cases.
"""


def branch_classifier(n):
    total = 0
    state = 12345
    for i in range(n):
        state = (1103515245 * state + 12345) % 2147483648
        x = state % 1000
        if x < 250:
            total += x
        elif x < 500:
            total += x * 2
        elif x < 750:
            total -= x // 3
        else:
            total += (x % 97) * 5
        if i % 1000 == 999:
            total %= 1000000007
    return total


def string_checksum(n):
    s = "the quick brown fox jumps over the lazy dog 0123456789; "
    total = 0
    for i in range(n):
        c = s[i % len(s)]
        if c == "a" or c == "e" or c == "i" or c == "o" or c == "u":
            total += 10
        elif c >= "0" and c <= "9":
            total += ord(c) - 48
        elif c == " ":
            total += 1
        else:
            total += ord(c) % 7
    return total


def dict_counter(n):
    counts: dict[int, int] = {}
    for i in range(n):
        key = (i * 37) % 997
        if key in counts:
            counts[key] += 1
        else:
            counts[key] = 1
    total = 0
    for key in counts:
        total += key * counts[key]
    return total


def nested_stencil(n):
    # n x n grid, one 5-point stencil pass, checksum of the result.
    grid = [0.0] * (n * n)
    for i in range(n):
        for j in range(n):
            grid[i * n + j] = ((i * 31 + j * 17) % 89) / 89.0
    total = 0.0
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            idx = i * n + j
            total += (grid[idx - n] + grid[idx + n] + grid[idx - 1]
                      + grid[idx + 1] + 4.0 * grid[idx]) / 8.0
    return total


def tree_walk(n, seed):
    if n == 0:
        return seed % 97
    left = tree_walk(n - 1, (seed * 2 + 1) % 1000003)
    right = tree_walk(n - 1, (seed * 2 + 2) % 1000003)
    return left + right + n


def tree_recursion(n):
    # Branching recursion over a deterministic binary tree of depth n.
    # The seed varies per node so neither rustc nor the optimizer can
    # replace the traversal with a closed form.
    return tree_walk(n, 1)


def insertion_sort_search(n):
    xs = [0] * n
    state = 987654321
    for i in range(n):
        state = (1103515245 * state + 12345) % 2147483648
        xs[i] = state % 100000
    for i in range(1, n):
        key = xs[i]
        j = i - 1
        while j >= 0 and xs[j] > key:
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key
    total = 0
    for probe in range(100):
        target = (probe * 997) % 100000
        lo = 0
        hi = n - 1
        found = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if xs[mid] == target:
                found = mid
                break
            elif xs[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
        total += found + xs[probe % n]
    return total


def matrix_stats(n):
    a = [0.0] * (n * n)
    for i in range(n):
        for j in range(n):
            a[i * n + j] = ((i * 17 + j * 29) % 83) / 83.0
    total = 0.0
    for i in range(n):
        row_sum = 0.0
        col_sum = 0.0
        for j in range(n):
            row_sum += a[i * n + j]
            col_sum += a[j * n + i]
        total += row_sum * col_sum
    return total


def parse_ints(n):
    # Parsing-ish: scan a generated "12,345,-6,..." style buffer
    # (built deterministically) and sum the integers.
    s = ""
    for i in range(200):
        s += str((i * 37) % 1000 - 500) + ","
    total = 0
    for _rep in range(n):
        value = 0
        sign = 1
        in_number = False
        for i in range(len(s)):
            c = s[i]
            if c == "-":
                sign = -1
            elif c >= "0" and c <= "9":
                value = value * 10 + (ord(c) - 48)
                in_number = True
            elif c == "," and in_number:
                total += sign * value
                value = 0
                sign = 1
                in_number = False
    return total


def dot_generated(n):
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = (i % 97) / 97.0
        b[i] = (i % 89) / 89.0
    total = 0.0
    for i in range(n):
        total += a[i] * b[i]
    return total


def series_sum(n):
    total = 0
    for i in range(1, n + 1):
        total += i
    return total


# (key, category, label, function, args, hw symbol, result kind)
EXTENDED_CASES = [
    ("branch_classifier", "branchy", "Branch classifier (2M)",
     branch_classifier, (2000000,), "hw_branch_classifier", "int"),
    ("string_checksum", "string", "String checksum (2M chars)",
     string_checksum, (2000000,), "hw_string_checksum", "int"),
    ("dict_counter", "dict", "Dict counter (500k inserts)",
     dict_counter, (500000,), "hw_dict_counter", "int"),
    ("nested_stencil", "nested loops", "Nested stencil 220x220",
     nested_stencil, (220,), "hw_nested_stencil", "float"),
    ("tree_recursion", "recursion", "Tree recursion depth 22",
     tree_recursion, (22,), "hw_tree_recursion", "int"),
    ("insertion_sort_search", "sorting/searching",
     "Insertion sort + binary search (n=4000)",
     insertion_sort_search, (4000,), "hw_insertion_sort_search", "int"),
    ("matrix_stats", "matrix", "Matrix row/col stats 260x260",
     matrix_stats, (260,), "hw_matrix_stats", "float"),
    ("parse_ints", "parsing", "Parse ints (3000 passes)",
     parse_ints, (3000,), "hw_parse_ints", "int"),
    ("dot_generated", "optimizer/list", "Dot product generated (200k)",
     dot_generated, (200000,), "hw_dot_generated", "float"),
    ("series_sum", "optimizer/algorithm", "Series sum to 10M",
     series_sum, (10000000,), "hw_series_sum", "int"),
]
