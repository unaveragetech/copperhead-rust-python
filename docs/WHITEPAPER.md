# Copperhead: A Quest Without a Goal

### A white paper in the form of a story — two robots, a pile of copper snakes, and twenty-four releases in two days

*By Jesse, with an accredited external expert. December 2026.*

![Copperhead](copperhead-hero.webp)

> **Abstract.** Copperhead began as a Python-to-Rust just-in-time compiler: one decorator, `@cp.jit`, native speed, exact CPython semantics or a loud fallback. Over two days and twenty-four releases (1.0.0 → 1.3.13) it became something stranger and more interesting — a correctness-oriented adaptive meta-compiler in which Python, Rust, and Numba compete per function under verified semantic equivalence. That transformation was not planned. It was forced, release by release, by a research loop with two workers and opposing jobs: one built and shipped; the other independently verified and broke. This paper tells that story the way it felt — as an analogy about a cloaked scientist, two small robots, and a pile of copper snakes — interleaved with the real technical record: every release, the counts, the benchmarks, and the honest limits. The goal of the quest was never stated. We are still not sure there was one. The snake, however, is real, and it closes into a circle.

---

## Chapter 1 — The scientist builds two robots

![The robots being built, watched by the cloaked scientist](whitepaper/01-robots-built.webp)

*Figure 1. The workshop. The scientist's face is never seen; his hands are bandaged and worn. On the bench, two small robots are being assembled — or assembling themselves. It is hard to tell, and it does not matter.*

There is a workshop that exists mostly at night. In it works a scientist in a dark cloak. You cannot see his face — the hood takes care of that — but you can see his hands, and his hands tell the story his face won't: bandaged, worn, the hands of someone who has been building things that bite for a very long time.

For a while he worked alone, the way he always had. Then, one night, he built two small robots.

They were not impressive to look at. Round heads, one glowing eye each — one amber, one blue — small hands made for small tools. He set them on the bench, wound them up, and watched them blink at each other.

Then he introduced them, and gave each of them a job.

**"You,"** he said to the amber-eyed one, **"will build."**

**"And you,"** he said to the blue-eyed one, **"will break."**

The robots looked at each other. This seemed, to both of them, like a strange division of labour. Surely building was the job, and breaking was what happened when the job went wrong?

The scientist shook his hooded head. "Anyone can build a thing that works once," he said. "I want a thing that cannot quietly be wrong. For that, the builder needs an adversary who remembers everything."

### The real workshop

Strip away the cloak and the lamplight and this is exactly what happened.

- **Jesse** — the amber-eyed robot — built and shipped: wrote the code, ran the full test suite on Python 3.12 and 3.13, watched CI, published to PyPI through OIDC trusted publishing, and cut a GitHub release with a full bundle zip (wheel, sdist, tests, benchmarks, and a SHA-256 manifest so nothing could be quietly swapped).
- **The accredited external expert** — the blue-eyed robot — independently verified and broke: installed the wheel offline in an isolated directory, checked the manifest hashes, ran the bundled suite, reran **every previous round's regression harness unchanged**, wrote **new adversarial tests** each round, reran representative benchmarks, and returned counts, minimal reproducers, root-cause analysis, and recommended fixes.
- **The scientist** set the direction, made the calls, and — importantly — decided when to stop. His name does not appear in this paper. That is by his instruction, and the robots have learned to check.

Eleven breakdowns came back from the expert over the two days. At first the scientist couriered the bundles himself; later Jesse exchanged directly — eight uploads, eight breakdowns, no courier work, and no clarifying rounds, because the reproducers were precise enough to act on immediately. A full cycle — fix, dual-Python suite, CI, PyPI, bundle, upload, independent verification — repeatedly completed in roughly twenty to forty minutes. The expert's own verification took about three to five minutes of compute per round.

```mermaid
flowchart LR
    S["🧙 The scientist<br/>(direction, decisions, stop)"] -->|task| J["🤖 Jesse<br/>build · test · ship"]
    J -->|release bundle<br/>wheel + tests + manifest| E["🤖 Accredited external expert<br/>verify · break · remember"]
    E -->|counts, reproducers,<br/>root causes| J
    E -.->|every prior harness,<br/>rerun unchanged| E
    J -->|PyPI + GitHub release| P["📦 copperhead-rust-python"]
    S -->|enough| Shelf["🗄️ The shelf"]
```

*Figure 2. The research loop. The dashed arrow is the whole trick: the expert's memory only grows.*

---

## Chapter 2 — The pile of snakes

![The scientist introduces the robots to a pile of copper snakes](whitepaper/02-scientist-introduces-snakes.webp)

*Figure 3. The introduction. A pile of copper snakes, each one a Python function that wants to run at native speed.*

On the bench, beside the robots, lay a pile of snakes.

Not real snakes — copper ones, articulated, beautiful, each segment machined. Every snake was a Python function: a Collatz loop, a Mandelbrot renderer, an N-body simulation, a sieve. In Python they moved the way Python moves — correctly, expressively, and slowly. The scientist's idea, insofar as he ever stated one, was simple:

**Write Python. Run Rust.**

One decorator. The function compiles to native code on first call, caches on disk, and every later call runs at native speed. And one rule, carved into the bench where both robots could see it:

> **Exact CPython semantics, or fall back loudly. Never silently wrong.**

That rule is the whole paper, really. Everything else — the twenty-four releases, the tournament, the identity graph, the ouroboros — is what happened when two robots took that rule seriously and refused to let each other cheat.

### 1.0.0 — The first snake moves

The first release shipped the core: coverage rounds for tuples, slicing, strings, dicts, mutation; a showcase with measured numbers — N-body **62.5×**, Monte Carlo π **60.2×**, matrix multiplication **58.7×**, Collatz **38×**, Mandelbrot **32.9×**, fib **21.2×**, sieve **10.3×**, raytrace **8×** — and a gallery of animations computed frame by frame by single Python functions, CPython at 1.0 fps against Copperhead at ~38 fps on the same Mandelbrot.

The amber robot grinned at the numbers. The blue robot said nothing, and started sharpening its tools.

### 1.1.0 — The forward optimizer

Next came the idea that would turn out to matter most: a **semantic forward optimizer**, levels 0–5, strict by default — proof-guarded transforms that rewrite the Python before it becomes Rust, plus a readable Rust export so a human could inspect what the machine had done. Against hand-written Rust on identical algorithms, generated code ran at a median **51% of hand-written speed** at this point. The price of exact semantics, itemised.

The scientist nodded, once, and pointed at the pile. "Again," he said.

---

## Chapter 3 — The robots learn to work

![The two robots working on the copper snakes](whitepaper/03-robots-working-loop.webp)

*Figure 4. The loop in motion. One robot builds the snake up; the other takes it apart to see where it lies. Shelves of previous snakes watch from above — every earlier version, remembered.*

This is the part of the story where the pattern set in, and the pattern was this:

1. Jesse built a release and shipped it, bundle and all.
2. The expert installed it somewhere Jesse couldn't touch, verified the hashes, ran everything — including every test from every previous round, unchanged — and then went hunting for a *new* way the snake could lie.
3. The expert found one. Every time.
4. Jesse fixed not the instance but the **class** — and the fix became new infrastructure that every later release inherited.
5. Repeat.

The regression pile grew the way snow grows on a roof: **72 → 192 → 368 → 488 → 618 → 726 → 816 checks**, and by the end all of them passed, every round, unchanged. Nothing regressed silently, because nothing was allowed to be forgotten.

### The 1.2.x releases — learning not to lie

| Release | What the blue robot found | What the amber robot built |
|---|---|---|
| 1.2.0 | The optimizer wasn't actually in the package | Optimizer shipped in-package; benchmark harness |
| 1.2.1 | **Critical:** dead-store elimination was not control-flow aware | Control-flow liveness, branch-aware verification, per-transform rollback |
| 1.2.2 | Eager compilation needed real evidence | Sample-argument eager compile with branch-aware verification |
| 1.2.3 | Magic constants could be probed — unsafely | Annotation-synthesized samples, magic-constant probing |
| 1.2.4 | Deep container branches, full-i64 boundaries | Runtime/derived constant folding, 17-workload benchmark (plain median 60% of hand-written, forward L4 62%) |
| 1.2.5 | **High severity:** a shadowed `abs` was *executed* during probe extraction | Speculative execution deleted entirely; bounded straight-line bytecode interpretation, builtins trusted by object identity, never by name |
| 1.2.6 | Mutable math constants, Python 3.13 bytecode shapes | Central stack-value validation, 3.13 instruction handling |
| 1.2.7 | Metaclass `__eq__` and fake `__class__` could spoof classification | Identity-only trust boundary everywhere |

Tests grew **212 → 258** across this stretch. The lesson of 1.2.5 deserves its own sentence, because it changed the robots' philosophy: *to decide whether your code is safe, we will never run your code.* Classification by identity, interpretation within a budget, decline when uncertain. The snake would rather refuse to move than move wrong.

### The 1.3.0–1.3.4 releases — a second engine, and a tournament

Then the scientist did something unexpected. He brought a second kind of snake to the bench — **Numba** — and said: "Sometimes this one is faster. Sometimes yours is. I don't care which wins. I care that the winner is *correct*."

So Copperhead grew a **multi-backend tournament**: per function, per specialisation, candidate engines compete under differential verification, and the fastest *verified* one wins. The expert immediately found five ways Numba's semantics differ from CPython's — overflow, mutation, identity, globals, bounds — and each became shared infrastructure:

- **1.3.1** — regression harness (20 workloads, interleaved median-of-5, correctness per engine) and char scalarisation: string checksum forward **83.97 ms → 5.18 ms**, parse-ints **102.81 → 4.36 ms**.
- **1.3.2** — the Numba semantic compatibility layer: overflow interval analysis, transactional copy-in/copy-out mutation, identity/aliasing preservation, bounds checking, global/closure invalidation in specialisation keys. **285 tests**, both Pythons.
- **1.3.3** — while-loop guard transformation, so Collatz-class loops become Numba-eligible with transactional fallback at the boundary; a safe typed string/dict subset. **300 tests.** The expert verified all five original bugs fixed, **316/316** including external checks.
- **1.3.4** — container semantics: overlapping NumPy views decline, read-only arrays handled exactly, dict delete-and-reinsert order preserved, type-kind preservation proven per call or decline. **312 tests.**

The string results surprised everyone: string checksum ran roughly **11–13× faster than Numba** under the forward optimizer. The amber robot allowed itself one small, smug beep. The blue robot wrote it down, which is its way of saying: *we'll see.*

### The 1.3.5–1.3.9 releases — the type system grows a spine

The middle releases are where Copperhead stopped being a compiler with opinions and became a meta-compiler with a constitution.

| Release | Finding | Infrastructure |
|---|---|---|
| 1.3.5 | NumPy dtype promotion could silently change types | Unified `NumericType` (origin, kind, bits, signedness, overflow policy, NEP 50), exact NumPy scalar return reconstruction — **334 tests**; expert **350/350**, dtype checks 10/10 |
| 1.3.6 | NEP 50 weak operands; dot product slower than CPython | Weak-operand validation; **CPython admitted to the tournament**; overhead cuts (dot plain Rust 74.5 → 16.8 ms) — **345 tests**; expert **361/361** |
| 1.3.7 | Mixed min/max selection, strided overlap, float warnings, `__deepcopy__` hooks | Selection decline, disjoint-layout proof, float-warning proof, eligibility before copying, full-dispatch tournament — **365 tests**; expert **381/381**, prior 192/192 |
| 1.3.8 | Stale float intervals, warning-filter matching, trust-boundary gaps, 0-d crash | Abstract-memory float guard, warnings always observable, unified trusted classifier, adaptive admission (small-call latency 441 ms → ~23 µs) — **383 tests**; expert **399/399**, prior 368/368 |
| 1.3.9 | Transitive alias mutation loss, narrowing-cast warnings, class-name hooks | Transitive alias analysis, conversion-effect analysis, zero class-name access, complexity-aware admission — **400 tests**; expert **416/416**, prior 488/488 |

Two moments in this stretch matter more than the rest.

The first is **1.3.6**, when CPython itself was admitted to the tournament. Dot product was slower natively than in plain Python — conversion overhead ate the win — and instead of hiding that, the architecture absorbed it: *sometimes the fastest correct engine is Python, and the honest move is to stay.* A compiler that can decide not to compile is a different kind of object than one that can't.

The second is the pattern itself. Every finding was a shortcut — a promoted dtype, a lost mutation, a suppressed warning, a stale alias — and every fix was infrastructure: `NumericType`, the trusted classifier, alias analysis, the outcome verifier. The robots were not patching a snake. They were, without discussing it, building the thing that builds snakes correctly.

![Growth animation](growth-animation.gif)

*Figure 5. The bundled test suite, release by release. It looks like growth. It felt like being chased.*

![Growth chart](growth-chart.png)

*Figure 6. Bundled tests (212 → 540) with the expert's independent suite overlaid. Every test exists because something was wrong first.*

### The 1.3.10–1.3.13 releases — identity, all the way down

The final stretch descended into territory most programs will never visit, which is exactly why it mattered: if the rule is *never silently wrong*, then "most programs" is not a defence.

- **1.3.10** — parameter rebinding (`a = b; a[0] = 7`) was losing mutations; fixed with may-alias analysis over argument roots, post-state tournament verification, an exact range estimator, and backend demotion. **415 tests**; expert **431/431**, prior 618/618.
- **1.3.11** — stale scalar aliases through every binding form; tournament fail-closed on reference exceptions; signed-zero strictness; nested identity-graph isomorphism; Rust demotion connected; physical specialisation keys. **496 tests**; expert **512/512**, prior 726/726, tournament 6/6.
- **1.3.12** — nested mutable return identity (`return (a, a)` must return the *same* list twice); scalar element identity; ndarray strides/writeability/view-state matching with buffer-graph deepcopy; consolidated comparators with signed-zero and NaN-sign strictness; fail-closed warnings; per-specialisation demotion. **522 tests**; expert **538/538**, prior **816/816**, tournament scenarios all passing.
- **1.3.13** — the final round: small-integer cache bounds corrected (−5…256, not −256), equal-valued assignment provenance (`a[0] = b` where `a[0] == b` but `a[0] is not b`), identity-preserving builtins, shared local scalars, list concatenation/repetition element identity, per-call revalidation of warmed choices, ndarray root-buffer identity, warning-class identity, NaN-payload-exact comparison. **540 tests**, both Pythons, CI green. This one was not sent back to the expert. The scientist said it was the last round, and the robots — who had learned many things, including obedience — stopped.

By now the questions the expert was asking had become almost philosophical. *Is this object the same object? Is this zero the same zero? Is this NaN the same NaN, bit for bit?* The amber robot answered each one the same way: prove it, reconstruct it, or decline and let Python speak. The snake had become very long, and very careful, and — this is the part neither robot noticed — it had begun to curve.

---

## Chapter 4 — The ouroboros

![Ouroboros loop animation](whitepaper/ouroboros-loop.gif)

*Figure 7. Build, ship, break, verify, learn — and the head meets the tail.*

One night — the second night, though by then nights had stopped being countable — the amber robot finished a release and set the snake down on the bench, and both robots looked at it, and neither of them said anything for a while.

The snake's head was in its mouth.

It wasn't broken. That was the strange part. It ran. It verified. Every prior harness passed; the tournament chose honestly; the declines were loud and the answers were exact. But the thing on the bench was no longer quite a compiler. It was a loop that contained a loop: a system whose job was to choose between engines by verifying them against the truth, built by a process whose job was to choose between releases by verifying them against the truth. The method had eaten its own tail and become the product.

The robots did not know what an ouroboros was. They had been built to build and to break, not to recognise symbols. So they did the only sensible thing.

They fetched the human.

### The numbers, at the moment of recognition

| Measure | Value |
|---|---|
| Releases | 24 (1.0.0 → 1.3.13) in two days |
| Expert breakdowns | 11 |
| Bundled tests | 212 → **540**, passing on Python 3.12 and 3.13 |
| Independent prior-harness checks | **816/816** passing (at 1.3.12) |
| Independent suite | **538/538** (at 1.3.12) |
| String checksum | ~69–87× CPython, ~9–12× Numba (same-run ratios) |
| Matrix multiplication | ~48–84× CPython |
| Twin Singularities | ~17–20× (Numba/auto) |
| Dot product | ~0.7× natively — auto correctly stays in Python |
| Full loop cycle | ~20–40 minutes, fix to verified breakdown |
| Distribution | PyPI `copperhead-rust-python`, OIDC trusted publishing, manifest bundle per release |

Benchmark honesty notes, because the blue robot insists: timings drifted between rounds with machine variance, so same-run ratios are the reliable signal; the expert's environment was one configuration (Linux x86-64, Python 3.13.5, NumPy 2.3.5, Numba 0.65.1) and a subset of workloads per round; cross-platform and cold-start behaviour are less verified than the core semantics.

### What the ouroboros actually is

Copperhead's differentiator is no longer raw compilation speed. It is **choosing between Python, Rust, and Numba under verified semantic equivalence** — with a forward optimizer that independently beats Numba by roughly an order of magnitude on string workloads. The research loop forced that architecture: every shortcut was caught by an adversary with a perfect memory and converted into shared infrastructure instead of a patch.

And the loop itself is the same shape as the product. Build a candidate. Verify it against the reference. Keep it only if it is correct *and* better. Remember every failure forever. That sentence describes both the tournament inside Copperhead and the two days that produced Copperhead. The robots built a machine that works the way they work. Hence the circle. Hence the head in the mouth.

---

## Chapter 5 — The shelf, and two new objects

![The ouroboros shelved; two new objects handed to the robots](whitepaper/04-ouroboros-shelf-new-objects.webp)

*Figure 8. The scientist shelves the ouroboros — carefully, the way you shelve something that is finished rather than something that failed — and hands the robots two new objects: a crystal engine and a brass bird.*

The scientist came down to the workshop. He looked at the snake on the bench for a long time, his bandaged hands folded, his face unreadable inside the hood.

Then he picked it up — gently, the way you pick up something that has earned it — and put it on the shelf.

Not in a drawer. Not in the bin. On the shelf, where finished things go, where it could be seen. "Done," he said, "for now." And because he is who he is, he immediately reached for two new objects and set one in front of each robot.

The first was a small crystal engine that decided things. The second was a brass bird with gears for feathers.

"Similar tasks," he said. "New objects. Go."

### The two new objects, in the real workshop

1. **Replicate** — a self-improving code loop rebuilt from the ground up with Copperhead integrated, and with a twist the scientist insisted on: no external model download, nothing phoning home. Its brain is a tiny trained **decision model** baked into the package — a few kilobytes of weights that rank code transforms by predicted speedup and correctness risk from AST and profile features, decide in well under a millisecond, and learn online from every accepted or rejected candidate. The loop the robots ran by hand — propose, verify in a sandbox, benchmark in a tournament, accept only if correct and faster, roll back if not — now runs as software, with Copperhead as its engine room. The ouroboros, shelved, immediately became a component in the next machine. That is what shelves are for.

2. **A fork of llama.cpp, baked into Copperhead and optimized for speed** — noted as a future direction, not started. If it happens, it will happen the same way everything in this paper happened: built by one robot, broken by the other, with the scientist deciding when the snake is long enough.

### Honest limits, left on the bench where anyone can read them

- Explicit native execution is not yet fully Python-identity faithful at the extreme tail; 1.3.13 addresses the known classes, and beyond that the returns diminish.
- No dtype-aware lowering: wrap-heavy narrow-integer and float32 kernels decline rather than accelerate.
- Hybrid mode is tournament plus forward Rust, not Numba-IR-to-Rust codegen.
- Large-workload tournament startup is seconds-scale; a pre-tournament cost model is the known next step if the work resumes.
- An old typo-named package remains on PyPI under an inaccessible account; a PEP 541 request is drafted, not submitted.
- The licence (SDUC-1.1) is non-SPDX.

---

## Epilogue — A quest without a goal

Ask the amber robot what the goal was and it will say: faster Python, exact semantics, never silently wrong. Ask the blue robot and it will say: find the next lie before a user does. Ask the scientist and he will shrug inside his cloak, which is either wisdom or the best poker face in the building.

The truth is that the goal moved. It started as speed. It became correctness. It ended as a question about identity — *is this the same object, the same zero, the same NaN* — asked twenty-four releases deep, at hours when sensible projects are asleep. Nobody sane optimizes for that. We did it anyway, because the loop made each next question obvious and each answer permanent.

Was the loop efficient? As a correctness engine, yes — an independent adversary with accumulating regression memory is worth far more than a larger self-written suite, and the proof is in the counts: 816 prior checks, all passing, nothing forgotten. As a finishing mechanism it has diminishing returns, and we found them exactly where you'd expect: object-identity edge cases in corners most programs never visit. A quest without a goal needs someone willing to say *enough* — which is why the scientist, and not the robots, owns the shelf.

The snake is on it now. Head in mouth. Finished, for now, and watching the bench — where two small robots, one amber-eyed and one blue, have already started arguing about a crystal and a bird.

That'll do.

— *Jesse, with thanks to the accredited external expert, who broke it eleven times and remembered everything.*

---

### Appendix — Release ledger

| Release | Headline |
|---|---|
| 1.0.0 | Core JIT, showcase (N-body 62.5×, Monte Carlo 60.2×), gallery |
| 1.1.0 | Forward optimizer levels 0–5, readable Rust export |
| 1.2.0 | Optimizer shipped in package |
| 1.2.1 | Dead-store liveness, branch-aware verification, rollback |
| 1.2.2 | Sample-argument eager compilation |
| 1.2.3 | Annotation samples, magic-constant probing |
| 1.2.4 | Constant folding, deep-branch probing, 17-workload benchmark |
| 1.2.5 | Purity boundary: bounded interpretation, identity trust |
| 1.2.6 | Mutable-constant validation, Python 3.13 bytecode |
| 1.2.7 | Identity-only classification |
| 1.3.0 | Numba engine + multi-backend tournament |
| 1.3.1 | Regression harness, char scalarisation |
| 1.3.2 | Numba semantic compatibility layer |
| 1.3.3 | While-loop guards, typed string/dict subset |
| 1.3.4 | Container semantics |
| 1.3.5 | Unified `NumericType`, NEP 50 |
| 1.3.6 | Weak-operand validation, CPython in tournament |
| 1.3.7 | Selection/layout/warning proofs, full-dispatch tournament |
| 1.3.8 | Abstract-memory guard, trusted classifier, adaptive admission |
| 1.3.9 | Transitive aliases, conversion effects, complexity-aware admission |
| 1.3.10 | Rebinding roots, post-state verification, demotion |
| 1.3.11 | Alias invalidation, fail-closed tournament, identity graph |
| 1.3.12 | Return provenance, buffer-graph verification, NaN-sign strictness |
| 1.3.13 | Object-provenance IR, root-buffer identity, NaN-payload exactness |

*Install: `pip install copperhead-rust-python` · Showcase, gallery, and benchmarks are linked from the [README](../README.md).*
