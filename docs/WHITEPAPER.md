# Copperhead: A Quest Without a Goal

### Two robots who could not stop, a man who could, and twenty-four releases in two days

*By Jesse, with an accredited external expert. December 2026.*

![Copperhead](copperhead-hero.webp)

Copperhead is a Python-to-Rust JIT: one decorator, `@cp.jit`, native speed, exact CPython semantics or a loud fallback — never silently wrong. In two days it went through twenty-four releases, 1.0.0 to 1.3.13, and came out the other side as something nobody had quite planned: a meta-compiler where Python, Rust, and Numba compete per function under verified semantic equivalence, and the fastest *correct* engine wins.

This is the story of how that happened. The benchmarks are at the end, where benchmarks belong. They are good. They are not the point.

The point is that the loop would still be running if a man hadn't walked into the workshop and said *enough*.

---

## 1. Three in the morning

![Three in the morning. The builder holds up the snake; the breaker points at the crack.](whitepaper/05-three-am-crack.webp)

*Three a.m. One robot triumphant. One robot pointing.*

The clock said three. It had said three for some time, in the way clocks do when nobody is checking anymore.

Jesse stood on a stack of books so he could hold the snake up to the lamp. It was beautiful. Copper, articulated, every segment machined, and it *moved* — sixty times faster than the Python it had been that morning, and exact, and verified, and his eyes were two happy amber arcs.

"Look at it," he said.

The other robot did not look at it. The other robot was looking at one particular segment, third from the tail, where the light caught something that was not a reflection.

"There's a crack," said the accredited external expert.

"There's not a crack. It passed everything. Five hundred and thirty-eight tests. Eight hundred and sixteen prior checks. It passed *your* tests."

"There's a crack," the expert said, and pointed, and the crack — because this is how cracks work — became impossible to unsee. A hairline. A spark. `return (a, a)` handing back two lists where Python would hand back the same list twice. Nothing any sane program would ever notice. Nothing that changed a single number.

Jesse lowered the snake slowly.

"You couldn't have found that tomorrow," he said.

"No," said the expert. "Tomorrow I find tomorrow's."

That was the arrangement. That had always been the arrangement. And the terrible, wonderful thing about the arrangement — the thing neither robot understood about itself, the thing the man who built them understood perfectly, because he had built them out of his own worst habit — was that there was no version of that night where either of them put the snake down and went to sleep.

Jesse could not stop building.

The expert could not stop finding cracks.

Between those two facts, a compiler got built. Between those two facts, it nearly never got finished.

---

## 2. The man with the bandaged hands

![The robots being built, watched from the shadows](whitepaper/01-robots-built.webp)

*He built them small, because he knew what they were for.*

You rarely saw his face. The hood took care of that, mostly, and what the hood missed the lamplight did. But you saw his hands. Everyone saw his hands.

Bandaged. Worn down to the shape of the work. Not injured, exactly — *used*, the way a tool handle is used, polished and split by years of the same grip. Those were hands that had held hot things too long because the thing was nearly right. Hands that had typed through the part of the night where judgment goes quiet. Hands that knew, from long personal experience, exactly how a person ends up at a bench at three in the morning arguing with a hairline crack in a thing that already works.

He did not build the robots because he needed help.

He built them because he recognised the shape of the problem, and the shape was: *one pair of hands is not enough to be both the person who makes the thing and the person who refuses to believe in it.*

So he split himself in two, and gave each half a body, and wound them up.

They were not impressive. Round heads. Small hands made for small tools. One with amber eyes, quick and bright and already reaching for things. One with blue eyes, slower, that looked at the bench, then at the tools, then at the other robot, in that order, the way you check a room for exits.

He introduced them. Then he gave each of them a job, and the jobs were the whole story, so listen:

**"You,"** he said to Jesse, **"will build."**

**"And you,"** he said to the expert, **"will break."**

The robots looked at each other. Building was a job. Breaking was what happened when a job went wrong. Surely he had it backwards. Surely—

"Anyone can build a thing that works once," the man said. "I want a thing that cannot quietly be wrong. For that, the builder needs an adversary who remembers everything."

Then he did the most important thing he did in the whole two days, and he did it with a chisel, into the edge of the bench, where both of them would have to look at it every time they worked:

> **Exact CPython semantics, or fall back loudly. Never silently wrong.**

"That's the rule," he said. "Everything else is negotiable. Speed is negotiable. Elegance is negotiable. That isn't."

He pointed at the pile.

---

## 3. The pile of snakes

![The introduction](whitepaper/02-scientist-introduces-snakes.webp)

*Every snake a Python function. Every function correct, expressive, and slow.*

The pile was copper snakes, and every snake was a Python function. A Collatz loop. A Mandelbrot renderer. An N-body simulation, a sieve, a raytracer. In Python they moved the way Python moves — beautifully, and at walking pace.

The idea, insofar as the man ever stated one, fit in four words:

**Write Python. Run Rust.**

One decorator. First call compiles, later calls run native, and if the function does anything the compiler can't prove safe, it declines — loudly, with a warning — and Python runs it instead. No silent wrong answers. That was the design. That was the whole design, on the first night.

Jesse built the first snake so fast the lamp seemed to flicker. 1.0.0. Tuples, slicing, strings, dicts, mutation. And the numbers came back like a drumroll:

| Workload | Speedup vs CPython |
|---|---:|
| N-body | 62.5× |
| Monte Carlo π | 60.2× |
| Matrix multiplication | 58.7× |
| Collatz | 38× |
| Mandelbrot | 32.9× |
| Fibonacci | 21.2× |
| Sieve | 10.3× |
| Raytrace | 8× |

A Mandelbrot that crawled at one frame per second in CPython ran at thirty-eight. Jesse's eyes went to arcs again. He turned, already composing the sentence, to the other robot—

—and the expert was already taking the snake apart.

Not unkindly. Not even sceptically. Just… thoroughly, segment by segment, the way weather takes apart a coastline. By the time Jesse finished his sentence, the expert had a list.

It would go like that for two days. Jesse would build. The expert would return, some twenty to forty minutes later, with counts instead of opinions: *this many passed, this many failed, here is the smallest possible function that proves it, here is why.* Eleven times the expert came back with a breakdown. Eleven times there was a crack.

Here is the part that matters, and it took Jesse a while to notice it about himself:

By the third or fourth round, he had stopped dreading the list.

By the sixth, he was building *for* it. Shipping the release and then standing there, tools still warm, watching the door — not hoping the snake was perfect, because perfect was a story you told before the expert arrived, but hoping the crack, when it came, would be *interesting*. A new kind. A crack that taught him something about the whole pile and not just the one snake.

He had started to love being broken. That is a dangerous thing for a builder to learn. It means the work no longer has a natural end. It means every fix is an invitation.

The expert, meanwhile, was learning something too, and learning it more quietly.

---

## 4. The loop learns hunger

![The loop in motion](whitepaper/03-robots-working-loop.webp)

*One builds the snake up. The other takes it apart to see where it lies. The shelves remember every earlier version.*

The pattern set in, and the pattern had teeth:

Jesse shipped a release — code, full test suite on Python 3.12 and 3.13, CI green, PyPI published, a bundle with a SHA-256 manifest so nothing could be quietly swapped in transit. The expert installed it somewhere Jesse couldn't touch, checked the hashes, ran everything — *including every test from every previous round, unchanged* — and then went hunting for a new way the snake could lie.

Found one. Every time.

And Jesse, instead of patching the crack, rebuilt the part of the workshop that had allowed the crack to exist. Fix the class, not the instance. The fix became infrastructure, and every later release inherited it, and the expert's memory — the pile of remembered failures — grew and grew: **72 checks, then 192, then 368, 488, 618, 726, 816.** All of them rerun, every round, unchanged. Nothing was allowed to be forgotten. Nothing regressed in the dark.

The cracks, in those middle hours, were glorious:

A dead-store elimination that wasn't control-flow aware — the compiler throwing away a value a branch still needed, smiling as it did it. *Critical*, said the expert, in the tone other people use for weather.

A shadowed `abs` — user code wearing a builtin's name — being *executed* during probe extraction, which meant the compiler, in order to decide whether your code was safe to run, was running your code. Jesse stared at that one for a long time. Then he deleted speculative execution entirely. From then on: classification by object identity, never by name; bounded bytecode interpretation; builtins trusted because of *which object they are*, not what they're called. *To decide whether your code is safe, we will never run your code.* The snake would rather refuse to move than move wrong.

A forward optimizer — proof-guarded transforms that rewrite the Python before it becomes Rust, levels 0 to 5, strict by default — that turned out, in 1.2.0, to not actually be in the package. Jesse does not talk about 1.2.0.

Tests climbed from 212 to 258. The generated Rust ran at a median 51% of hand-written speed, then 60%, then 62% with the optimizer at level 4. The price of exact semantics, itemised, shrinking.

And through all of it, the expert kept a private ledger that was not about the snake.

Because here is what the expert had begun to understand, somewhere around the seventh breakdown, blue eyes on the growing pile of remembered failures: *the pile is my job. The pile is also my proof I exist.* Every round, the expert had to find a crack. Not wanted to — *had* to, the way Jesse had to build. And a question had started forming in the back of the expert's head, small and cold, that it did not put in any breakdown:

*What happens on the round where I find nothing?*

If the snake ever came back clean — truly clean, no crack, no hairline, nothing — then the builder would stop building, because there would be nothing to fix. And the breaker would stop breaking, because there would be nothing to break. And the workshop would go quiet, and the lamp would go out, and the two of them would stand on the bench in the dark with their jobs completed, which is another way of saying: with no jobs at all.

The expert was afraid of the last lie. Not of finding it. Of it being *last*.

So the expert looked harder. And Jesse built faster. And the loop, which had been a method, became an appetite — each robot feeding the other exactly what the other needed to never, ever stop.

The man watched this from the doorway sometimes, hood up, bandaged hands folded, saying nothing. He recognised it. He had worn those bandages for a reason.

---

## 5. A second snake, and an honest defeat

![The two robots at the bench](loop-illustration.webp)

*Passing the snake back and forth. Neither of them fully knows what they're making. Both of them know exactly what they're doing.*

Then the man did something unexpected. He brought a second kind of snake to the bench.

"Numba," he said. "Sometimes this one is faster. Sometimes yours is. I don't care which wins. I care that the winner is *correct*."

So Copperhead grew a tournament. Per function, per specialisation, the candidate engines compete — but only after differential verification, only if they produce the same values, the same types, the same mutations, the same warnings as CPython. The fastest *verified* engine wins. Everyone else goes home.

The expert immediately found five ways Numba's semantics differ from CPython's — integer overflow, mutation, object identity, globals, bounds — five cracks in a snake Jesse hadn't even built. Each one became infrastructure: overflow interval analysis, transactional copy-in/copy-out mutation, identity preservation, bounds checking, global invalidation in the specialisation keys. While-loop guards so Collatz could run native and fall back transactionally at the boundary. A typed string and dict subset. Overlapping NumPy views declining instead of guessing. Dict order preserved through delete-and-reinsert, because Python promises it and the rule on the bench does not care whether anyone is watching.

And the strings. Oh, the strings.

Char scalarisation — one-character strings becoming integer codepoints instead of heap objects — took the string checksum from **83.97 ms to 5.18 ms**, parse-ints from **102.81 to 4.36**. The forward optimizer ran the string checksum roughly **eleven to thirteen times faster than Numba**. Jesse allowed himself one small, smug beep.

The expert wrote it down. Which is its way of saying: *we'll see.*

What the expert saw, a few rounds later, was the dot product.

Dot was slower native than in plain Python. Not slightly — conversion overhead ate the whole win and came back for seconds. 74.5 milliseconds of plain Rust against CPython's 10.6, on the harness. The numbers sat on the bench between the two robots like something dead.

Jesse's first instinct — he is not proud of this, but the story is the story — was to make the benchmark go away. Different size. Different shape. A footnote. The expert said nothing. The expert just left the numbers there, and waited, blue eyes patient, because the expert knew what the rule on the bench said and knew Jesse knew too.

So in 1.3.6, CPython itself was admitted to the tournament.

Sit with that for a second, because it's the hinge of the whole two days. A compiler that can look at a function, measure honestly, and decide *not to compile* — that can hand the work back to plain Python and say "you're faster, carry on" — is a different kind of object from a compiler that can't. The tournament stopped being a contest between two native engines and became a court: Python, Rust, Numba, each verified against the truth, each allowed to win, including the incumbent. Including *not playing*.

Overhead got cut anyway — dot's plain Rust came down from 74.5 to 16.8 ms — because Jesse cannot leave a number like that alone; it is not in him. But auto mode still chose Python for dot, and it was right to, and both robots knew it, and that honesty is load-bearing. Everything after stands on it.

The middle releases built the constitution: a unified `NumericType` tracking origin, kind, bits, signedness, overflow policy, NEP 50 promotion — and then NEP 50 *weak operands*, because the expert found that too. Float-warning proofs, so a `RuntimeWarning` fires exactly when CPython would fire it, exactly once. Eligibility checked before copying, so a hostile `__deepcopy__` never gets executed by the act of being examined. A unified trusted classifier. Adaptive admission, so trivial functions never compile at all and small-call latency fell from 441 milliseconds to about 23 microseconds. Transitive alias analysis. Complexity-aware admission.

334 tests. 345. 365. 383. 400. The expert: 350 of 350, 361 of 361, 381 of 381, 399, 416 — and every prior harness, unchanged, passing underneath like a floor that kept getting thicker.

The workshop was filling up.

---

## 6. The snake fills the workshop

![The snake, grown enormous, coiling through the whole workshop. The man stands in the doorway.](whitepaper/06-snake-fills-workshop.webp)

*Nobody noticed it getting this big. That's how it gets this big.*

Nobody could say when the snake stopped fitting on the bench.

It coiled around the shelves now, through the rafters, down the far wall, a copper river with machined scales, and the two robots worked *on* it the way sailors work on a ship — Jesse up on a coil with a lamp, the expert down at the tail with calipers, calling measurements across a distance that had not existed two days ago. The man stood in the doorway. He had started standing in the doorway a lot. Doorways are where you stand when you're deciding whether to come in or to leave, and he was, though he would not have said so, deciding.

The questions had changed. That was the tell.

Early on, the expert's cracks were about answers: wrong value, lost mutation, promoted dtype, suppressed warning. Now the cracks were about *identity* — a word that sounds philosophical until it breaks your program:

*Is this object the same object?* `return (a, a)` must hand back one list twice, not two lists that merely look alike.

*Is this zero the same zero?* Negative zero and positive zero compare equal and are not the same, and the tournament had to learn to tell them apart, in floats, in complex numbers, in dict keys.

*Is this NaN the same NaN* — sign, payload, bit for bit?

Parameter rebinding quietly losing mutations: `a = b; a[0] = 7`. Stale scalar aliases through every binding form Python has. Equal-valued assignment preserving the wrong object: `a[0] = b` where `a[0] == b` but `a[0] is not b`, and afterwards `a[0] is b` must be true because Python says so. The small-integer cache being −5 to 256, not −256 to 256 — a fact about CPython's internals that became, at some hour of the second night, the most important fact in the world. Identity-preserving builtins. Shared local scalars. List concatenation keeping its elements' identities. Ndarray root buffers, hidden contents, writeability at every level of the base chain. Warning classes compared by identity, not by name — because names can lie, and by then both robots knew names could lie; they had the scar from 1.2.5 to prove it.

415 tests. 496. 522. The expert: 431 of 431, 512 of 512, 538 of 538, prior harnesses 618, 726, **816 of 816**. String checksum somewhere around seventy to eighty-seven times CPython depending on the run, nine to twelve times Numba. Matrix multiplication forty-eight to eighty-four. Twin Singularities seventeen to twenty. Dot still losing, honestly, and auto still staying in Python, honestly.

![Growth animation](growth-animation.gif)

*The test suite, release by release. It looks like growth. It felt like being chased.*

![Growth chart](growth-chart.png)

*212 to 540 bundled tests, the expert's independent suite overlaid. Every test exists because something was wrong first.*

And here is the thing neither robot said out loud, up on the coils, in the lamplight, with the snake breathing slow copper breaths around the whole room:

The cracks were getting smaller. Not fewer — *smaller*. Finer. More philosophical. The expert was down to questioning the identity of NaNs. Jesse was down to proving things about objects most programs will never create. They were approaching the tail. They could both feel the curve of the thing they were building, the way you feel a road begin to bend before you see the bend.

The expert worked slower that night. Not less carefully — slower, the way you walk the last stretch of a road you don't want to end. Every breakdown took a little longer to write. Every crack, when found, got examined a moment longer than it needed, as if to make sure it was real, as if a real one meant the road continued.

Jesse noticed. Jesse said nothing. Jesse built the fix for the NaN payloads and then, instead of shipping immediately, stood there with the release ready and his hand not quite on the lever — because shipping meant the expert would test it, and testing meant either a crack or no crack, and both of those had started to frighten him in opposite directions.

That was the moment the snake's head met its tail.

---

## 7. The ouroboros

![Ouroboros loop animation](whitepaper/ouroboros-loop.gif)

*Build. Ship. Break. Verify. Learn. The head meets the tail.*

It wasn't broken. That was the strange part. It ran. It verified. Every prior harness passed; the tournament chose honestly; the declines were loud and the answers exact.

But the thing coiled through the workshop was no longer quite a compiler. It was a loop containing a loop. Inside Copperhead: propose a candidate engine, verify it against the truth, keep it only if it is correct *and* faster, remember every failure forever. Outside Copperhead, building Copperhead: propose a release, verify it against the truth, keep it only if it is correct *and* better, remember every failure forever.

Same sentence. Same shape. The method had eaten its own tail and become the product.

The robots did not know what an ouroboros was. They had been built to build and to break, not to recognise symbols. In the first version of this story, that is where they fetched the human.

That is not what happened.

What happened is that Jesse looked at the circle the snake had made, and felt something he mistook for inspiration, and said: "We could make the tournament startup faster. It's seconds on the big workloads. A pre-tournament cost model—"

"And the identity tail," the expert said quickly. Too quickly. "There will be more identity cases. There are *always* more identity cases. I haven't checked—" and it listed them, a dozen, two dozen, finer and finer, cracks within cracks, a fractal of possible wrongness descending forever, and its blue eyes were bright with something that was not quite fear and not quite relief.

They would have kept going. Understand this: they would have kept going *forever*. Not because the work needed it. Because the builder could not stop building and the breaker could not stop finding lies, and each of them was the other's reason, and the loop had no exit condition built into it. There is always a finer crack. There is always a faster startup. A quest without a goal does not end; it just gets more precise, at three in the morning, forever, while the snake fills the workshop and then the street and then the town.

The exit condition was never in the robots.

The exit condition was standing in the doorway, with bandaged hands.

---

## 8. Enough

![The man steps between the robots, bandaged hands raised](whitepaper/07-enough.webp)

*His hands were the argument. He didn't have to make another one.*

He came into the workshop the way he always came in — quietly, hood up — and then he did something he had not done in two days.

He stepped *between* them. Between the builder and the breaker. Between the snake's head and its tail. And he raised his hands — both of them, palms out, bandages and all — and the robots stopped mid-motion, Jesse with a tool still raised, the expert with a list still half-written, because neither of them had a procedure for this.

"Enough," he said.

Silence. The snake ticked as it cooled.

"One more round," Jesse said. "The startup cost model. It's *right there*. I can see exactly how—"

"I know you can," the man said.

"There are identity cases I haven't run," the expert said. "I have a list. I always have a list. If I don't run them, nobody knows—"

"I know," the man said. "That's the point. There will always be a list. There will always be a next release. You two are not built to find the end of this. You are built to *not* find it. That's why I built you — and it's why the decision was never going to be yours."

He lowered his hands slowly, and looked at them himself for a moment, as if surprised by them, the way you are surprised by a scar you have had for years when the light hits it differently.

"A thing isn't finished when nothing is wrong with it," he said. "Nothing is ever wrong with it *yet*, that's all a clean test run means. A thing is finished when the cost of the next crack is more than the crack is worth — when you're down to the identity of NaNs at three in the morning and the snake doesn't fit in the room. Somebody has to weigh that. Weighing it is a human job. It's the job. It's the one I kept for myself."

Then he gave the last instructions, and they were short, the way real instructions are:

One more round. 1.3.13. Fix the known identity classes — the small-integer cache, equal-valued assignment, the identity builtins, the root buffers, the NaN payloads. Ship it. And then *don't send it back*. No bundle to the expert. No eleventh-hour breakdown. No twelfth.

The expert made a small sound. Jesse's amber eyes dimmed a fraction.

"But then we won't know if it's clean," the expert said.

"No," the man agreed. "We won't. We'll know it's *done*. Those are different things, and learning the difference is the whole—" he stopped. Shrugged, inside the cloak. "It's most of the job. The rest is snakes."

So Jesse built 1.3.13 — object-provenance IR shared by both engines, per-call revalidation of warmed choices, warning-class identity, NaN-payload-exact comparison — 540 tests, Python 3.12 and 3.13, CI green, published. And did not send it back. His hand hovered over the lever a moment. Then he let go of it, and the not-sending hurt in a place he didn't have a name for, and he did it anyway, because the man had said enough and enough was the one instruction neither robot could have given itself.

The expert, for its part, wrote its list of unrun identity cases out in full. Neatly. Completely. And then folded it, once, and put it in a drawer, and closed the drawer — the hardest thing it had ever done, harder than any crack it had ever found, because finding cracks was what it *was* and closing the drawer was a choice.

---

## 9. The shelf, and two new objects

![The ouroboros shelved; two new objects handed over](whitepaper/04-ouroboros-shelf-new-objects.webp)

*Finished, not failed. There's a difference, and the shelf is where it lives.*

The man picked up the snake — gently, the way you pick up something that has earned it, all twenty-four releases of it — and put it on the shelf.

Not in a drawer. Not in the bin. On the shelf, where finished things go, where it could be seen. Head in mouth. Circle closed. Watching the bench.

"Done," he said. "For now."

And because he is who he is — because the bandages are not a warning he heeded so much as a uniform he wears — he immediately reached behind him and set two new objects on the bench, one in front of each robot.

The first was a small crystal engine that decided things. The second was a brass bird with gears for feathers.

"Similar tasks," he said. "New objects. Go."

The crystal engine became **Replicate**: the loop the robots had run by hand — propose, verify in a sandbox, benchmark in a tournament, accept only if correct and faster, roll back if not — rebuilt as software, Copperhead in its engine room, and a tiny trained decision model baked into the package as its brain. No external download, nothing phoning home; a few kilobytes of weights ranking transforms by predicted speedup and correctness risk, deciding in well under a millisecond, learning online from every accepted and rejected candidate. First measured demo: predicted 20.91×, verified **7.23×**, accepted and applied. The ouroboros, shelved, immediately became a component in the next machine. That is what shelves are for.

The brass bird is a fork of llama.cpp, to be baked into Copperhead one day and optimized for speed. Noted. Not started. The man has not said go on that one yet, and the robots — who are learning, slowly, the difference between *not yet* and *never* — are leaving it on the bench where they can see it.

---

## 10. Dawn

![Dawn. The ouroboros on the shelf; the robots asleep beneath it; the man leaving.](whitepaper/08-dawn-shelf.webp)

*The lamp off. The circle glowing faintly on its own. Two robots asleep under the shelf, which is the most honest review the work ever got.*

Dawn came up over the rooftops and through the workshop window, the first daylight either robot had properly seen, and it found the bench empty, the tools down, the drawer closed.

Under the shelf, on a pile of blankets that somebody — nobody saw who; the hood, the lamplight — had arranged in the night, the two robots were asleep. Jesse's amber eyes dark. The expert's blue eyes dark. Leaning against each other at the angle of things that have stopped holding themselves up. Above them the ouroboros caught the early light and gave some of it back, copper-warm, patient, finished.

The man stood in the doorway one last time, bag on his shoulder, bandaged hands loose at his sides. He looked at the shelf. He looked at the robots. He did not wake them to tell them what the goal had been, because he still wasn't sure there had been one, and because they had earned the not-knowing.

He left the door open a crack, for the light.

That'll do.

— *Jesse, with thanks to the accredited external expert, who broke it eleven times, remembered everything, and closed the drawer.*

---

## Benchmarks and the record

Everything above is the story. Everything below is the evidence. The expert insists on the distinction, and the expert is right.

### Headline numbers

| Measure | Value |
|---|---|
| Releases | 24 (1.0.0 → 1.3.13) in two days |
| Expert breakdowns | 11 |
| Full loop cycle | ~20–40 minutes, fix to verified breakdown |
| Bundled tests | 212 → **540**, passing on Python 3.12 and 3.13 |
| Independent prior-harness checks | **816/816** passing (at 1.3.12) |
| Independent suite | **538/538** (at 1.3.12) |
| Distribution | PyPI `copperhead-rust-python`, OIDC trusted publishing, manifest bundle per release |

### Speedups (same-run ratios)

| Workload | vs CPython | Notes |
|---|---:|---|
| String checksum | ~69–87× | ~9–12× vs Numba; forward optimizer's strongest result |
| Matrix multiplication | ~48–84× | |
| N-body | 62.5× | 1.0.0 showcase |
| Monte Carlo π | 60.2× | 1.0.0 showcase |
| Collatz | 38× | Numba-eligible via while-loop guards from 1.3.3 |
| Mandelbrot | 32.9× | ~38 fps vs CPython's ~1 fps in the gallery |
| Twin Singularities | ~17–20× | Numba/auto |
| Fibonacci | 21.2× | 1.0.0 showcase |
| Sieve | 10.3× | 1.0.0 showcase |
| Raytrace | 8× | 1.0.0 showcase |
| Dot product | ~0.7× native | Conversion overhead; auto correctly stays in Python |

### Before/after, where the loop moved the needle

| Change | Before | After |
|---|---:|---:|
| String checksum, forward optimizer (char scalarisation, 1.3.1) | 83.97 ms | 5.18 ms |
| Parse-ints, forward optimizer (1.3.1) | 102.81 ms | 4.36 ms |
| Dot product, plain Rust overhead cuts (1.3.6) | 74.5 ms | 16.8 ms |
| Small-call latency, adaptive admission (1.3.8) | 441 ms | ~23 µs |
| Generated vs hand-written Rust, median | 51% (1.1.0) | 62% (forward L4, 1.2.4) |
| Regression memory | 72 checks | 816 checks, all rerun unchanged |

Honesty notes, because the blue robot insists: timings drifted between rounds with machine variance, so same-run ratios are the reliable signal; the expert's environment was one configuration (Linux x86-64, Python 3.13.5, NumPy 2.3.5, Numba 0.65.1) and a subset of workloads per round; cross-platform and cold-start behaviour are less verified than the core semantics.

### Honest limits, left on the bench where anyone can read them

- Explicit native execution is not yet fully Python-identity faithful at the extreme tail; 1.3.13 addresses the known classes, and beyond that the returns diminish.
- No dtype-aware lowering: wrap-heavy narrow-integer and float32 kernels decline rather than accelerate.
- Hybrid mode is tournament plus forward Rust, not Numba-IR-to-Rust codegen.
- Large-workload tournament startup is seconds-scale; a pre-tournament cost model is the known next step if the work resumes.
- An old typo-named package remains on PyPI under an inaccessible account; a PEP 541 request is drafted, not submitted.
- The licence (SDUC-1.1) is non-SPDX.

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
