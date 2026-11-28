# Speaker notes · Faster Physics (English deck)

**1. cover**  
Three numbers. The baseline and our first submission were measured by Feyer on a Xeon 8468 with one core. The last number is today’s version on a MacBook (Apple M4), with our own NumPy harness, excluding imports, as the leaderboard’s setup bar appears to. Hardware differs, so later slides compare phase by phase and say which machine each number comes from.

**2. task**  
The scoring run is a single cold first run: nothing can be warmed up or cached between runs. That is why compile time and build time matter as much as raw arithmetic.

**3. baseline**  
The diagnosis that drove everything: compile first, then the sparse forward solve, then the gradient.

**4. first-run**  
The winning entries show no compilation bar at all. That told us the target: get JAX’s compiler out of the critical path entirely, then make setup and calculation small.

**5. map**  
The next slides take these one at a time and show what changed on the object itself: the program JAX compiles, the matrix, the gradient path and the build.

**6. flow-overview**  
Top row: baseline. Bottom row: now. Dashed lines join the same phase. The four orange steps are the ones we changed, each labelled with its change number; every change gets its own slides next.

**7. jit-explain**  
jit makes later runs fast at the price of compiling first. The challenge times exactly that first run, so the goal is to leave as little as possible to compile.

**8. compile**  
Compile time grows with the size of the traced graph. So we moved the carrier, signal and noise calculation into host code and gave JAX one pure_callback wrapped in a custom_vjp. For the official harness we also lower XLA’s optimisation level for these tiny programs, which halves their compile time. What remains there is JAX’s fixed cost of about 10 ms per program.

**9. compile-moved**  
NumPy and our C kernel are machine code compiled ahead of time, just like the JAX and XLA libraries themselves; nobody’s install time is counted. So the run can compute straight away. The physics is unchanged: both paths solve the same equations, within 1e-5 of the reference.

**10. matrix-origin**  
The smallest example of where the matrix comes from: each field equals a few other fields times a reflection, transmission or propagation factor. Written as (I − S)·a = laser input, this is the system we solve at every frequency.

**11. sparsity**  
Each optical component only couples a few fields, so each row has three or four entries. Treating the system as dense was the main cost of the baseline’s forward pass.

**12. fill-toy**  
The classic example: one hub connected to everyone. Eliminate it first and the matrix fills completely; eliminate it last and nothing new appears. On the real matrix the same idea takes 35,343 entries down to 5,372.

**13. ordering**  
Gaussian elimination creates new non-zeros, called fill-in. Eliminating low-degree unknowns first keeps the fill small. Because the pattern never changes between frequencies, we compute this ordering only once per build.

**14. factor-once**  
The symbolic work, which is the expensive part to program, happens once. The numeric work is a flat list of multiply-adds that the C kernel runs for all frequencies at once, so the inner loop vectorises. Without a C compiler the same algorithm runs in NumPy.

**15. freq-loop**  
Symbolic analysis produces an elimination program: three slot numbers per step. The C kernel walks that list once and updates all 101 frequencies at each step. Data is stored one slot per row, frequencies along the row, so the inner loop reads contiguous memory.

**16. forward-flow**  
The forward pass runs in this order, with all 101 frequencies processed together. Component coefficients are computed with dual numbers, so their derivatives are recorded on the way; the matrix is assembled straight from the source table built once; LU and triangular solves run in the C kernel. Factors and intermediates are kept for the backward pass.

**17. adjoint-why**  
JAX’s grad is reverse mode too, but it records and replays the entire computation. Our hand-written adjoint uses the structure of the linear system directly: going back needs only one more solve with the existing LU factors.

**18. adjoint**  
The adjoint method asks the output how it depends on the matrix, instead of pushing each parameter through. The readout’s cotangent is proportional to conj(c), so λ = α·conj(w) comes for free (checked at run time, with a normal solve as fallback). Components record their local derivatives during the forward pass, so the backward pass is one multiply-add and one scatter.

**19. tape**  
A dual number carries a value and its derivative together. While computing component coefficients, the derivatives come out too and go into the table. The table rows are illustrative; the numbers are the real formula at r = 0.9: t = 0.436, dt/dr = −r/t = −2.06.

**20. backward-flow**  
The backward pass mirrors the forward one: from the loss to a cotangent for every matrix slot, back through the source table, then one multiply and one sum with the recorded local derivatives. No matrix is factorised again, and at most one extra solve is needed.

**21. build**  
Most of what remains is the original Python code that turns the setup description into arrays. That is the next target: moving those loops into the C kernel as well.

**22. build-flow**  
The build computes everything that depends only on the setup’s structure: the LU order and program, where every matrix slot comes from, and the derivative table’s indices. The forward and backward passes then just follow these tables. The symbolic analysis took 27 ms in Python and takes 1.4 ms in C.

**23. copies**  
Today’s change. Before, the code assembled every signal entry and then picked the slots the matrix needs; now the build already knows where each slot comes from, so forward and backward each take one pass. The derivative table’s indices are cached too, and np.unique, which loads numpy.ma, is gone.

**24. accuracy**  
The dots are our engine, the line is Feyer’s reference. The lower panel is the error the benchmark checks: the worst frequency is still about half the allowed limit, and most are a hundred times below it. Float64 throughout.

**25. gradient-check**  
An independent check of the hand-written derivative: change one parameter a little in both directions, rerun, and compare the slope. We did this for the largest entries of the gradient, with several step sizes.

**26. verify**  
Besides the public grid we tested aLIGO, a grid over another band, four random grids and Voyager. The new and old code routes agree to machine precision, and gradients match finite differences wherever the loss is smooth.

**27. results**  
The official harness has to import and compile JAX, which costs about 0.34 s and 0.08 s on the M4. Our harness runs the same engine, the same inputs and the same validation without JAX. Speed-ups are baseline (Xeon) against our harness (M4).

**28. leaderboard**  
Be precise when presenting this: we have not been re-judged. This is our own measurement on a different machine. The honest claim is that our calculation is now as fast as the winner’s, and our setup is in the same range.

**29. next**  
Close on the constraint: everything was made faster without changing what is computed. Every number in this deck comes from a run that passed Feyer’s checks.
