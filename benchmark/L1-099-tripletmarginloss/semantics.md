# Semantics record: L1-099 tripletmarginloss

## 1. Operator and defaults

Actual forward: `return self.loss_fn(anchor, positive, negative)`. margin=1.0 from get_init_inputs; p=2, eps=1e-6, swap=False, reduction="mean", size_average=None, reduce=None. For each row compute u_j=fadd(fsub(anchor_j,positive_j),f32(eps)), v_j=fadd(fsub(anchor_j,negative_j),f32(eps)); dpos=sqrt(sum(abs(u_j)^2)), dneg=sqrt(sum(abs(v_j)^2)). Term=clamp_min(fsub(fadd(f32(margin),dpos),dneg),0), followed by mean over B. eps is added to each difference before the norm, not after the norm or under sqrt as a scalar ridge. Sources: [torch.nn.TripletMarginLoss (2.14)](https://docs.pytorch.org/docs/2.14/generated/torch.nn.TripletMarginLoss.html); [aten/src/ATen/native/Loss.cpp:202](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Loss.cpp#L202-L232); [aten/src/ATen/native/Distance.cpp:57](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/Distance.cpp#L57-L69). Constructor correction of the recorded review; supporting observations are the immutable [review report](reviews/semantics.json) and its attachments. The recorded verdict does not approve these corrections.

## 2. Dtypes

All three inputs, distance tensors, loss terms and scalar output float32. eps and margin are Python scalars converted at the tensor/opmath boundary.

## 3. Layout

Original anchor, positive and negative [32768,8192], contiguous; distances and unclamped losses [32768], then scalar output. Feature axis is the final dimension.

## 4. Preconditions

Same rank and matching original shapes; pairwise_distance permits standard broadcasting in a generalized explicit interface. margin must be positive under the moduleâ€™s validation. No ordering/similarity relation between samples is assumed.

## 5. Parameters and state

No tensor parameters, buffers, or observable state updates. Inputs are read-only. Training/eval mode does not change this forward computation. loss_fn stores margin,p,eps,swap,reduction as configuration, with no tensors or running buffers. Preserve an exposed nondefault margin.

## 6. Special values

Equal vectors still have norm(eps repeated D), not exact zero distance. Tie at dneg=margin+dpos clamps at zero. NaNs/infinities, overflow of squared differences, subnormal distances and signed-zero clamp behavior follow the full graph. An empty batch mean is NaN; empty feature dimension has a zero norm if accepted. (confirm in V2)

## 7. Reduction orders

Each distance reduces 8192 squared difference-plus-eps terms; admit a valid declared OrderLib order, with separate +0 initialization for the two distances. The outer mean reduces 32768 clamped loss terms: use a blocked hierarchy and preserve both original lengths in planned numerical validation. Reciprocal mean projection must be explicit. V2a: exact small integer/dyadic witnesses, chosen to keep all intermediate results representable, compare bitwise. V2c: classify NaNs/infinities and check zero signs rather than absorbing them into a tolerance. Proposed finite V2b policy is relative error 1e-5 with absolute floor 1e-7, for rounding/association (and pinned transcendental differences where present); near-zero cancellation requires separate exact controls. This is a pre-validation policy, not a measured bound; a failure must be investigated before freezing, not waived or silently relaxed. V2B64_TOL = (1e-9, 0.0) is the float64-twin diagnostic policy (rtol, atol). All PyTorch comparisons, including float64, run on the pinned CUDA worker. The independent CPU reference will replay the declared graph; CPU PyTorch dispatch is not an extra exact target. Keep the unmodified KernelBench V1 tolerance separately. No algebraic equivalence or accuracy bound relative to framework transcendentals is claimed. The mean factor is fdiv(u64_to_f32(num_out),u64_to_f32(numel)), where num_out is the total number of reduced output elements and numel the total number of input terms in that mean operator; each integer count is converted to f32 before the one f32 division. Projection is fmul(sum,factor). Pinned source: [ReduceMomentKernel.cu:44–45](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/cuda/ReduceMomentKernel.cu#L44-L45); [MeanOps projection](https://github.com/pytorch/pytorch/blob/08187d9e0fba026dc8217405802ab5381dc88d90/aten/src/ATen/native/SharedReduceOps.h#L152-L165). Required V2c nonrepresentable count: 16777217 mean terms (num_out=1), one nonzero exact loss term and all other terms zero; preserve the complete term count. Use B=16777217,D=1, equal anchor/positive vectors, one negative equal to anchor and all other negatives far away; retain the actually rounded single nonzero triplet term.

Construction order plan: the canonical kernel uses Linear for each distance when D<=256, and Blocked(256, TwoLevel(256), TwoLevel(256)) otherwise; the outer mean uses the latter blocked hierarchy. This choice is uniform across each launch and explicit in inner_order(D); the order-parameterized specification and independent reference admit both. Original D=8192 and B=32768 remain covered independently, and the complete B=16777217,D=1 mean-factor boundary case is retained. Broadcasting of compatible leading input dimensions is materialized in the adapter before the shared flattened ABI; it does not change the pairwise differences or reduce counts.

## 8. Domains

Original input shape [32768, 8192] and configuration [1.0]; Anchor U[0,1) scaled by one random scalar; positive and negative independent U[0,1). Intended domain: arbitrary compatible B,D and f32 values, with positive exposed margin and the original p,eps,swap/reduction settings. Executable restrictions belong in the later interface: u64 element and byte offsets without overflow, correctly sized/aligned buffers, output non-aliasing, sufficient allocation and device launch resources. They must cover the original workload; available GPU memory does not narrow the intended specification domain. One canonical GPU kernel per task is required; no multi-launch design is proposed here. Stress: exact dyadic loss terms, branch boundaries and their neighbors, cancellation, extreme magnitudes, NaNs/infinities/zero signs, empty and singleton axes, and nondefault supported constructor settings.

## 9. KernelBench blind spots

Random separated vectors scarcely test eps placement, equality, swap=False, the margin clamp or nondefault margin. Large similar distances can hide an incorrect subtraction association. One seeded random workload and an allclose comparison do not establish indexing for boundary shapes, special values, or general parameters. Small errors and different rounded graphs can pass; a passing original test is not semantic approval.

## 10. Review

Recorded by `kbv review` in `reviews/` (docs/06 Â§2).
