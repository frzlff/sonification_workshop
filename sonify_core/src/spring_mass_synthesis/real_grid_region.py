"""
real_grid_region.py
====================
A grid analogue of explicit_system.ExplicitSystem, for the REAL SonoBox
grid topology (processing_model_jax.simulate_jax) instead of the 1D toy
chain modal_synthesis_fit/jax_modal_fit use: known/trusted per-node and
per-spring tissue-class assignment (from
spring_mass_parity.real_config.extract_real_system's `node_class`/
`spring_class` outputs -- real segmentation-derived, not learned), with
only the per-class (mass, stiffness, damping) triples trainable.

JAX-native (a plain pytree dict + pure functions), matching
jax_modal_fit.py's style -- not a torch.nn.Module like ExplicitSystem,
since this feeds processing_model_jax.simulate_jax and gets differentiated
through with jax.grad, not torch.autograd.

    params = init_region_params(n_classes)
    inv_mass, springs_K, springs_C = region_fields(params, node_class, spring_class)
    out = simulate_jax(inv_mass, springs_K, springs_C, ...)

Class ids don't need to be contiguous (real sessions have been observed to
use e.g. {0, 2, 3, 4}, skipping 1) -- `n_classes` just needs to exceed the
largest id present; unused ids sit as inert, untrained parameters exactly
like ExplicitSystem's unused per-region alpha/beta today.
"""
import jax.numpy as jnp


def init_region_params(n_classes, init_m=None, init_k=None, init_c=None):
    """Trainable pytree: log_m, log_k, log_c, one triple per class.
    init_m/k/c: optional (n_classes,) arrays of nominal (non-log) values --
    pass real_config's per-class means (e.g. from map_physical_params) as a
    calibrated starting point, or leave None for a neutral default.

    The neutral default (m=1, k=e^1) is NOT a universally safe starting
    point -- the CORDIS-ANIMA recursion this feeds is only stable for
    combinations of (mass, stiffness, friction) below a critical
    frequency, and a real grid's real masses (~tens to low thousands) are
    typically much larger than this default assumes. An unstable init
    diverges to NaN within the first few samples (observed directly: the
    default alone blew up on a real 6x6 SECOND-interaction grid whose real
    masses are ~O(100), while a same-order-of-magnitude init was stable).
    Always seed from real per-class values when fitting a real topology.
    """
    log_m = jnp.log(jnp.asarray(init_m)) if init_m is not None else jnp.zeros(n_classes)
    log_k = jnp.log(jnp.asarray(init_k)) if init_k is not None else jnp.full(n_classes, 1.0)
    log_c = jnp.log(jnp.asarray(init_c)) if init_c is not None else jnp.full(n_classes, -3.0)
    return {"log_m": log_m, "log_k": log_k, "log_c": log_c}


def region_fields(params, node_class, spring_class):
    """node_class: (N,) int, spring_class: (S,) int -- known/trusted class
    ids (not learned). Returns (inv_mass, springs_K, springs_C) ready for
    processing_model_jax.simulate_jax."""
    node_class = jnp.asarray(node_class)
    spring_class = jnp.asarray(spring_class)
    mass = jnp.exp(params["log_m"])[node_class]
    springs_K = jnp.exp(params["log_k"])[spring_class]
    springs_C = jnp.exp(params["log_c"])[spring_class]
    return 1.0 / mass, springs_K, springs_C
