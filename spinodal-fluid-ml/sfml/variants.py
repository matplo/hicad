"""Stage-2 model variants. V0 is the stage-1 configuration (see ``sfml.learn.DEFAULT``); the others change the input or the pair handling.

  V0  stage-1 baseline: (eta, phi, log pT, log E), compact PET2 (dim 32, depth 2), kNN in (eta, phi), whole detectable event
  V1  V0 + species one-hot (p, pbar, pi+, pi-, K+, K-, other) and charge per particle
  V2  V1 + OmniLearned pair interaction (global attention bias and local-embedding features), azimuth wrapped
  V3  V2 features on a proton-only cloud (the injected signal is carried by protons)
  V4  'small' model (dim 128, depth 8) with the features of a base variant (``--base``, default V2)
  V5  V1 + explicit pair-feature attention bias (k*, |dy|, |dphi|, same species) and neighbours by smallest k* ("SpinoNet" idea of plan 04)
Any flag can be overridden with ``--set key=value`` (keys: pid, use_int, local_int, pair_bias, knn, phi_input, cloud, model_size, neighbors, ...).
"""

FLAGS = dict(pid=False, use_int=False, local_int=False, pair_bias=False, knn="etaphi", phi_input="periodic", cloud="all", model_size="compact")
VARIANTS = {
    "V0": {},
    "V1": dict(pid=True),
    "V2": dict(pid=True, use_int=True, local_int=True),
    "V3": dict(pid=True, use_int=True, local_int=True, cloud="proton"),
    "V4": dict(pid=True, use_int=True, local_int=True, model_size="small"),
    "V5": dict(pid=True, pair_bias=True, knn="kstar"),
}


def _cast(key, value):
    default = FLAGS.get(key)
    if isinstance(default, bool):
        return str(value).lower() in ("1", "true", "yes")
    if isinstance(default, str) or default is None and key not in ("neighbors",):
        return str(value)
    return int(value)


def resolve(name, base=None, overrides=()):
    """(label, flags) for a variant name; ``base`` (V1-V3) gives the features of V4; ``overrides`` is a list of 'key=value'."""
    if name not in VARIANTS:
        raise ValueError("unknown variant %r (choose from %s)" % (name, sorted(VARIANTS)))
    flags = dict(FLAGS, **VARIANTS[name])
    label = name
    if name == "V4" and base is not None:
        if base not in ("V1", "V2", "V3", "V5"):
            raise ValueError("V4 base must be one of V1, V2, V3, V5")
        flags = dict(FLAGS, **VARIANTS[base], model_size="small")
        label = "V4-" + base
    for item in overrides:
        k, v = item.split("=", 1)
        flags[k] = _cast(k, v)
        label += "+%s=%s" % (k, v)
    return label, flags
