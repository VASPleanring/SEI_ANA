try:  # v6.24: Fig 3 network figures - organic species as 2D structures, taller layout
    from . import fig_network_structures  # noqa: F401
except Exception as _exc:  # pragma: no cover
    print(f"[plots] fig_network_structures not active: {_exc}")
