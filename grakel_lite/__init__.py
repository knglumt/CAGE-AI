"""Pure-Python subset of GraKeL 0.1.10 (BSD-3, see LICENSE) - just the kernels CAGE AI needs.

Why it is here: the official `grakel` package ships compiled extensions and has no wheels for recent Python
versions (it fails to build on Windows without a C++ compiler).  The kernels below are GraKeL's own code; only
the compiled helpers were replaced by small Python equivalents (see _compat.py).  When the real `grakel` is
installed, CAGE AI uses that instead.
"""
from .graph import Graph
from .kernel import Kernel
from .vertex_histogram import VertexHistogram
from .weisfeiler_lehman import WeisfeilerLehman
from .weisfeiler_lehman_optimal_assignment import WeisfeilerLehmanOptimalAssignment
from .neighborhood_hash import NeighborhoodHash
from .propagation import Propagation
from .shortest_path import ShortestPath
from .graphlet_sampling import GraphletSampling
from .pyramid_match import PyramidMatch

__all__ = ["Graph", "Kernel", "VertexHistogram", "WeisfeilerLehman", "WeisfeilerLehmanOptimalAssignment",
           "NeighborhoodHash", "Propagation", "ShortestPath", "GraphletSampling", "PyramidMatch"]
